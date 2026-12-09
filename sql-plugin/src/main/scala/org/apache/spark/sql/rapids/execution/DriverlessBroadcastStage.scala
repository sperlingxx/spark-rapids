/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.spark.sql.rapids.execution

import java.util.concurrent.Future

import com.nvidia.spark.rapids.{GpuBuildLeft, GpuBuildRight, GpuCoalesceBatches, GpuMetric, GpuSinglePartitioning, RapidsConf, TargetSize}

import org.apache.spark.{MapOutputStatistics, SparkContext}
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.Logging
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, CoalescedPartitionSpec, ExternalRDDScanExec, PartialMapperPartitionSpec, RDDScanExec, ShufflePartitionSpec, SparkPlan, SQLExecution}
import org.apache.spark.sql.execution.adaptive.{QueryStageExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ENSURE_REQUIREMENTS, ReusedExchangeExec}
import org.apache.spark.sql.execution.metric.SQLMetrics
import org.apache.spark.sql.rapids.{GpuShuffleDependency, RapidsShuffleInternalManagerBase}
import org.apache.spark.util.ThreadUtils

/**
 * AQE materializes the build shuffle, while its broadcast stage carries only a small token.
 * When AQE converted a shuffled join, the build's hash-partitioned shuffle is already
 * materialized; replicas read it directly unless the reuse gate finds it too fragmented,
 * in which case a second shuffle repacks it into one partition.
 */
private[execution] class DriverlessBroadcastStage(
    exchange: GpuBroadcastExchangeExec, context: SparkContext)
    extends Logging {
  private val rapidsConf = new RapidsConf(exchange.conf)
  private val reuse = DriverlessBroadcastStage.reuseDecision(exchange.child, rapidsConf)

  val shuffle: GpuShuffleExchangeExec = reuse.shuffle.getOrElse {
    val repackChild = DriverlessBroadcastStage.repackInput(exchange.child, rapidsConf)
    GpuShuffleExchangeExec(
      GpuSinglePartitioning, repackChild, ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
  }

  def isDirectReuse: Boolean = reuse.shuffle.isDefined

  @volatile private var accepted = false
  private var completedStatistics: Option[MapOutputStatistics] = None

  def isAdmitted: Boolean = accepted
  def mapStatistics: Option[MapOutputStatistics] = completedStatistics

  def materialize(): Option[Broadcast[Any]] = {
    reuse.gateRejection.foreach { reason =>
      logInfo(s"Driverless AQE build repacks shuffle: $reason")
    }
    // A reused shuffle's statistics future is already complete, so this starts no job.
    val future = shuffle.mapOutputStatisticsFuture
    val statistics = try {
      Option(ThreadUtils.awaitResult(future,
        DriverlessBroadcastBuildAdmission.waitTimeout(exchange.conf.broadcastTimeout)))
    } finally {
      // The exchange sets this job group before starting its build future.
      if (!future.isCompleted) context.cancelJobGroup(exchange.runId.toString)
    }
    val rows = shuffle.metrics(GpuMetric.NUM_OUTPUT_ROWS).value
    DriverlessBroadcastBuildAdmission.requireSupportedRowCount(rows)
    val uncompressed = shuffle.metrics(GpuShuffleExchangeExecBase.METRIC_DATA_SIZE).value
    GpuBroadcastExchangeExecBase.checkSizeLimit(uncompressed, exchange.conf)
    // AQE receives a token only after the standard broadcast byte limit is checked.
    exchange.metrics(GpuMetric.NUM_OUTPUT_ROWS).set(rows)
    exchange.metrics("dataSize").set(uncompressed)
    exchange.metrics("driverlessBuildBytes").set(uncompressed)
    // These metrics are registered only at MODERATE or above; a lower level leaves no-ops.
    if (isDirectReuse) {
      exchange.gpuLongMetric("driverlessDirectReuses").set(1)
    } else if (reuse.gateRejection.isDefined) {
      exchange.gpuLongMetric("driverlessReuseGateRejections").set(1)
    }
    val token = context.broadcast[Any](shuffle.shuffleId)
    completedStatistics = statistics
    accepted = true
    logInfo(s"Driverless AQE build ready for exchange ${exchange.id}, " +
      s"shuffle ${shuffle.shuffleId} (directReuse=$isDirectReuse, " +
      s"partitions=${shuffle.numPartitions}): rows=$rows, uncompressedBytes=$uncompressed")
    Some(token)
  }

  // A later AQE plan or unsupported consumer may require a real standard broadcast. Its
  // payload must never be confused with the token returned to AQE's stage completion future.
  // An eager exchange lets cancellation access its future without acquiring the
  // standardResult lazy-initialization lock held by a waiting broadcast consumer.
  protected val standard = GpuBroadcastExchangeExec(exchange.mode, exchange.child)(
    exchange.cpuCanonical)

  @volatile private var standardSelected = false

  def activeBroadcastFuture: Option[Future[Broadcast[Any]]] =
    if (standardSelected) Some(standard.relationFuture) else None

  private lazy val standardResult = {
    logInfo(s"Driverless AQE build for exchange ${exchange.id}, shuffle ${shuffle.shuffleId} " +
      "is consumed through standard broadcast")
    exchange.metrics("driverlessStageFallbacks").add(1)
    SQLMetrics.postDriverMetricUpdates(context,
      context.getLocalProperty(SQLExecution.EXECUTION_ID_KEY),
      Seq(exchange.metrics("driverlessStageFallbacks")))
    val result = standard.executeColumnarBroadcast[Any]()
    val updated = Seq(GpuMetric.NUM_OUTPUT_BATCHES, GpuMetric.COLLECT_TIME,
      GpuMetric.BUILD_TIME, "broadcastTime").flatMap { name =>
      exchange.gpuLongMetric(name).set(standard.gpuLongMetric(name).value)
      exchange.metrics.get(name)
    }
    exchange.gpuLongMetric("fallbackBroadcastBytes").set(standard.metrics("dataSize").value)
    SQLMetrics.postDriverMetricUpdates(context,
      context.getLocalProperty(SQLExecution.EXECUTION_ID_KEY),
      updated ++ exchange.metrics.get("fallbackBroadcastBytes"))
    result
  }

  def standardBroadcast(): Broadcast[Any] = {
    require(!exchange.getTagValue(AqeBroadcastAdmissionRule.required).contains(true),
      "AQE Driverless-only admission cannot fall back to driver-collected broadcast")
    // Publish the cancellation owner before starting or waiting for the fallback build.
    standardSelected = true
    standardResult
  }
}

object DriverlessBroadcastStage {
  val eligible = TreeNodeTag[Boolean]("rapids.driverlessBroadcast.aqeBuild")

  /**
   * The build shuffle to read directly, if any. `gateRejection` is set when a reusable
   * shuffle existed but the fragmentation gate chose a repack.
   */
  private[execution] case class ReuseDecision(
      shuffle: Option[GpuShuffleExchangeExec],
      gateRejection: Option[String])

  private[execution] def reuseDecision(child: SparkPlan, conf: RapidsConf): ReuseDecision = {
    reusableShuffle(child) match {
      case None =>
        ReuseDecision(None, None)
      case Some((stage, gpu)) =>
        if (!BuildStaging.isStagingStage(stage) &&
            !conf.isDriverlessBroadcastDirectReuseEnabled) {
          ReuseDecision(None, None)
        } else {
          val decision = stage.mapStats match {
            case Some(stats) =>
              val shape = DriverlessBuildReuseGate.Shape.fromPartitionBytes(
                gpu.numMappers, stats.bytesByPartitionId.toSeq)
              DriverlessBuildReuseGate.decide(shape, conf.driverlessBroadcastDirectReuseMaxBlocks,
                conf.driverlessBroadcastDirectReuseMinAvgBlockBytes)
            case None =>
              Left("materialized build shuffle has no map output statistics")
          }
          decision match {
            case Right(_) =>
              ReuseDecision(Some(gpu), None)
            case Left(reason) =>
              ReuseDecision(None, Some(reason))
          }
        }
    }
  }

  private def stagingStageOf(plan: SparkPlan): Option[(ShuffleQueryStageExec, Int)] = {
    plan match {
      case batches: GpuCoalesceBatches =>
        stagingStageOf(batches.child)
      case reader: GpuCustomShuffleReaderExec =>
        stagingStageOf(reader.child)
      case stage: ShuffleQueryStageExec if BuildStaging.isStagingStage(stage) =>
        stage.shuffle match {
          case gpu: GpuShuffleExchangeExec =>
            Some((stage, gpu.numMappers))
          case _ =>
            None
        }
      case _ =>
        None
    }
  }

  /**
   * When a 1-partition BuildStaging stage is rejected by the reuse gate (for example due to
   * extreme mapper counts), read it via parallel mapper partition specs instead of collapsing
   * the repack shuffle into a single reducer task.
   */
  private[execution] def repackInput(child: SparkPlan, conf: RapidsConf): SparkPlan = {
    stagingStageOf(child) match {
      case Some((stage, numMappers)) if numMappers > 1 =>
        repackStagingStage(stage, numMappers, conf)
      case _ =>
        child
    }
  }

  private[execution] def repackStagingStage(
      stage: ShuffleQueryStageExec,
      numMappers: Int,
      conf: RapidsConf): SparkPlan = {
    val maxBlocksCap = math.min(
      conf.driverlessBroadcastDirectReuseMaxBlocks,
      Int.MaxValue.toLong).toInt
    val maxFallbackTasks =
      conf.get(RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_FALLBACK_READ_TASKS)
    val maxRepackTasks = if (maxBlocksCap > 0) {
      math.max(1, math.min(maxBlocksCap, maxFallbackTasks))
    } else {
      math.max(1, maxFallbackTasks)
    }
    val specs = BuildStaging.fallbackMapperSpecs(numMappers, maxRepackTasks)
    GpuCoalesceBatches(
      GpuCustomShuffleReaderExec(stage, specs),
      TargetSize(conf.gpuTargetBatchSizeBytes))
  }

  /**
   * A materialized GPU build shuffle whose output reaches the broadcast unchanged and exactly
   * once. Anything that transforms rows, or a reader that covers part of the shuffle, keeps
   * the repack path.
   */
  private[execution] def reusableShuffle(
      plan: SparkPlan): Option[(ShuffleQueryStageExec, GpuShuffleExchangeExec)] = {
    plan match {
      case batches: GpuCoalesceBatches =>
        reusableShuffle(batches.child)
      case stage: ShuffleQueryStageExec if stage.isMaterialized =>
        stage.shuffle match {
          case gpu: GpuShuffleExchangeExec
              if readsFromCatalog(gpu) && recomputesIdentically(gpu.child) =>
            Some((stage, gpu))
          case _ => None
        }
      case reader: GpuCustomShuffleReaderExec =>
        reader.child match {
          case stage: ShuffleQueryStageExec =>
            reusableShuffle(stage).filter { case (_, gpu) =>
              coversWholeShuffle(reader.partitionSpecs, gpu.numMappers, gpu.numPartitions)
            }
          case _ => None
        }
      case _ => None
    }
  }

  /**
   * Direct reuse makes every replica depend on the build stage's own map output, which Spark
   * recomputes in part after a fetch failure. Build admission sees query stages and reused
   * exchanges as leaves, so this also looks inside them for non-determinism or opaque RDDs.
   */
  private[execution] def recomputesIdentically(plan: SparkPlan): Boolean = {
    !plan.exists {
      case stage: QueryStageExec => !recomputesIdentically(stage.plan)
      case reused: ReusedExchangeExec => !recomputesIdentically(reused.child)
      case _: RDDScanExec | _: ExternalRDDScanExec[_] => true
      case node => node.expressions.exists(!_.deterministic)
    }
  }

  /**
   * The executor build reads the shuffle buffer catalog. Indeterminate round-robin output
   * is excluded: once a reader is submitted it cannot be recomputed after a fetch failure.
   */
  private def readsFromCatalog(gpu: GpuShuffleExchangeExec): Boolean = {
    gpu.shuffleDependencyColumnar match {
      case dependency: GpuShuffleDependency[_, _, _] =>
        RapidsShuffleInternalManagerBase.usesShuffleBufferCatalog(dependency.shuffleHandle) &&
          dependency.roundRobinRetryGuard.isEmpty
      case _ => false
    }
  }

  /**
   * True when the specs read every block of the shuffle exactly once: either full reducer
   * ranges, or mapper-oriented local reads. Partial and skew reads are rejected.
   */
  private[execution] def coversWholeShuffle(
      specs: Seq[ShufflePartitionSpec],
      numMappers: Int,
      numReducers: Int): Boolean = {
    def coversExactly(ranges: Seq[(Long, Long)], end: Long): Boolean = {
      val sorted = ranges.sortBy(_._1)
      sorted.headOption.exists(_._1 == 0L) &&
        sorted.lastOption.exists(_._2 == end) &&
        sorted.forall { case (start, stop) => start < stop } &&
        sorted.zip(sorted.drop(1)).forall { case (left, right) => left._2 == right._1 }
    }

    if (specs.isEmpty || numMappers <= 0 || numReducers <= 0) {
      false
    } else if (specs.forall(_.isInstanceOf[CoalescedPartitionSpec])) {
      val ranges = specs.map {
        case CoalescedPartitionSpec(start, end, _)
            if start >= 0 && start < end && end <= numReducers =>
          (start.toLong, end.toLong)
        case _ => (-1L, -1L)
      }
      coversExactly(ranges, numReducers.toLong)
    } else {
      val ranges = specs.map {
        case PartialMapperPartitionSpec(map, start, end)
            if map >= 0 && map < numMappers &&
              start >= 0 && start < end && end <= numReducers =>
          (map.toLong * numReducers + start, map.toLong * numReducers + end)
        case CoalescedMapperPartitionSpec(start, end, count)
            if count == numReducers && start >= 0 && start < end && end <= numMappers =>
          (start.toLong * numReducers, end.toLong * numReducers)
        case _ => (-1L, -1L)
      }
      coversExactly(ranges, numMappers.toLong * numReducers)
    }
  }

  /** Tag only exchanges whose original parent was successfully converted to a GPU hash join. */
  def tagEligibleBuilds(original: SparkPlan, converted: SparkPlan): Unit = {
    if (original.conf.adaptiveExecutionEnabled &&
        RapidsConf.DRIVERLESS_BROADCAST_ENABLED.get(original.conf)) {
      original.foreach {
        case build: BroadcastExchangeExec => build.unsetTagValue(eligible)
        case _ =>
      }
      val conf = new RapidsConf(original.conf)
      val eligibility = DriverlessBroadcastEligibility.analyze(converted, conf)
      if (eligibility.reasons.nonEmpty) return
      // Equivalent exchanges may share a token only when every visible consumer can use
      // the GPU build. CPU joins and subqueries still require a real broadcast payload.
      val candidates = converted.collect {
        case join: GpuBroadcastHashJoinExec
            if DriverlessBroadcastEligibility.joinRejections(join).isEmpty =>
          (join.buildSide match {
            case GpuBuildLeft => join.left
            case GpuBuildRight => join.right
          }) match {
            case build: GpuBroadcastExchangeExec
                if eligibility.rejection(join, Some(build)).isEmpty =>
              Some(build.cpuCanonical)
            case _ => None
          }
      }.flatten
      original.foreach {
        case build: BroadcastExchangeExec
            if candidates.exists(_.fastEquals(build.canonicalized)) =>
          build.setTagValue(eligible, true)
        case _ =>
      }
    }
  }
}
