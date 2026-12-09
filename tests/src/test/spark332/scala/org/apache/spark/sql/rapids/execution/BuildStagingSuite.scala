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
/*** spark-rapids-shim-json-lines
{"spark":["332","350","400","420"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids.execution

import java.util.concurrent.{Callable, Executors, TimeoutException, TimeUnit}

import scala.collection.mutable

import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuOverrides, GpuRangeExec, GpuSinglePartitioning, RapidsConf}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.catalyst.expressions.{AttributeReference, EqualTo}
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.logical.{Join, JoinHint, Range}
import org.apache.spark.sql.catalyst.plans.physical.{HashPartitioning, SinglePartition}
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, PartialMapperPartitionSpec, RangeExec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, AQEShuffleReadExec, QueryStageExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, ShuffleExchangeExec}
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, SortMergeJoinExec}
import org.apache.spark.sql.functions.{broadcast, col, udf}
import org.apache.spark.sql.types.LongType

/**
 * Verifies stacked pre-partition build staging (Design A) across broadcast wins, naturally-gated
 * builds, shuffle fallbacks, rejected replans, multi-consumer sharing, hybrid ceilings, and
 * extreme-mapper repack safety.
 */
class BuildStagingSuite extends AnyFunSuite with BeforeAndAfterAll {
  private var session: SparkSession = _
  private var rejectPreparedBroadcast = false
  private var rejectedProposals = 0
  private val observedDeferOutputs = mutable.ArrayBuffer.empty[SparkPlan]
  private var observedInFlightStagingDeferral = false

  override def beforeAll(): Unit = {
    super.beforeAll()
    session = SparkSession.builder().master("local[4]").appName(getClass.getSimpleName)
      .config("spark.ui.enabled", "false")
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.sql.autoBroadcastJoinThreshold", "-1")
      .config("spark.sql.adaptive.autoBroadcastJoinThreshold", "2048")
      .config("spark.sql.shuffle.partitions", "16")
      .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
      .config("spark.sql.adaptive.localShuffleReader.enabled", "false")
      .config("spark.rapids.sql.driverlessBroadcast.enabled", "true")
      .config("spark.rapids.sql.driverlessBroadcast.admission.enabled", "true")
      .config("spark.rapids.sql.aqe.probeDeferral.enabled", "true")
      .config("spark.rapids.sql.aqe.probeDeferral.minProbeBytes", "0")
      .withExtensions { extensions =>
        extensions.injectRuntimeOptimizerRule { spark =>
          new AqeBroadcastAdmissionRule(spark) {
            override protected def driverlessEligible(
                stage: ShuffleQueryStageExec, conf: RapidsConf): Boolean = {
              true
            }
          }
        }
        extensions.injectQueryStagePrepRule { spark =>
          val inner = new DeferProbeRule(spark) {
            override protected def driverlessEligible(
                build: SparkPlan, conf: RapidsConf): Boolean = {
              true
            }
          }
          new Rule[SparkPlan] {
            override def apply(plan: SparkPlan): SparkPlan = {
              val out = inner(plan)
              observedDeferOutputs += out
              // Query stages mutate on completion, so capture their in-flight state now.
              observedInFlightStagingDeferral ||= out.exists {
                case DeferExec(_, stage: ShuffleQueryStageExec) =>
                  !stage.isMaterialized && BuildStaging.isStagingExchange(stage.shuffle)
                case _ => false
              }
              out
            }
          }
        }
        extensions.injectQueryStagePrepRule { _ =>
          new Rule[SparkPlan] {
            override def apply(plan: SparkPlan): SparkPlan = {
              if (rejectPreparedBroadcast) {
                AqeBroadcastAdmissionRule.markRequiredBuilds(plan)
                try {
                  AqeBroadcastAdmissionRule.validatePreparedBuilds(plan)
                } catch {
                  case error: org.apache.spark.sql.execution.adaptive.InvalidAQEPlanException[_] =>
                    rejectedProposals += 1
                    throw error
                }
              }
              plan
            }
          }
        }
      }.getOrCreate()
  }

  override def afterAll(): Unit = {
    try {
      if (session != null) {
        session.stop()
      }
    } finally {
      super.afterAll()
    }
  }

  private def withConfig[T](entries: (String, String)*)(body: => T): T = {
    val previous = entries.map { case (key, _) =>
      (key, session.conf.getOption(key))
    }
    entries.foreach { case (key, value) =>
      session.conf.set(key, value)
    }
    try {
      body
    } finally {
      previous.foreach {
        case (key, Some(value)) =>
          session.conf.set(key, value)
        case (key, None) =>
          session.conf.unset(key)
      }
    }
  }

  private def simpleJoin(rows: Int): DataFrame = {
    val probe = session.range(0, 10000, 1, 4).selectExpr("id as pk")
    val build = session.range(0, 1000, 1, 4).where(s"id < $rows").selectExpr("id as bk")
    probe.join(build, probe("pk") === build("bk")).select("pk")
  }

  private def runAndCheck(frame: DataFrame, expected: Seq[Long]): SparkPlan = {
    val executor = Executors.newSingleThreadExecutor()
    val future = executor.submit(new Callable[Array[Long]] {
      override def call(): Array[Long] = {
        frame.collect().map(_.getLong(0)).sorted
      }
    })
    try {
      assert(future.get(30, TimeUnit.SECONDS).toSeq == expected)
      val finalPlan = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].executedPlan
      finalPlan match {
        case stage: QueryStageExec => stage.plan
        case other => other
      }
    } catch {
      case error: TimeoutException =>
        fail("AQE did not complete before the scheduling deadline", error)
    } finally {
      if (!future.isDone) {
        session.sparkContext.cancelAllJobs()
        future.cancel(true)
      }
      executor.shutdownNow()
    }
  }

  private def collectShuffleStages(plan: SparkPlan): Seq[ShuffleQueryStageExec] = {
    val seen = mutable.LinkedHashMap.empty[Int, ShuffleQueryStageExec]

    def visit(node: SparkPlan): Unit = {
      node match {
        case stage: ShuffleQueryStageExec =>
          val id = stage.shuffle.asInstanceOf[ShuffleExchangeExec].shuffleDependency.shuffleId
          seen.getOrElseUpdate(id, stage)
          visit(stage.shuffle.child)
        case stage: QueryStageExec =>
          visit(stage.plan)
        case _ =>
          node.children.foreach(visit)
      }
    }

    visit(plan)
    seen.values.toSeq
  }

  private def distinctStagingExchanges(plan: SparkPlan): Seq[ShuffleExchangeExec] = {
    val seen = mutable.LinkedHashMap.empty[Int, ShuffleExchangeExec]
    plan.foreach {
      case shuffle: ShuffleExchangeExec if BuildStaging.isStagingExchange(shuffle) =>
        seen.getOrElseUpdate(shuffle.id, shuffle)
      case _ =>
    }
    seen.values.toSeq
  }

  test("broadcast win stages build with SinglePartition and executes zero HashExchanges") {
    observedDeferOutputs.clear()
    val frame = simpleJoin(4)
    val initial = frame.queryExecution.executedPlan
      .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
    val stagingExchanges = distinctStagingExchanges(initial)
    assert(stagingExchanges.size == 1, initial.treeString)
    val stageExch = stagingExchanges.head
    assert(initial.exists {
      case shuffle: ShuffleExchangeExec =>
        shuffle.outputPartitioning != SinglePartition && (shuffle.child eq stageExch)
      case _ => false
    }, initial.treeString)
    assert(initial.exists {
      case DeferExec(_, gate) => gate eq stageExch
      case _ => false
    }, initial.treeString)

    val finalPlan = runAndCheck(frame, 0L until 4L)
    assert(finalPlan.exists(_.isInstanceOf[BroadcastHashJoinExec]), finalPlan.treeString)
    val stages = collectShuffleStages(finalPlan)
    assert(stages.size == 1, finalPlan.treeString)
    assert(stages.head.outputPartitioning == SinglePartition, finalPlan.treeString)
    assert(BuildStaging.isStagingStage(stages.head), finalPlan.treeString)
  }

  test("in-flight staged build retains DeferExec across sibling replan") {
    val build = session.range(0, 1000, 1, 4).where("id < 4").selectExpr("id as bk")
    val probe = session.range(0, 10000, 1, 4).selectExpr("id as pk")
    val buildScan = build.queryExecution.sparkPlan
    val probeScan = probe.queryExecution.sparkPlan
    val logicalBuild = build.queryExecution.optimizedPlan
    val logicalProbe = probe.queryExecution.optimizedPlan
    val logicalJoin = Join(logicalBuild, logicalProbe, Inner,
      Some(EqualTo(buildScan.output.head, probeScan.output.head)), JoinHint.NONE)
    logicalJoin.setTagValue(BuildStaging.stagedSide, true)
    val stageExch = BuildStaging.wrap(buildScan)
    val inFlightStage = ShuffleQueryStageExec(0, stageExch, stageExch.canonicalized)
    inFlightStage.setLogicalLink(logicalBuild)
    assert(!inFlightStage.isMaterialized)
    val buildExchange = ShuffleExchangeExec(
      HashPartitioning(Seq(buildScan.output.head), 16), inFlightStage, ENSURE_REQUIREMENTS)
    val probeExchange = ShuffleExchangeExec(
      HashPartitioning(Seq(probeScan.output.head), 16), probeScan, ENSURE_REQUIREMENTS)
    probeExchange.setLogicalLink(logicalProbe)
    val join = SortMergeJoinExec(Seq(buildScan.output.head), Seq(probeScan.output.head),
      Inner, None, buildExchange, probeExchange)
    join.setLogicalLink(logicalJoin)
    val rule = new DeferProbeRule(session) {
      override protected def driverlessEligible(
          build: SparkPlan, conf: RapidsConf): Boolean = {
        true
      }
    }

    val replanned = rule(join).asInstanceOf[SortMergeJoinExec]
    assert(replanned.right.exists {
      case DeferExec(_, gate) => gate eq inFlightStage
      case _ => false
    }, replanned.treeString)
    assert(replanned.left eq buildExchange, replanned.treeString)
    assert(buildExchange.child eq inFlightStage)
    assert(buildExchange.outputPartitioning.isInstanceOf[HashPartitioning])
    assert(distinctStagingExchanges(replanned).isEmpty, replanned.treeString)
  }

  test("fast sibling broadcast replan keeps probe deferred while SQS_stage is in-flight") {
    withConfig("spark.sql.constraintPropagation.enabled" -> "false") {
      observedDeferOutputs.clear()
      observedInFlightStagingDeferral = false
      val slow = udf { x: Long =>
        Thread.sleep(150)
        x
      }
      val probe = session.range(0, 10000, 1, 4)
        .selectExpr("id as pk", "id % 1000 as ps_suppkey")
      val build = session.range(0, 1000, 1, 4).where("id < 4")
        .where(slow(col("id")) >= 0).selectExpr("id as sk")
      val sibling = broadcast(session.range(0, 4, 1, 1).selectExpr("id as nk"))
      val inner = probe.join(build, probe("ps_suppkey") === build("sk"))
      val frame = inner.join(sibling, inner("ps_suppkey") === sibling("nk")).select("pk")

      val finalPlan = runAndCheck(frame, (0L until 10000L).filter(_ % 1000 < 4))
      assert(observedInFlightStagingDeferral,
        observedDeferOutputs.map(_.treeString).mkString("\n"))
      assert(finalPlan.exists {
        case join: BroadcastHashJoinExec =>
          join.leftKeys.exists(_.references.exists(_.name == "ps_suppkey")) &&
            join.rightKeys.exists(_.references.exists(_.name == "sk"))
        case _ => false
      }, finalPlan.treeString)
      val stages = collectShuffleStages(finalPlan)
      assert(stages.size == 1, finalPlan.treeString)
      assert(stages.forall(BuildStaging.isStagingStage), finalPlan.treeString)
      assert(stages.forall(_.outputPartitioning == SinglePartition), finalPlan.treeString)
    }
  }

  test("naturally-gated outer build (Q2 shape) stages without DeferExec and skips HashExchange") {
    observedDeferOutputs.clear()
    val partsupp = session.range(0, 10000, 1, 4).selectExpr("id as ps_partkey", "id as ps_suppkey")
    val supplier = session.range(0, 1000, 1, 4).where("id < 4").selectExpr("id as s_suppkey")
    val part = session.range(0, 1001, 1, 4).where("id < 4").selectExpr("id as p_partkey")
    val region = broadcast(session.range(0, 4, 1, 1).selectExpr("id as r_key"))
    val inner = partsupp.join(supplier, partsupp("ps_suppkey") === supplier("s_suppkey"))
      .join(region, partsupp("ps_partkey") === region("r_key"), "left_semi")
      .select("ps_partkey")
    val frame = inner.join(part, inner("ps_partkey") === part("p_partkey")).select("ps_partkey")

    val initial = frame.queryExecution.executedPlan
      .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
    val stagingExchanges = distinctStagingExchanges(initial)
    // Both inner (supplier) and outer naturally-gated (part) builds are staged.
    assert(stagingExchanges.size == 2, initial.treeString)
    // Only inner (supplier) uses DeferExec; outer naturally-gated (part) has no DeferExec.
    val defers = initial.collect { case defer: DeferExec => defer }
    assert(defers.size == 1, initial.treeString)

    val finalPlan = runAndCheck(frame, 0L until 4L)
    val bhjs = finalPlan.collect { case join: BroadcastHashJoinExec => join }
    assert(bhjs.size >= 2, finalPlan.treeString)
    val stages = collectShuffleStages(finalPlan)
    assert(stages.size == 2, finalPlan.treeString)
    assert(stages.forall(BuildStaging.isStagingStage), finalPlan.treeString)
    assert(stages.forall(_.outputPartitioning == SinglePartition), finalPlan.treeString)
  }

  Seq(
    ("oversized build", 900, Seq.empty[(String, String)]),
    ("zero replica budget", 4, Seq(
      "spark.rapids.sql.driverlessBroadcast.memoryBudget.enabled" -> "true",
      "spark.rapids.sql.driverlessBroadcast.maxTotalBytes" -> "0"))
  ).foreach { case (label, rows, extraConf) =>
    test(s"shuffle fallback ($label) executes 3 stages without Wave-2 re-deferral") {
      withConfig(extraConf: _*) {
        observedDeferOutputs.clear()
        val frame = simpleJoin(rows)
        val finalPlan = runAndCheck(frame, 0L until rows.toLong)
        assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
        val stages = collectShuffleStages(finalPlan)
        assert(stages.size == 3, finalPlan.treeString)
        assert(stages.count(BuildStaging.isStagingStage) == 1, finalPlan.treeString)
        assert(stages.count(_.outputPartitioning != SinglePartition) == 2, finalPlan.treeString)

        // Verify Wave-2 fallback plans (where SQS_stage is already materialized) neither
        // re-insert DeferExec nor re-wrap SQS_stage in another StageExchange.
        val wave2Plans = observedDeferOutputs.filter { plan =>
          plan.exists {
            case stage: ShuffleQueryStageExec => BuildStaging.isStagingStage(stage)
            case _ => false
          }
        }
        assert(wave2Plans.nonEmpty, "expected at least one Wave-2 replan after SQS_stage completed")
        wave2Plans.foreach { plan =>
          assert(!plan.exists(_.isInstanceOf[DeferExec]), plan.treeString)
          assert(!plan.exists {
            case shuffle: ShuffleExchangeExec => BuildStaging.isStagingExchange(shuffle)
            case _ => false
          }, plan.treeString)
        }
      }
    }
  }

  test("expandBuildStagingReads rewrites fallback hash shuffle to parallel mapper reads") {
    // Verify fallbackMapperSpecs directly for PartialMapper and CoalescedMapper regimes.
    val partial = BuildStaging.fallbackMapperSpecs(4, 512)
    assert(partial == Seq(
      PartialMapperPartitionSpec(0, 0, 1),
      PartialMapperPartitionSpec(1, 0, 1),
      PartialMapperPartitionSpec(2, 0, 1),
      PartialMapperPartitionSpec(3, 0, 1)))
    assert(DriverlessBroadcastStage.coversWholeShuffle(partial, 4, 1))

    val coalesced = BuildStaging.fallbackMapperSpecs(10, 3)
    assert(coalesced == Seq(
      CoalescedMapperPartitionSpec(0, 4, 1),
      CoalescedMapperPartitionSpec(4, 7, 1),
      CoalescedMapperPartitionSpec(7, 10, 1)))
    assert(DriverlessBroadcastStage.coversWholeShuffle(coalesced, 10, 1))

    // Capture a real materialized 4-mapper BuildStaging stage and verify execution parity
    // under both PartialMapperPartitionSpec (maxTasks=512) and CoalescedMapperPartitionSpec
    // (maxTasks=2).
    val frame = simpleJoin(4)
    val finalPlan = runAndCheck(frame, 0L until 4L)
    val stage = collectShuffleStages(finalPlan).head
    assert(BuildStaging.isStagingStage(stage))
    assert(stage.shuffle.numMappers == 4)

    val hashShuffle = ShuffleExchangeExec(
      HashPartitioning(Seq(stage.output.head), 8),
      stage,
      ENSURE_REQUIREMENTS)

    Seq(512, 2).foreach { maxTasks =>
      val conf = new RapidsConf(Map(
        RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_FALLBACK_READ_TASKS.key -> maxTasks.toString))
      val expanded = BuildStaging.expandBuildStagingReads(hashShuffle, conf)
      val reader = expanded.collectFirst { case r: AQEShuffleReadExec => r }
      assert(reader.isDefined, expanded.treeString)
      if (maxTasks >= 4) {
        assert(reader.get.partitionSpecs.length == 4)
        assert(reader.get.partitionSpecs.forall(_.isInstanceOf[PartialMapperPartitionSpec]))
      } else {
        assert(reader.get.partitionSpecs.length == maxTasks)
        assert(reader.get.partitionSpecs.forall(_.isInstanceOf[CoalescedMapperPartitionSpec]))
      }
      assert(DriverlessBroadcastStage.coversWholeShuffle(reader.get.partitionSpecs, 4, 1))
      val rows = expanded.executeCollect().map(_.getLong(0)).sorted.toSeq
      assert(rows == (0L until 4L))
    }

    // SinglePartition exchanges must not be wrapped by expandBuildStagingReads.
    val singleShuffle = ShuffleExchangeExec(SinglePartition, stage, ENSURE_REQUIREMENTS)
    val unchanged = BuildStaging.expandBuildStagingReads(
      singleShuffle, new RapidsConf(Map.empty[String, String]))
    assert(!unchanged.exists(_.isInstanceOf[AQEShuffleReadExec]), unchanged.treeString)
  }

  test("rejected BHJ replan via cost evaluator still executes HashExchange over SQS_stage") {
    withConfig("spark.sql.adaptive.customCostEvaluatorClass" ->
      classOf[RejectBroadcastReplan].getName) {
      val frame = simpleJoin(4)
      val initial = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
      assert(initial.exists {
        case shuffle: ShuffleExchangeExec => BuildStaging.isStagingExchange(shuffle)
        case _ => false
      }, initial.treeString)
      val finalPlan = runAndCheck(frame, 0L until 4L)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
      assert(collectShuffleStages(finalPlan).exists(BuildStaging.isStagingStage),
        finalPlan.treeString)
    }
  }

  test("rejected prepared GPU broadcast falls back cleanly to HashExchange over SQS_stage") {
    rejectPreparedBroadcast = true
    rejectedProposals = 0
    try {
      val frame = simpleJoin(4)
      val finalPlan = runAndCheck(frame, 0L until 4L)
      assert(rejectedProposals > 0)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
      assert(collectShuffleStages(finalPlan).exists(BuildStaging.isStagingStage),
        finalPlan.treeString)
    } finally {
      rejectPreparedBroadcast = false
    }
  }

  test("anti-double-scan skips staging when a non-staged consumer shares the same HashExchange") {
    val build = session.range(0, 1000, 1, 4).where("id < 4").selectExpr("id as bk")
    val bigProbe = session.range(0, 10000, 1, 4).selectExpr("id as pk1")
    val hintedProbe = session.range(0, 10000, 1, 4).selectExpr("id as pk2")
    val j1 = bigProbe.join(build, bigProbe("pk1") === build("bk")).selectExpr("pk1 as k")
    // Explicit merge hint makes j2 a non-staged consumer of the same HashExchange(bk).
    val j2 = hintedProbe.join(build.hint("merge"), hintedProbe("pk2") === build("bk"))
      .selectExpr("pk2 as k")
    val frame = j1.union(j2)

    val initial = frame.queryExecution.executedPlan
      .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
    assert(!initial.exists {
      case shuffle: ShuffleExchangeExec => BuildStaging.isStagingExchange(shuffle)
      case _ => false
    }, initial.treeString)
    val finalPlan = runAndCheck(frame, (0L until 4L).flatMap(v => Seq(v, v)).sorted)
    val buildStages = collectShuffleStages(finalPlan).filter { stage =>
      stage.output.headOption.exists(_.name == "bk")
    }
    assert(buildStages.size == 1, finalPlan.treeString)
  }

  test("two staged joins sharing one build share a single SQS_stage even when one falls back") {
    withConfig("spark.sql.constraintPropagation.enabled" -> "false") {
      val build = session.range(0, 1000, 1, 4).where("id < 4").selectExpr("id as bk")
      val probe1 = session.range(0, 10000, 1, 4).selectExpr("id as pk1")
      val probe2 = session.range(0, 10000, 1, 4).selectExpr("id as pk2", "id + 1 as pv2")
      // Join 1 promotes to BHJ; Join 2 filters probe2 with a scalar subquery so admission
      // rejects Join 2 to SMJ while both joins stage identical builds and share one SQS_stage.
      probe1.createOrReplaceTempView("bs_probe1")
      probe2.createOrReplaceTempView("bs_probe2")
      build.createOrReplaceTempView("bs_build")
      val frame = session.sql(
        """
          |SELECT p1.pk1 AS k
          |FROM bs_probe1 p1 JOIN bs_build b1 ON p1.pk1 = b1.bk
          |UNION ALL
          |SELECT p2.pk2 AS k
          |FROM bs_probe2 p2
          |JOIN bs_build b2
          |  ON p2.pk2 = b2.bk AND (p2.pv2 + b2.bk) <= (SELECT max(id) + 5000 FROM range(10))
        """.stripMargin)

      val initial = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
      val stagingExchanges = distinctStagingExchanges(initial)
      assert(stagingExchanges.size == 2, initial.treeString)
      assert(stagingExchanges.head.canonicalized.fastEquals(stagingExchanges(1).canonicalized),
        initial.treeString)

      val finalPlan = runAndCheck(frame, (0L until 4L).flatMap(v => Seq(v, v)).sorted)
      assert(finalPlan.exists(_.isInstanceOf[BroadcastHashJoinExec]), finalPlan.treeString)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
      val stagingStages = collectShuffleStages(finalPlan).filter(BuildStaging.isStagingStage)
      assert(stagingStages.size == 1, finalPlan.treeString)
    }
  }

  test("hybrid staging ceiling falls back cleanly to Hash-First deferral") {
    // Simple build has static estimate 8000 bytes (1000 rows * 8 bytes). Setting
    // prePartitionStaging.maxBuildBytes below 8000 must keep Hash-First deferral without staging.
    withConfig("spark.rapids.sql.aqe.probeDeferral.prePartitionStaging.maxBuildBytes" -> "1024") {
      val frame = simpleJoin(4)
      val initial = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
      assert(!initial.exists {
        case shuffle: ShuffleExchangeExec => BuildStaging.isStagingExchange(shuffle)
        case _ => false
      }, initial.treeString)
      assert(initial.exists {
        case DeferExec(_, gate: ShuffleExchangeExec) =>
          gate.outputPartitioning != SinglePartition
        case _ => false
      }, initial.treeString)
      val finalPlan = runAndCheck(frame, 0L until 4L)
      assert(finalPlan.exists(_.isInstanceOf[BroadcastHashJoinExec]), finalPlan.treeString)
    }

    // Setting maxThresholdMultiple=1.0 with threshold=2048 caps estimable builds at 2048 bytes
    // (below 8000 bytes) -> Hash-First deferral.
    withConfig(
      "spark.rapids.sql.aqe.probeDeferral.prePartitionStaging.maxThresholdMultiple" -> "1.0") {
      val frame = simpleJoin(4)
      val initial = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
      assert(!initial.exists {
        case shuffle: ShuffleExchangeExec => BuildStaging.isStagingExchange(shuffle)
        case _ => false
      }, initial.treeString)
      assert(initial.exists(_.isInstanceOf[DeferExec]), initial.treeString)
      val finalPlan = runAndCheck(frame, 0L until 4L)
      assert(finalPlan.exists(_.isInstanceOf[BroadcastHashJoinExec]), finalPlan.treeString)
    }
  }

  test("extreme mapper count repack wraps BuildStaging stage in parallel CoalescedMapper reader") {
    val attr = AttributeReference("bk", LongType, nullable = false)()
    val gpuRange = GpuRangeExec(0L, 4096L, 1L, 4096, Seq(attr), 1024)
    val gpuShuffle = GpuShuffleExchangeExec(
      GpuSinglePartitioning,
      gpuRange,
      ENSURE_REQUIREMENTS)(SinglePartition)
    gpuShuffle.setTagValue(BuildStaging.stagingTag, true)
    assert(BuildStaging.isStagingExchange(gpuShuffle))
    val stage = ShuffleQueryStageExec(77, gpuShuffle, gpuShuffle.canonicalized)

    val conf = new RapidsConf(Map(
      RapidsConf.DRIVERLESS_BROADCAST_DIRECT_REUSE_MAX_BLOCKS.key -> "1024",
      RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_FALLBACK_READ_TASKS.key -> "512"))
    val wrapped = DriverlessBroadcastStage.repackStagingStage(stage, 4096, conf)
    wrapped match {
      case GpuCoalesceBatches(reader: GpuCustomShuffleReaderExec, _) =>
        assert(reader.child eq stage)
        assert(reader.partitionSpecs.length == 512)
        assert(reader.partitionSpecs.forall(_.isInstanceOf[CoalescedMapperPartitionSpec]))
        assert(DriverlessBroadcastStage.coversWholeShuffle(reader.partitionSpecs, 4096, 1))
      case other =>
        fail(s"Expected GpuCoalesceBatches(GpuCustomShuffleReaderExec), got $other")
    }

    // Also verify repackInput honors a tighter maxBlocks limit (< maxFallbackReadTasks).
    val tighterConf = new RapidsConf(Map(
      RapidsConf.DRIVERLESS_BROADCAST_DIRECT_REUSE_MAX_BLOCKS.key -> "64",
      RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_FALLBACK_READ_TASKS.key -> "512"))
    val tighterWrapped = DriverlessBroadcastStage.repackStagingStage(stage, 4096, tighterConf)
    tighterWrapped match {
      case GpuCoalesceBatches(reader: GpuCustomShuffleReaderExec, _) =>
        assert(reader.partitionSpecs.length == 64)
        assert(reader.partitionSpecs.forall(_.isInstanceOf[CoalescedMapperPartitionSpec]))
        assert(DriverlessBroadcastStage.coversWholeShuffle(reader.partitionSpecs, 4096, 1))
      case other =>
        fail(s"Expected GpuCoalesceBatches(GpuCustomShuffleReaderExec), got $other")
    }
  }

  test("GPU shuffle conversion preserves BuildStaging tag and SinglePartition partitioning") {
    session.withActive {
      val logical = Range(0L, 10L, 1L, Some(2))
      val child = RangeExec(logical)
      child.setLogicalLink(logical)
      val stageExch = BuildStaging.wrap(child)
      val conf = new RapidsConf(Map.empty[String, String])
      val meta = GpuOverrides.wrapPlan(stageExch, conf, None)
      meta.tagForGpu()
      assert(meta.canThisBeReplaced)
      val converted = meta.convertIfNeeded().asInstanceOf[GpuShuffleExchangeExec]
      assert(converted.outputPartitioning == SinglePartition)
      assert(BuildStaging.isStagingExchange(converted))
    }
  }
}
