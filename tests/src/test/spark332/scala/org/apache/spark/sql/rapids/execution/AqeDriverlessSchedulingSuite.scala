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

import com.nvidia.spark.rapids.{GpuCoalesceBatches, GpuFilterExec, GpuRangeExec, GpuSinglePartitioning, RapidsConf, TargetSize}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.catalyst.expressions.{And, EqualTo, LessThan, Literal, ScalarSubquery}
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.logical.{HintInfo, Join, JoinHint, LocalRelation, NO_BROADCAST_HASH, PREFER_SHUFFLE_HASH}
import org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution.{CoalescedPartitionSpec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{AdaptiveSparkPlanExec, AQEShuffleReadExec, Cost, CostEvaluator, LogicalQueryStage, QueryStageExec, ShuffleQueryStageExec, SimpleCost}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ENSURE_REQUIREMENTS, ShuffleExchangeExec}
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, SortMergeJoinExec}
import org.apache.spark.sql.functions.broadcast

/** Deliberately rejects BHJ replans; the original E6-gated shuffle plan must still finish. */
class RejectBroadcastReplan extends CostEvaluator {
  override def evaluateCost(plan: SparkPlan): Cost =
    SimpleCost(if (plan.exists(_.isInstanceOf[BroadcastHashJoinExec])) 1000L else 0L)
}

/**
 * Executes the real admission and scheduling rules on CPU shuffles. Only Driverless eligibility
 * is substituted: GPU transport, conversion and strict fallback are covered separately.
 */
class AqeDriverlessSchedulingSuite extends AnyFunSuite with BeforeAndAfterAll {
  private var session: SparkSession = _
  private var rejectPreparedBroadcast = false
  private var rejectedProposals = 0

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
                stage: ShuffleQueryStageExec, conf: RapidsConf): Boolean = true
          }
        }
        extensions.injectQueryStagePrepRule { spark =>
          new DeferProbeRule(spark) {
            override protected def driverlessEligible(
                build: SparkPlan, conf: RapidsConf): Boolean = true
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
      if (session != null) session.stop()
    } finally {
      super.afterAll()
    }
  }

  private def query(rows: Int, sibling: Boolean = false, hinted: Boolean = false): DataFrame = {
    val probe = session.range(0, 10000, 1, 4).selectExpr("id as pk")
    val filtered = session.range(0, 1000, 1, 4).where(s"id < $rows").selectExpr("id as bk")
    val build = if (sibling) {
      val nation = broadcast(session.range(0, rows, 1, 1).selectExpr("id as nk"))
      filtered.join(nation, filtered("bk") === nation("nk"), "left_semi").select("bk")
    } else filtered
    val selected = if (hinted) build.hint("merge") else build
    probe.join(selected, probe("pk") === selected("bk")).select("pk")
  }

  private def run(frame: DataFrame, rows: Int): SparkPlan = {
    val executor = Executors.newSingleThreadExecutor()
    val future = executor.submit(new Callable[Array[Long]] {
      override def call(): Array[Long] = frame.collect().map(_.getLong(0)).sorted
    })
    try {
      assert(future.get(30, TimeUnit.SECONDS).toSeq == (0L until rows.toLong))
      val finalPlan = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].executedPlan
      // Spark 4 wraps the final plan in a ResultQueryStageExec.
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

  private def shuffleIds(plan: SparkPlan): Set[Int] = {
    plan match {
      case stage: ShuffleQueryStageExec =>
        Set(stage.shuffle.asInstanceOf[ShuffleExchangeExec].shuffleDependency.shuffleId) ++
          shuffleIds(stage.shuffle.child)
      case stage: QueryStageExec => shuffleIds(stage.plan)
      case _ => plan.children.flatMap(shuffleIds).toSet
    }
  }

  Seq(1, 4).foreach { rows =>
    test(s"$rows-row build becomes BHJ with only the build shuffle") {
      val frame = query(rows)
      val initial = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
      assert(initial.exists(_.isInstanceOf[DeferExec]), initial.treeString)
      val finalPlan = run(frame, rows)
      assert(finalPlan.exists(_.isInstanceOf[BroadcastHashJoinExec]), finalPlan.treeString)
      assert(shuffleIds(finalPlan).size == 1, finalPlan.treeString)
    }
  }

  test("zero replica budget keeps the join shuffled and releases its gate") {
    session.conf.set("spark.rapids.sql.driverlessBroadcast.memoryBudget.enabled", "true")
    session.conf.set("spark.rapids.sql.driverlessBroadcast.maxTotalBytes", "0")
    try {
      val finalPlan = run(query(4), 4)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
      assert(shuffleIds(finalPlan).size == 3, finalPlan.treeString)
    } finally {
      session.conf.unset("spark.rapids.sql.driverlessBroadcast.memoryBudget.enabled")
      session.conf.unset("spark.rapids.sql.driverlessBroadcast.maxTotalBytes")
    }
  }

  test("admission disabled leaves initial staging unchanged") {
    session.conf.set("spark.rapids.sql.driverlessBroadcast.admission.enabled", "false")
    try {
      val frame = query(4)
      assert(!frame.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
        .initialPlan.exists(_.isInstanceOf[DeferExec]))
      run(frame, 4)
    } finally {
      session.conf.set("spark.rapids.sql.driverlessBroadcast.admission.enabled", "true")
    }
  }

  test("large build stays shuffled and the gate releases") {
    val frame = query(900)
    val finalPlan = run(frame, 900)
    assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
    assert(shuffleIds(finalPlan).size == 3, finalPlan.treeString)
  }

  test("large build above hybrid staging ceiling falls back via Hash-First deferral") {
    session.conf.set(
      "spark.rapids.sql.aqe.probeDeferral.prePartitionStaging.maxBuildBytes", "1024")
    try {
      val frame = query(900)
      val initial = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
      assert(initial.exists(_.isInstanceOf[DeferExec]), initial.treeString)
      assert(!initial.exists {
        case shuffle: ShuffleExchangeExec => BuildStaging.isStagingExchange(shuffle)
        case _ => false
      }, initial.treeString)
      val finalPlan = run(frame, 900)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
      assert(shuffleIds(finalPlan).size == 2, finalPlan.treeString)
    } finally {
      session.conf.unset(
        "spark.rapids.sql.aqe.probeDeferral.prePartitionStaging.maxBuildBytes")
    }
  }

  test("rejecting cost evaluator cannot strand the old gated plan") {
    session.conf.set("spark.sql.adaptive.customCostEvaluatorClass",
      classOf[RejectBroadcastReplan].getName)
    try {
      val frame = query(4)
      assert(frame.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
        .initialPlan.exists(_.isInstanceOf[DeferExec]))
      val finalPlan = run(frame, 4)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
    } finally {
      session.conf.unset("spark.sql.adaptive.customCostEvaluatorClass")
    }
  }

  test("exchange reuse off bypasses deferral and never duplicates a gate build") {
    session.conf.set("spark.sql.exchange.reuse", "false")
    try {
      val frame = query(4)
      assert(!frame.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
        .initialPlan.exists(_.isInstanceOf[DeferExec]))
      run(frame, 4)
    } finally {
      session.conf.set("spark.sql.exchange.reuse", "true")
    }
  }

  test("explicit user merge strategy is preserved") {
    val frame = query(4, hinted = true)
    val finalPlan = run(frame, 4)
    assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
  }

  test("broadcast-only build dependency does not launch the probe early") {
    val frame = query(4, sibling = true)
    val initial = frame.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec].initialPlan
    assert(initial.exists(_.isInstanceOf[DeferExec]), initial.treeString)
    val finalPlan = run(frame, 4)
    assert(shuffleIds(finalPlan).size == 1, finalPlan.treeString)
  }

  private lazy val materializedSides: (ShuffleQueryStageExec, ShuffleQueryStageExec) = {
    session.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
    try {
      // An outer join prevents predicate propagation from shrinking the intended large side.
      val probe = session.range(0, 10000, 1, 4).selectExpr("id as pk")
      val build = session.range(0, 1000, 1, 4).where("id < 4").selectExpr("id as bk")
      val frame = probe.join(build, probe("pk") === build("bk"), "left_outer")
      assert(frame.collect().length == 10000)
      val executed = frame.queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec].executedPlan
      val plan = executed match {
        case stage: QueryStageExec => stage.plan
        case other => other
      }
      val stages = plan.collect { case stage: ShuffleQueryStageExec => stage }
      (stages.find(_.output.head.name == "pk").get,
        stages.find(_.output.head.name == "bk").get)
    } finally {
      session.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "2048")
    }
  }

  private def logicalJoin(left: ShuffleQueryStageExec, right: ShuffleQueryStageExec,
      hint: JoinHint = JoinHint.NONE): Join = {
    val join = Join(LogicalQueryStage(LocalRelation(left.output), left),
      LogicalQueryStage(LocalRelation(right.output), right), Inner,
      Some(EqualTo(left.output.head, right.output.head)), hint)
    join.setTagValue(AqeBroadcastAdmissionRule.originalHint, JoinHint.NONE)
    join
  }

  private def admission = new AqeBroadcastAdmissionRule(session) {
    override protected def driverlessEligible(
        stage: ShuffleQueryStageExec, conf: RapidsConf): Boolean = true
  }

  test("admission denial in an earlier wave does not poison the unfinished side") {
    val (large, small) = materializedSides
    val pending = small.copy()
    val first = admission(logicalJoin(large, pending)).asInstanceOf[Join]
    assert(first.hint.rightHint.flatMap(_.strategy).contains(NO_BROADCAST_HASH))
    val nextWave = first.copy(right = logicalJoin(large, small).right)
    nextWave.copyTagsFrom(first)
    val second = admission(nextWave).asInstanceOf[Join]
    assert(second.getTagValue(AqeBroadcastAdmissionRule.requiredSide).contains(false))
    assert(!second.hint.rightHint.flatMap(_.strategy).contains(NO_BROADCAST_HASH))
  }

  test("PREFER_SHUFFLE_HASH still permits a non-deferred broadcast") {
    val (large, small) = materializedSides
    val hint = JoinHint(None, Some(HintInfo(strategy = Some(PREFER_SHUFFLE_HASH))))
    val admitted = admission(logicalJoin(large, small, hint)).asInstanceOf[Join]
    assert(admitted.getTagValue(AqeBroadcastAdmissionRule.requiredSide).contains(false))
  }

  test("Spark NO_BROADCAST_HASH survives admission passes on a non-deferred join") {
    val (large, small) = materializedSides
    val hint = JoinHint(None, Some(HintInfo(strategy = Some(NO_BROADCAST_HASH))))
    val rejected = admission(admission(logicalJoin(large, small, hint))).asInstanceOf[Join]
    assert(rejected.getTagValue(AqeBroadcastAdmissionRule.requiredSide).isEmpty)
  }

  test("unsupported GPU broadcast proposal returns to the valid shuffled plan") {
    rejectPreparedBroadcast = true
    rejectedProposals = 0
    try {
      val finalPlan = run(query(4), 4)
      assert(rejectedProposals > 0)
      assert(finalPlan.exists(_.isInstanceOf[SortMergeJoinExec]), finalPlan.treeString)
    } finally {
      rejectPreparedBroadcast = false
    }
  }

  test("completed gates are removed through CPU and GPU shuffle reader wrappers") {
    val (probe, build) = materializedSides
    val specs = Seq(CoalescedPartitionSpec(0, build.shuffle.numPartitions))
    val gates = Seq[SparkPlan](build, AQEShuffleReadExec(build, specs),
      GpuCustomShuffleReaderExec(build, specs),
      GpuCoalesceBatches(GpuCustomShuffleReaderExec(build, specs), TargetSize(1024)))
    gates.foreach { gate =>
      assert(DeferProbeRule.removeCompleted(DeferExec(probe, gate)) eq probe)
      assert(DeferProbeRule.removeCompleted(GpuDeferExec(probe, gate)) eq probe)
    }
  }

  Seq(false, true).foreach { rejectReplan =>
    test(s"upstream probe shuffle is not gated with coalescing; rejectReplan=$rejectReplan") {
      session.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
      session.conf.set("spark.sql.adaptive.localShuffleReader.enabled", "true")
      if (rejectReplan) {
        session.conf.set("spark.sql.adaptive.customCostEvaluatorClass",
          classOf[RejectBroadcastReplan].getName)
      }
      try {
        val probe = session.range(10000).repartition(7).selectExpr("id as pk")
        val rows = if (rejectReplan) 4 else 900
        val build = session.range(1000).where(s"id < $rows").selectExpr("id as bk")
        val frame = probe.join(build, probe("pk") === build("bk")).select("pk")
        val initial = frame.queryExecution.executedPlan
          .asInstanceOf[AdaptiveSparkPlanExec].initialPlan
        assert(!initial.exists(_.isInstanceOf[DeferExec]), initial.treeString)
        val finalPlan = run(frame, rows)
        assert(!finalPlan.exists(_.isInstanceOf[DeferExec]), finalPlan.treeString)
      } finally {
        session.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "false")
        session.conf.set("spark.sql.adaptive.localShuffleReader.enabled", "false")
        session.conf.unset("spark.sql.adaptive.customCostEvaluatorClass")
      }
    }
  }


  test("an in-flight GPU build remains deferred during sibling replanning") {
    session.conf.set("spark.rapids.sql.aqe.probeDeferral.enabled", "false")
    val initial = try {
      query(4).queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec].initialPlan
    } finally {
      session.conf.set("spark.rapids.sql.aqe.probeDeferral.enabled", "true")
    }
    val build = initial.collectFirst {
      case shuffle: ShuffleExchangeExec if shuffle.output.head.name == "bk" => shuffle
    }.get
    val gpuFilter = GpuFilterExec(Literal(true),
      GpuRangeExec(0, 1000, 1, 4, build.output, 1024))()
    val gpuShuffle = GpuShuffleExchangeExec(GpuSinglePartitioning, gpuFilter,
      ENSURE_REQUIREMENTS)(build.outputPartitioning)
    val stage = ShuffleQueryStageExec(99, gpuShuffle, build.canonicalized)
    build.logicalLink.orElse(build.child.logicalLink).foreach(stage.setLogicalLink)
    assert(stage.logicalLink.isDefined)
    val replanned = initial.transformUp {
      case exchange: ShuffleExchangeExec if exchange eq build => stage
    }
    val rule = new DeferProbeRule(session) {
      override protected def driverlessEligible(build: SparkPlan, conf: RapidsConf): Boolean = true
    }
    val deferred = rule(replanned)
    assert(deferred.exists {
      case DeferExec(_, gate) => gate eq stage
      case _ => false
    }, deferred.treeString)
  }

  test("pending budget ignores standard broadcasts and bounds required Driverless builds") {
    val (_, small) = materializedSides
    val cpu = BroadcastExchangeExec(IdentityBroadcastMode, small)
    val gpu = GpuBroadcastExchangeExec(IdentityBroadcastMode, small)(cpu)
    val cap = 8L << 30
    val budget = new QueryBroadcastMemoryBudget(4L << 30)
    val standard = AqeBroadcastAdmissionRule.pendingReservation(gpu, 2048, cap)
    assert(standard == 0)
    budget.committed(("pending", gpu.id.toLong), standard)
    assert(budget.admit(("repack", 1L), 1024))
    gpu.setTagValue(AqeBroadcastAdmissionRule.required, true)
    assert(AqeBroadcastAdmissionRule.pendingReservation(gpu, 2048, cap) == 2048)
    gpu.unsetTagValue(AqeBroadcastAdmissionRule.required)
    gpu.setTagValue(DriverlessBroadcastStage.eligible, true)
    assert(AqeBroadcastAdmissionRule.pendingReservation(gpu, 2048, cap) == cap)
  }


  test("a transient budget denial can be reconsidered in a later pass") {
    val (large, small) = materializedSides
    session.conf.set("spark.rapids.sql.driverlessBroadcast.memoryBudget.enabled", "true")
    session.conf.set("spark.rapids.sql.driverlessBroadcast.maxTotalBytes", "0")
    try {
      val rejected = admission(logicalJoin(large, small)).asInstanceOf[Join]
      assert(rejected.getTagValue(AqeBroadcastAdmissionRule.requiredSide).isEmpty)
      session.conf.set("spark.rapids.sql.driverlessBroadcast.maxTotalBytes", "4g")
      val admitted = admission(rejected).asInstanceOf[Join]
      assert(admitted.getTagValue(AqeBroadcastAdmissionRule.requiredSide).contains(false))
    } finally {
      session.conf.unset("spark.rapids.sql.driverlessBroadcast.memoryBudget.enabled")
      session.conf.unset("spark.rapids.sql.driverlessBroadcast.maxTotalBytes")
    }
  }


  test("a subquery in the join condition is not admitted from build-only eligibility") {
    val (large, small) = materializedSides
    val join = logicalJoin(large, small)
    val subquery = ScalarSubquery(session.range(10).selectExpr("max(id)")
      .queryExecution.optimizedPlan)
    val condition = And(join.condition.get, LessThan(Literal(0L), subquery))
    val proposed = join.copy(condition = Some(condition))
    proposed.copyTagsFrom(join)
    val rejected = admission(proposed).asInstanceOf[Join]
    assert(rejected.getTagValue(AqeBroadcastAdmissionRule.requiredSide).isEmpty)
  }

}
