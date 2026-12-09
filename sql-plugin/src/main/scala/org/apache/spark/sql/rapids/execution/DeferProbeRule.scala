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

import scala.collection.mutable

import com.nvidia.spark.rapids.{DataFromReplacementRule, GpuCoalesceBatches, GpuExec, RapidsConf, RapidsMeta, SparkPlanMeta}
import com.nvidia.spark.rapids.shims.{BroadcastExchangeShims, ShimBinaryExecNode}

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, Like, PythonUDF, RLike, ScalaUDF, SortOrder}
import org.apache.spark.sql.catalyst.plans.JoinType
import org.apache.spark.sql.catalyst.plans.logical.{Aggregate, Filter, Join, LogicalPlan, NO_BROADCAST_HASH}
import org.apache.spark.sql.catalyst.plans.physical.{Partitioning, SinglePartition}
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.execution.{ExecSubqueryExpression, SortExec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{AQEShuffleReadExec, BroadcastQueryStageExec, LogicalQueryStage, QueryStageExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.{Exchange, ShuffleExchangeExec, ShuffleExchangeLike}
import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}
import org.apache.spark.sql.vectorized.ColumnarBatch

/** AQE sees the build as a dependency. Only the probe contributes rows or partitions. */
case class DeferExec(probe: SparkPlan, gate: SparkPlan) extends ShimBinaryExecNode {
  override def left: SparkPlan = probe
  override def right: SparkPlan = gate
  override def output: Seq[Attribute] = probe.output
  override def outputPartitioning: Partitioning = probe.outputPartitioning
  override def outputOrdering: Seq[SortOrder] = probe.outputOrdering
  override def supportsColumnar: Boolean = probe.supportsColumnar
  override protected def doExecute(): RDD[InternalRow] = probe.execute()
  override protected def doExecuteColumnar(): RDD[ColumnarBatch] = probe.executeColumnar()
}

case class GpuDeferExec(probe: SparkPlan, gate: SparkPlan) extends ShimBinaryExecNode with GpuExec {
  override def left: SparkPlan = probe
  override def right: SparkPlan = gate
  override def output: Seq[Attribute] = probe.output
  override def outputPartitioning: Partitioning = probe.outputPartitioning
  override def outputOrdering: Seq[SortOrder] = probe.outputOrdering
  override def coalesceAfter: Boolean = false
  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("GpuDeferExec requires columnar execution")
  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = probe.executeColumnar()
}

class GpuDeferMeta(
    plan: DeferExec,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule) extends SparkPlanMeta[DeferExec](plan, conf, parent, rule) {
  override def convertToGpu(): GpuExec =
    GpuDeferExec(childPlans.head.convertIfNeeded(), childPlans(1).convertIfNeeded())
}

object DeferProbeRule {
  private def completed(gate: SparkPlan): Boolean = gate match {
    case stage: QueryStageExec => stage.isMaterialized
    case AQEShuffleReadExec(child, _) => completed(child)
    case reader: GpuCustomShuffleReaderExec => completed(reader.child)
    case batches: GpuCoalesceBatches => completed(batches.child)
    case _ => false
  }

  def removeCompleted(plan: SparkPlan): SparkPlan = plan.transformUp {
    case DeferExec(probe, gate) if completed(gate) => probe
    case GpuDeferExec(probe, gate) if completed(gate) => probe
  }

  private def hasReduction(plan: LogicalPlan): Boolean = plan.exists {
    case LogicalQueryStage(logical, _) => hasReduction(logical)
    case _: Filter | _: Aggregate | _: Join => true
    case _ => false
  }

  private def unknownFilter(plan: LogicalPlan): Boolean =
    plan.exists {
      case LogicalQueryStage(logical, _) => unknownFilter(logical)
      case node => node.expressions.exists(_.exists {
        case _: Like | _: RLike | _: ScalaUDF | _: PythonUDF => true
        case _ => false
      })
    }

  private def hasProbeExchange(plan: SparkPlan): Boolean = plan.exists {
    case _: QueryStageExec | _: ShuffleExchangeLike => true
    case _ => false
  }

  private def hasUnmaterializedUpstream(plan: SparkPlan): Boolean = {
    plan.exists {
      case _: Exchange => true
      case stage: QueryStageExec => !stage.isMaterialized
      case _ => false
    }
  }

  private[execution] def readyOrBroadcastOnly(plan: SparkPlan): Boolean = !plan.exists {
    case _: DeferExec | _: GpuDeferExec | _: ShuffleExchangeLike => true
    case stage: QueryStageExec => !stage.isMaterialized &&
      !stage.isInstanceOf[BroadcastQueryStageExec]
    case node => node.expressions.exists(ExecSubqueryExpression.hasSubquery)
  }
}

/** Preparation runs before GPU tagging, so the build and its gate receive identical conversion. */
class DeferProbeRule(session: SparkSession) extends Rule[SparkPlan] {
  import AqeBroadcastAdmissionRule._

  private case class Candidate(
      buildLeft: Boolean,
      build: SparkPlan,
      probe: ShuffleExchangeExec,
      buildPlan: SparkPlan,
      probePlan: SparkPlan,
      naturallyGated: Boolean,
      stageable: Boolean)

  protected def driverlessEligible(build: SparkPlan, conf: RapidsConf): Boolean =
    eligible(build, conf)

  private def exchange(plan: SparkPlan): Option[SparkPlan] = {
    plan match {
      case sort: SortExec if sort.logicalLink.isEmpty =>
        exchange(sort.child)
      case shuffle: ShuffleExchangeExec =>
        shuffle.child match {
          case stage: ShuffleQueryStageExec
              if !stage.isMaterialized && BuildStaging.isStagingExchange(stage.shuffle) =>
            Some(stage)
          case _ =>
            Some(shuffle)
        }
      case stage: ShuffleQueryStageExec if !stage.isMaterialized =>
        Some(stage)
      case _ =>
        None
    }
  }

  private def estimate(plan: SparkPlan): BigInt =
    plan.logicalLink.orElse(plan.children.headOption.flatMap(_.logicalLink))
      .map(_.stats.sizeInBytes).getOrElse(BigInt(Long.MaxValue))

  private def buildChild(plan: SparkPlan): SparkPlan = plan match {
    case shuffle: ShuffleExchangeExec => shuffle.child
    case stage: ShuffleQueryStageExec => stage.shuffle.child
  }

  private def wrap(plan: SparkPlan, gate: SparkPlan): SparkPlan = plan match {
    case sort: SortExec => sort.withNewChildren(Seq(wrap(sort.child, gate)))
    case shuffle: ShuffleExchangeExec =>
      shuffle.withNewChildren(Seq(DeferExec(shuffle.child, gate)))
  }

  private def replaceBuildWithStaged(
      plan: SparkPlan,
      stageExch: ShuffleExchangeExec): SparkPlan = {
    plan match {
      case sort: SortExec =>
        sort.withNewChildren(Seq(replaceBuildWithStaged(sort.child, stageExch)))
      case shuffle: ShuffleExchangeExec =>
        shuffle.withNewChildren(Seq(stageExch))
    }
  }

  private def shouldStageBuild(
      build: SparkPlan,
      buildBytes: BigInt,
      cap: Long,
      unknownFilter: Boolean,
      rapids: RapidsConf,
      nonStagedExchanges: Set[SparkPlan]): Boolean = {
    build match {
      case shuffle: ShuffleExchangeExec
          if shuffle.outputPartitioning != SinglePartition &&
            !BuildStaging.isStagingExchange(shuffle.child) &&
            shuffle.child.logicalLink.isDefined &&
            !nonStagedExchanges.contains(shuffle.canonicalized) =>
        buildBytes <= rapids.get(RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_BUILD_BYTES) &&
          (unknownFilter || BigDecimal(buildBytes) <= BigDecimal(cap) * BigDecimal(
            rapids.get(RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_THRESHOLD_MULTIPLE)))
      case _ =>
        false
    }
  }

  private def selectCandidate(
      join: SparkPlan,
      joinType: JoinType,
      left: SparkPlan,
      right: SparkPlan,
      rapids: RapidsConf,
      nonStagedExchanges: Set[SparkPlan]): Option[(Join, Candidate)] = {
    val logical = join.logicalLink.collect { case value: Join => value }
    if (logical.isEmpty ||
        !Seq(true, false).forall(originalStrategy(logical.get, _).isEmpty)) {
      None
    } else {
      val logicalJoin = logical.get
      val cap = math.min(threshold(session.sessionState.conf),
        BroadcastExchangeShims.getMaxBroadcastTableBytes(session.sessionState.conf))
      if (cap <= 0) {
        None
      } else {
        val naturallyGatedEnabled =
          rapids.get(RapidsConf.AQE_PRE_PARTITION_STAGING_NATURALLY_GATED_ENABLED)
        val existingStagedSide = logicalJoin.getTagValue(BuildStaging.stagedSide)
        val candidates = Seq(true, false).flatMap { buildLeft =>
          val buildPlan = if (buildLeft) left else right
          val probePlan = if (buildLeft) right else left
          val buildOpt = exchange(buildPlan)
          val probeOpt = exchange(probePlan).collect { case value: ShuffleExchangeExec => value }
          val sideHint = if (buildLeft) logicalJoin.hint.leftHint else logicalJoin.hint.rightHint
          val rejectedByAdmission = sideHint.flatMap(_.strategy).contains(NO_BROADCAST_HASH)
          if (canBuild(joinType, buildLeft) &&
              buildOpt.isDefined && probeOpt.isDefined &&
              !rejectedByAdmission &&
              !existingStagedSide.exists(_ != buildLeft)) {
            val build = buildOpt.get
            val probe = probeOpt.get
            val child = buildChild(build)
            val probeHasExchange = DeferProbeRule.hasProbeExchange(probe.child)
            // Case 1 defers probes without upstream exchanges; Case 2 stages naturally-gated
            // builds without DeferExec when the probe already waits on upstream stages (or when
            // keeping an in-flight staged build pinned across sibling replans).
            val allowedByProbeShape = if (!probeHasExchange) {
              true
            } else {
              naturallyGatedEnabled &&
                (DeferProbeRule.hasUnmaterializedUpstream(probe.child) ||
                  existingStagedSide.contains(buildLeft))
            }
            if (allowedByProbeShape && !BuildStaging.isMaterializedShuffleChild(child)) {
              val buildBytes = estimate(build)
              val probeBytes = estimate(probe)
              // Logical operators survive GPU conversion of an in-flight build query stage.
              val buildLogical = if (buildLeft) logicalJoin.left else logicalJoin.right
              val hasReduction = DeferProbeRule.hasReduction(buildLogical)
              val unknownFilter = DeferProbeRule.unknownFilter(buildLogical)
              val baseEligible = buildBytes > 0 &&
                buildBytes <= rapids.get(RapidsConf.AQE_PROBE_DEFERRAL_MAX_BUILD_BYTES) &&
                probeBytes >= rapids.get(RapidsConf.AQE_PROBE_DEFERRAL_MIN_PROBE_BYTES) &&
                BigDecimal(probeBytes) >= BigDecimal(buildBytes) *
                  BigDecimal(rapids.get(RapidsConf.AQE_PROBE_DEFERRAL_MIN_RATIO)) &&
                (unknownFilter || BigDecimal(buildBytes) <= BigDecimal(cap) * BigDecimal(
                  rapids.get(RapidsConf.AQE_PROBE_DEFERRAL_MAX_THRESHOLD_MULTIPLE))) &&
                hasReduction && !build.canonicalized.fastEquals(probe.canonicalized) &&
                DeferProbeRule.readyOrBroadcastOnly(child) && driverlessEligible(child, rapids)
              if (baseEligible) {
                val stageable = shouldStageBuild(build, buildBytes, cap, unknownFilter, rapids,
                  nonStagedExchanges)
                if (!probeHasExchange || stageable) {
                  Some(Candidate(
                    buildLeft = buildLeft,
                    build = build,
                    probe = probe,
                    buildPlan = buildPlan,
                    probePlan = probePlan,
                    naturallyGated = probeHasExchange,
                    stageable = stageable))
                } else {
                  None
                }
              } else {
                None
              }
            } else {
              None
            }
          } else {
            None
          }
        }.sortBy { candidate =>
          estimate(candidate.build)
        }
        candidates.headOption.map { chosen =>
          (logicalJoin, chosen)
        }
      }
    }
  }

  private def nonStagedExchanges(plan: SparkPlan, rapids: RapidsConf): Set[SparkPlan] = {
    val totalCounts = mutable.HashMap.empty[SparkPlan, Int]
    val stagedCounts = mutable.HashMap.empty[SparkPlan, Int]

    def recordStaged(
        join: SparkPlan,
        joinType: JoinType,
        left: SparkPlan,
        right: SparkPlan): Unit = {
      selectCandidate(join, joinType, left, right, rapids, Set.empty)
        .filter { case (_, candidate) => candidate.stageable }
        .foreach { case (_, candidate) =>
          val key = candidate.build.canonicalized
          stagedCounts.update(key, stagedCounts.getOrElse(key, 0) + 1)
        }
    }

    def visit(node: SparkPlan): Unit = {
      node match {
        case defer: DeferExec =>
          visit(defer.probe)
        case defer: GpuDeferExec =>
          visit(defer.probe)
        case _ =>
          node match {
            case shuffle: ShuffleExchangeExec if !BuildStaging.isStagingExchange(shuffle) =>
              val key = shuffle.canonicalized
              totalCounts.update(key, totalCounts.getOrElse(key, 0) + 1)
            case join: SortMergeJoinExec if !join.isSkewJoin =>
              recordStaged(join, join.joinType, join.left, join.right)
            case join: ShuffledHashJoinExec if !join.isSkewJoin =>
              recordStaged(join, join.joinType, join.left, join.right)
            case _ =>
          }
          node.children.foreach(visit)
      }
      node.expressions.foreach { expr =>
        expr.foreach {
          case subquery: ExecSubqueryExpression =>
            visit(subquery.plan)
          case _ =>
        }
      }
    }

    visit(plan)
    totalCounts.collect {
      case (canonical, total) if total > stagedCounts.getOrElse(canonical, 0) =>
        canonical
    }.toSet
  }

  private def maybeDefer(
      join: SparkPlan,
      joinType: JoinType,
      left: SparkPlan,
      right: SparkPlan,
      rapids: RapidsConf,
      nonStaged: Set[SparkPlan]): SparkPlan = {
    selectCandidate(join, joinType, left, right, rapids, nonStaged).map {
      case (logicalJoin, candidate) =>
        if (candidate.stageable) {
          val stageExch = BuildStaging.wrap(buildChild(candidate.build))
          logicalJoin.setTagValue(BuildStaging.stagedSide, candidate.buildLeft)
          val newBuild = replaceBuildWithStaged(candidate.buildPlan, stageExch)
          if (candidate.naturallyGated) {
            if (candidate.buildLeft) {
              join.withNewChildren(Seq(newBuild, right))
            } else {
              join.withNewChildren(Seq(left, newBuild))
            }
          } else {
            logicalJoin.setTagValue(deferredSide, candidate.buildLeft)
            val newProbe = wrap(candidate.probePlan, stageExch)
            if (candidate.buildLeft) {
              join.withNewChildren(Seq(newBuild, newProbe))
            } else {
              join.withNewChildren(Seq(newProbe, newBuild))
            }
          }
        } else {
          logicalJoin.setTagValue(deferredSide, candidate.buildLeft)
          val newProbe = wrap(candidate.probePlan, candidate.build)
          if (candidate.buildLeft) {
            join.withNewChildren(Seq(left, newProbe))
          } else {
            join.withNewChildren(Seq(newProbe, right))
          }
        }
    }.getOrElse(join)
  }

  override def apply(plan: SparkPlan): SparkPlan = {
    val sqlConf = session.sessionState.conf
    if (!enabled(sqlConf)) return plan
    // Record once, before DynamicJoinSelection can introduce indistinguishable strategy hints.
    plan.foreach { node =>
      node.logicalLink.foreach(_.foreach {
        case join: Join if join.getTagValue(originalHint).isEmpty =>
          join.setTagValue(originalHint, join.hint)
        case _ =>
      })
    }
    val cleaned = DeferProbeRule.removeCompleted(plan)
    if (!sqlConf.exchangeReuseEnabled ||
        !RapidsConf.AQE_PROBE_DEFERRAL_ENABLED.get(sqlConf)) {
      return cleaned
    }
    val rapids = new RapidsConf(sqlConf)
    val nonStaged = nonStagedExchanges(cleaned, rapids)
    cleaned.transformUp {
      case join: SortMergeJoinExec if !join.isSkewJoin =>
        maybeDefer(join, join.joinType, join.left, join.right, rapids, nonStaged)
      case join: ShuffledHashJoinExec if !join.isSkewJoin =>
        maybeDefer(join, join.joinType, join.left, join.right, rapids, nonStaged)
    }
  }
}
