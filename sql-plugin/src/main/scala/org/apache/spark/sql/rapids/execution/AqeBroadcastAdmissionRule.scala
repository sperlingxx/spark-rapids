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

import java.util.IdentityHashMap

import scala.collection.mutable

import com.nvidia.spark.rapids.{ExecutorGpuMemoryRegistry, RapidsConf}
import com.nvidia.spark.rapids.shims.{AqeDriverlessRules, BroadcastExchangeShims}

import org.apache.spark.internal.Logging
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.SubqueryExpression
import org.apache.spark.sql.catalyst.optimizer.BuildLeft
import org.apache.spark.sql.catalyst.planning.ExtractEquiJoinKeys
import org.apache.spark.sql.catalyst.plans._
import org.apache.spark.sql.catalyst.plans.logical._
import org.apache.spark.sql.catalyst.rules.Rule
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{ExecSubqueryExpression, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{BroadcastQueryStageExec, LogicalQueryStage, QueryStageExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ReusedExchangeExec}
import org.apache.spark.sql.execution.joins.BroadcastHashJoinExec
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.shims.SparkSessionUtils

/** Shared tags describe a join occurrence, rather than all consumers of its build relation. */
object AqeBroadcastAdmissionRule {
  val originalHint = TreeNodeTag[JoinHint]("rapids.aqe.originalJoinHint")
  val deferredSide = TreeNodeTag[Boolean]("rapids.aqe.deferredBuildLeft")
  val requiredSide = TreeNodeTag[Boolean]("rapids.aqe.driverlessBuildLeft")
  val required = TreeNodeTag[Boolean]("rapids.aqe.driverlessRequired")
  private val deniedHints =
    TreeNodeTag[Map[Boolean, Option[HintInfo]]]("rapids.aqe.admissionDeniedHints")

  /** Restore only strategies suppressed by our previous pass, retaining Spark/user hints. */
  private def restoreAdmissionHints(join: Join): Join = {
    val denied = join.getTagValue(deniedHints).getOrElse(Map.empty)

    def restore(left: Boolean, hint: Option[HintInfo]): Option[HintInfo] = {
      if (hint.flatMap(_.strategy).contains(NO_BROADCAST_HASH)) {
        denied.getOrElse(left, hint)
      } else hint
    }

    val hint = JoinHint(restore(true, join.hint.leftHint), restore(false, join.hint.rightHint))
    val restored = join.copy(hint = hint)
    restored.copyTagsFrom(join)
    restored.unsetTagValue(deniedHints)
    restored
  }

  private[execution] def pendingReservation(
      exchange: GpuBroadcastExchangeExec, adaptiveThreshold: Long, maxBytes: Long): BigInt = {
    if (exchange.getTagValue(required).contains(true)) {
      BigInt(math.max(0L, math.min(adaptiveThreshold, maxBytes)))
    } else if (exchange.getTagValue(DriverlessBroadcastStage.eligible).contains(true)) {
      // Explicit broadcasts are not bounded by the adaptive threshold.
      BigInt(maxBytes)
    } else BigInt(0)
  }

  def enabled(conf: SQLConf): Boolean = {
    val rapids = new RapidsConf(conf)
    conf.adaptiveExecutionEnabled && rapids.isSqlEnabled && rapids.isSqlExecuteOnGPU &&
      rapids.isDriverlessBroadcastEnabled &&
      rapids.get(RapidsConf.DRIVERLESS_BROADCAST_ADMISSION_ENABLED)
  }

  private[execution] def threshold(conf: SQLConf): Long =
    conf.getConf(SQLConf.ADAPTIVE_AUTO_BROADCASTJOIN_THRESHOLD)
      .getOrElse(conf.autoBroadcastJoinThreshold)

  private[execution] def canBuild(joinType: JoinType, left: Boolean): Boolean = {
    joinType match {
      case Inner | Cross => true
      case RightOuter => left
      case LeftOuter | LeftSemi | LeftAnti | _: ExistenceJoin => !left
      case _ => false
    }
  }

  private[execution] def originalStrategy(join: Join, left: Boolean): Option[JoinStrategyHint] = {
    val hint = join.getTagValue(originalHint).getOrElse(join.hint)
    (if (left) hint.leftHint else hint.rightHint).flatMap(_.strategy)
  }

  private[execution] def eligible(plan: SparkPlan, conf: RapidsConf): Boolean = {
    val sparkConf = SparkSessionUtils.sessionFromPlan(plan).sparkContext.getConf
    !sparkConf.getBoolean("spark.shuffle.useOldFetchProtocol", false) &&
      DriverlessBroadcastEligibility.planRejections(plan, conf).isEmpty &&
      DriverlessBroadcastBuildAdmission.supportsSchema(plan.schema) &&
      DriverlessBroadcastStage.recomputesIdentically(plan) &&
      !plan.exists(_.expressions.exists(ExecSubqueryExpression.hasSubquery))
  }

  /** Called before GPU shadow conversion; tag only promotions made by this runtime rule. */
  def markRequiredBuilds(plan: SparkPlan): Unit = {
    plan.foreach {
      case join: BroadcastHashJoinExec =>
        val left = join.buildSide == BuildLeft
        if (join.logicalLink.exists(_.getTagValue(requiredSide).contains(left))) {
          val build = if (left) join.left else join.right
          build match {
            case exchange: BroadcastExchangeExec => exchange.setTagValue(required, true)
            case _ =>
          }
        }
      case _ =>
    }
  }

  /** A suppressed GPU planning failure must not turn our promotion into a driver collect. */
  def validatePreparedBuilds(plan: SparkPlan): Unit = {
    plan.foreach {
      case exchange: BroadcastExchangeExec if exchange.getTagValue(required).contains(true) =>
        if (!exchange.getTagValue(DriverlessBroadcastStage.eligible).contains(true)) {
          AqeDriverlessRules.rejectPlan(plan)
        }
      case _ =>
    }
  }

  def validateConvertedBuilds(plan: SparkPlan): Unit = {
    plan.foreach {
      case exchange: BroadcastExchangeExec if exchange.getTagValue(required).contains(true) =>
        throw new IllegalStateException(
          "AQE Driverless-only admission cannot execute a CPU broadcast exchange")
      case _ =>
    }
  }
}

/** Runs before JoinSelection. A rejected proposal has no persistent memory reservations. */
class AqeBroadcastAdmissionRule(session: SparkSession) extends Rule[LogicalPlan] with Logging {
  import AqeBroadcastAdmissionRule._

  private case class Candidate(join: Join, left: Boolean, stage: ShuffleQueryStageExec) {
    val stats: Statistics = stage.getRuntimeStatistics
  }

  protected def driverlessEligible(stage: ShuffleQueryStageExec, conf: RapidsConf): Boolean =
    stage.shuffle.isInstanceOf[GpuShuffleExchangeExec] && eligible(stage, conf)

  private def stageOf(plan: LogicalPlan): Option[ShuffleQueryStageExec] = plan match {
    case LogicalQueryStage(_, stage: ShuffleQueryStageExec) if stage.isMaterialized => Some(stage)
    case _ => None
  }

  private def budgetLimit(conf: RapidsConf): BigInt = {
    if (!conf.get(RapidsConf.DRIVERLESS_BROADCAST_MEMORY_BUDGET_ENABLED)) BigInt(-1)
    else {
      val explicit = conf.get(RapidsConf.DRIVERLESS_BROADCAST_MAX_TOTAL_BYTES)
      if (explicit >= 0) BigInt(explicit)
      else ExecutorGpuMemoryRegistry.minimumPoolBytes.map { pool =>
        (BigDecimal(pool) * BigDecimal(conf.get(
          RapidsConf.DRIVERLESS_BROADCAST_MAX_MEMORY_FRACTION))).toBigInt
      }.getOrElse(BigInt(conf.get(RapidsConf.DRIVERLESS_BROADCAST_FALLBACK_MAX_TOTAL_BYTES)))
    }
  }

  private def chargeExisting(plan: LogicalPlan, budget: QueryBroadcastMemoryBudget): Unit = {
    val seen = mutable.HashSet.empty[Int]

    def visit(node: SparkPlan): Unit = {
      node match {
        case stage: BroadcastQueryStageExec if seen.add(stage.id) =>
          val exchange = stage.plan match {
            case reused: ReusedExchangeExec => reused.child
            case other => other
          }
          exchange match {
            case gpu: GpuBroadcastExchangeExec =>
              if (stage.isMaterialized) {
                gpu.admittedDriverlessBuild.foreach { case (shuffle, _) =>
                  budget.committed(("shuffle", shuffle.shuffleId.toLong),
                    stage.getRuntimeStatistics.sizeInBytes)
                }
              } else {
                val bytes = pendingReservation(gpu, threshold(session.sessionState.conf),
                  BroadcastExchangeShims.getMaxBroadcastTableBytes(session.sessionState.conf))
                if (bytes > 0) budget.committed(("pending", gpu.id.toLong), bytes)
              }
            case _ =>
          }
          visit(stage.plan)
        case stage: QueryStageExec => visit(stage.plan)
        case reused: ReusedExchangeExec => visit(reused.child)
        case _ => node.children.foreach(visit)
      }
      node.expressions.foreach(_.foreach {
        case subquery: ExecSubqueryExpression => visit(subquery.plan)
        case _ =>
      })
    }

    plan.foreach {
      case LogicalQueryStage(_, physical) => visit(physical)
      case _ =>
    }
  }

  override def apply(plan: LogicalPlan): LogicalPlan = {
    val sqlConf = session.sessionState.conf
    if (!enabled(sqlConf)) return plan
    val restored = plan.transformDown {
      case join: Join if join.getTagValue(deniedHints).isDefined => restoreAdmissionHints(join)
    }
    val rapids = new RapidsConf(sqlConf)
    val limit = threshold(sqlConf)
    val maxBytes = BroadcastExchangeShims.getMaxBroadcastTableBytes(sqlConf)
    val budget = new QueryBroadcastMemoryBudget(budgetLimit(rapids))
    chargeExisting(restored, budget)
    val updates = new IdentityHashMap[Join, (JoinHint, Option[Boolean])]()
    val candidates = mutable.ArrayBuffer.empty[Candidate]

    restored.foreach {
      case join @ ExtractEquiJoinKeys(_, _, _, _, _, _, _, _)
          if !join.children.exists {
            case LogicalQueryStage(_, _: BroadcastQueryStageExec) => true
            case _ => false
          } =>
        val options = Seq(true, false).flatMap { left =>
          stageOf(if (left) join.left else join.right).filter { _ =>
            canBuild(join.joinType, left) && originalStrategy(join, left).isEmpty
          }.map(Candidate(join, left, _))
        }
        if (options.nonEmpty) {
          // Prevent the other side from being broadcast from static statistics in this replan.
          val rejected = join.hint.copy(
            leftHint = Some(join.hint.leftHint.getOrElse(HintInfo())
              .copy(strategy = Some(NO_BROADCAST_HASH))),
            rightHint = Some(join.hint.rightHint.getOrElse(HintInfo())
              .copy(strategy = Some(NO_BROADCAST_HASH))))
          // Do not override any explicit user strategy, including a BROADCAST hint.
          if (Seq(true, false).forall(originalStrategy(join, _).isEmpty)) {
            updates.put(join, (rejected, None))
            options.sortBy(_.stats.sizeInBytes).find { candidate =>
              BroadcastOrShufflePolicy.rejection(candidate.stats.sizeInBytes,
                candidate.stats.rowCount, limit, maxBytes,
                !join.exists(_.expressions.exists(SubqueryExpression.hasSubquery)) &&
                  driverlessEligible(candidate.stage, rapids)).isEmpty
            }.foreach(candidates += _)
          }
        }
      case _ =>
    }

    candidates.sortBy(_.stats.sizeInBytes).zipWithIndex.foreach { case (candidate, index) =>
      val reuse = DriverlessBroadcastStage.reuseDecision(candidate.stage, rapids)
      val key = reuse.shuffle.map(gpu => ("shuffle", gpu.shuffleId.toLong))
        .getOrElse(("repack", index.toLong))
      val join = candidate.join
      val oldHint = if (candidate.left) join.hint.leftHint else join.hint.rightHint
      // Only undo DJS for this deferred or staged join occurrence with an unmaterialized probe.
      val probe = if (candidate.left) join.right else join.left
      val ownedSide = join.getTagValue(deferredSide).contains(candidate.left) ||
        join.getTagValue(BuildStaging.stagedSide).contains(candidate.left)
      val clearDjs = ownedSide &&
        stageOf(probe).isEmpty && join.getTagValue(originalHint).isDefined
      val keepsShuffle = oldHint.flatMap(_.strategy).exists {
        case NO_BROADCAST_HASH | SHUFFLE_HASH => !clearDjs
        case _ => false
      }
      if (!keepsShuffle && budget.admit(key, candidate.stats.sizeInBytes)) {
        val chosenHint = oldHint.map(_.copy(strategy = None))
        val rejected = updates.get(join)._1
        val admitted = if (candidate.left) rejected.copy(leftHint = chosenHint)
          else rejected.copy(rightHint = chosenHint)
        updates.put(join, (admitted, Some(candidate.left)))
        logInfo(s"AQE Driverless admission: buildLeft=${candidate.left}, " +
          s"bytes=${candidate.stats.sizeInBytes}, reuse=${reuse.shuffle.isDefined}")
      }
    }

    restored.transformDown {
      case join: Join if updates.containsKey(join) =>
        val (hint, side) = updates.get(join)
        if (hint == join.hint && side == join.getTagValue(requiredSide)) join
        else {
          val updated = join.copy(hint = hint)
          updated.copyTagsFrom(join)
          updated.unsetTagValue(requiredSide)
          val denied = Seq(true, false).filterNot(side.contains).map { left =>
            left -> (if (left) join.hint.leftHint else join.hint.rightHint)
          }.toMap
          updated.setTagValue(deniedHints, denied)
          side.foreach(updated.setTagValue(requiredSide, _))
          updated
        }
    }
  }
}
