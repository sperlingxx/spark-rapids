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

import com.nvidia.spark.rapids.{GpuCoalesceBatches, RapidsConf}

import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, PartialMapperPartitionSpec, ShufflePartitionSpec, SparkPlan}
import org.apache.spark.sql.execution.adaptive.{AQEShuffleReadExec, ShuffleQueryStageExec}
import org.apache.spark.sql.execution.exchange.{ENSURE_REQUIREMENTS, ReusedExchangeExec, ShuffleExchangeExec, ShuffleExchangeLike}

/**
 * Helpers for stacked pre-partition build staging: materialize the build side in Wave 1 via a
 * 1-partition staging exchange underneath its unmaterialized hash exchange, then either reuse
 * the staging stage directly for Driverless broadcast or read it in parallel across mappers on
 * shuffle fallback.
 */
object BuildStaging {
  val stagingTag: TreeNodeTag[Boolean] = TreeNodeTag[Boolean]("rapids.aqe.buildStaging")
  val stagedSide: TreeNodeTag[Boolean] = TreeNodeTag[Boolean]("rapids.aqe.stagedBuildLeft")

  def wrap(buildChild: SparkPlan): ShuffleExchangeExec = {
    val stage = ShuffleExchangeExec(SinglePartition, buildChild, ENSURE_REQUIREMENTS)
    stage.setTagValue(stagingTag, true)
    stage
  }

  def isStagingExchange(plan: SparkPlan): Boolean = {
    plan match {
      case reused: ReusedExchangeExec =>
        isStagingExchange(reused.child)
      case exchange: ShuffleExchangeLike =>
        exchange.getTagValue(stagingTag).contains(true) &&
          exchange.outputPartitioning == SinglePartition
      case _ =>
        false
    }
  }

  def isStagingStage(stage: ShuffleQueryStageExec): Boolean = {
    stage.isMaterialized && isStagingExchange(stage.shuffle)
  }

  def isMaterializedShuffleChild(plan: SparkPlan): Boolean = {
    plan match {
      case stage: ShuffleQueryStageExec =>
        stage.isMaterialized
      case AQEShuffleReadExec(child, _) =>
        isMaterializedShuffleChild(child)
      case reader: GpuCustomShuffleReaderExec =>
        isMaterializedShuffleChild(reader.child)
      case batches: GpuCoalesceBatches =>
        isMaterializedShuffleChild(batches.child)
      case _ =>
        false
    }
  }

  def fallbackMapperSpecs(numMappers: Int, maxTasks: Int): Seq[ShufflePartitionSpec] = {
    require(numMappers > 0, s"numMappers must be positive, got $numMappers")
    require(maxTasks > 0, s"maxTasks must be positive, got $maxTasks")
    if (numMappers <= maxTasks) {
      (0 until numMappers).map { mapIndex =>
        PartialMapperPartitionSpec(mapIndex, 0, 1)
      }
    } else {
      val base = numMappers / maxTasks
      val remainder = numMappers % maxTasks
      (0 until maxTasks).map { taskIndex =>
        val start = taskIndex * base + math.min(taskIndex, remainder)
        val size = base + (if (taskIndex < remainder) 1 else 0)
        CoalescedMapperPartitionSpec(start, start + size, 1)
      }
    }
  }

  def expandBuildStagingReads(plan: SparkPlan, conf: RapidsConf): SparkPlan = {
    val maxTasks = conf.get(RapidsConf.AQE_PRE_PARTITION_STAGING_MAX_FALLBACK_READ_TASKS)
    plan.transformUp {
      case shuffle: ShuffleExchangeExec if shuffle.outputPartitioning != SinglePartition =>
        shuffle.child match {
          case stage: ShuffleQueryStageExec if isStagingStage(stage) =>
            val numMappers = stage.shuffle.numMappers
            if (numMappers > 1) {
              val specs = fallbackMapperSpecs(numMappers, maxTasks)
              shuffle.withNewChildren(Seq(AQEShuffleReadExec(stage, specs)))
            } else {
              shuffle
            }
          case _ =>
            shuffle
        }
    }
  }
}
