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

import scala.concurrent.duration.Duration

import com.nvidia.spark.rapids.{DatabricksShimVersion, RapidsConf, SparkShimVersion}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, AttributeReference, LessThan, Literal, Rand}
import org.apache.spark.sql.catalyst.plans.physical.SinglePartition
import org.apache.spark.sql.execution.{CoalescedMapperPartitionSpec, CoalescedPartitionSpec, FilterExec, PartialMapperPartitionSpec, PartialReducerPartitionSpec, ProjectExec, ShufflePartitionSpec}
import org.apache.spark.sql.execution.exchange.{ReusedExchangeExec, ShuffleExchangeExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types._
import org.apache.spark.storage.BlockManagerId

class DriverlessBroadcastBuildAdmissionSuite extends AnyFunSuite {
  test("build shuffle reuse accepts complete mapper reads including splits and groups") {
    val split: Seq[ShufflePartitionSpec] = Seq(
      PartialMapperPartitionSpec(0, 0, 1), PartialMapperPartitionSpec(0, 1, 3),
      PartialMapperPartitionSpec(1, 0, 3))
    assert(DriverlessBroadcastStage.coversWholeShuffle(split.reverse, 2, 3))
    val grouped: Seq[ShufflePartitionSpec] = Seq(CoalescedMapperPartitionSpec(0, 2, 3),
      CoalescedMapperPartitionSpec(2, 4, 3))
    assert(DriverlessBroadcastStage.coversWholeShuffle(grouped, 4, 3))
  }

  test("build shuffle reuse accepts complete coalesced reducer reads") {
    // AQE partition coalescing leaves these reads when the local shuffle reader does not run.
    val whole: Seq[ShufflePartitionSpec] = Seq(CoalescedPartitionSpec(0, 3))
    assert(DriverlessBroadcastStage.coversWholeShuffle(whole, 2, 3))
    val split: Seq[ShufflePartitionSpec] = Seq(CoalescedPartitionSpec(1, 3),
      CoalescedPartitionSpec(0, 1))
    assert(DriverlessBroadcastStage.coversWholeShuffle(split, 2, 3))
  }

  test("build shuffle reuse rejects omitted, repeated, invalid and skewed block ranges") {
    val complete: Seq[ShufflePartitionSpec] = Seq(
      PartialMapperPartitionSpec(0, 0, 3), PartialMapperPartitionSpec(1, 0, 3))
    val invalid: Seq[Seq[ShufflePartitionSpec]] = Seq(
      Seq.empty,
      complete.take(1),
      complete ++ complete,
      Seq(PartialMapperPartitionSpec(0, 0, 2), PartialMapperPartitionSpec(1, 0, 3)),
      complete :+ PartialMapperPartitionSpec(0, 1, 2),
      Seq(PartialMapperPartitionSpec(-1, 0, 3), PartialMapperPartitionSpec(1, 0, 3)),
      Seq(PartialMapperPartitionSpec(0, 0, 4), PartialMapperPartitionSpec(1, 1, 3)),
      Seq(CoalescedMapperPartitionSpec(0, 2, 2)),
      Seq(CoalescedMapperPartitionSpec(0, 3, 3)),
      Seq(PartialReducerPartitionSpec(0, 0, 2, 1L)),
      Seq(CoalescedPartitionSpec(0, 1)),
      Seq(CoalescedPartitionSpec(0, 2), CoalescedPartitionSpec(1, 3)),
      Seq(CoalescedPartitionSpec(0, 1), CoalescedPartitionSpec(2, 3)),
      Seq(CoalescedPartitionSpec(0, 4)),
      Seq(CoalescedPartitionSpec(0, 2), PartialReducerPartitionSpec(2, 0, 2, 1L)))
    invalid.foreach { specs =>
      withClue(s"Unexpected reuse of $specs: ") {
        assert(!DriverlessBroadcastStage.coversWholeShuffle(specs, 2, 3))
      }
    }
    assert(!DriverlessBroadcastStage.coversWholeShuffle(Seq(CoalescedPartitionSpec(0, 3)), 0, 3))
  }

  test("driverless platform admission excludes Databricks without excluding Apache Spark") {
    Seq(DatabricksShimVersion(4, 0, 0, "17.3"),
      DatabricksShimVersion(4, 1, 0, "18.3")).foreach { version =>
      assert(DriverlessBroadcastPolicy.platformRejection(version).exists(_.contains("Databricks")))
    }
    Seq(SparkShimVersion(3, 3, 0), SparkShimVersion(3, 5, 3),
      SparkShimVersion(4, 1, 3), SparkShimVersion(4, 2, 0)).foreach { version =>
      assert(DriverlessBroadcastPolicy.platformRejection(version).isEmpty)
    }
  }

  test("single-batch row admission accepts the boundary and rejects overflow") {
    Seq(0L, 1L, Int.MaxValue.toLong).foreach(
      DriverlessBroadcastBuildAdmission.requireSupportedRowCount)
    Seq(-1L, Int.MaxValue.toLong + 1, Long.MaxValue).foreach { rows =>
      val error = intercept[IllegalArgumentException] {
        DriverlessBroadcastBuildAdmission.requireSupportedRowCount(rows)
      }
      assert(error.getMessage.contains(rows.toString))
    }
  }

  test("disabled broadcast timeout and huge positive timeouts remain infinite") {
    val conf = new SQLConf
    conf.setConfString("spark.sql.broadcastTimeout", "-1")
    assert(DriverlessBroadcastBuildAdmission.waitTimeout(conf.broadcastTimeout) == Duration.Inf)
    assert(DriverlessBroadcastBuildAdmission.waitTimeout(Long.MaxValue) == Duration.Inf)
    assert(DriverlessBroadcastBuildAdmission.waitTimeout(300) == Duration(300, "seconds"))
    assert(DriverlessBroadcastBuildAdmission.waitTimeout(0) == Duration.Zero)
  }

  test("non-determinism in a build projection or filter declines the driverless path") {
    val key = AttributeReference("key", IntegerType)()
    val scan = DriverlessBroadcastTestShim.scan(Seq(key), Seq(InternalRow(1)))
    assert(DriverlessBroadcastBuildAdmission.supportsPlan(scan))
    val randomProject = ProjectExec(Seq(Alias(Rand(Literal(42L)), "value")()), scan)
    assert(!DriverlessBroadcastBuildAdmission.supportsPlan(randomProject))
    assert(DriverlessBroadcastBuildAdmission.rejectionReason(randomProject)
      .exists(_.contains("non-deterministic")))
    val randomFilter = FilterExec(LessThan(Rand(Literal(42L)), Literal(0.5d)), scan)
    val deterministicProject = ProjectExec(Seq(key), randomFilter)
    assert(!DriverlessBroadcastBuildAdmission.supportsPlan(deterministicProject))
  }

  test("direct build reuse looks for non-determinism below reused exchanges") {
    val key = AttributeReference("key", IntegerType)()
    val scan = DriverlessBroadcastTestShim.scan(Seq(key), Seq(InternalRow(1)))
    assert(DriverlessBroadcastStage.recomputesIdentically(ProjectExec(Seq(key), scan)))
    val randomProject = ProjectExec(Seq(Alias(Rand(Literal(42L)), "value")()), scan)
    assert(!DriverlessBroadcastStage.recomputesIdentically(randomProject))
    val hidden = ReusedExchangeExec(randomProject.output,
      ShuffleExchangeExec(SinglePartition, randomProject))
    // Build admission stops at the leaf, as it does at an AQE query stage.
    assert(DriverlessBroadcastBuildAdmission.rejectionReason(hidden).isEmpty)
    assert(!DriverlessBroadcastStage.recomputesIdentically(hidden))
  }

  test("flat scalar schemas are eligible without relying on declared nullability") {
    val schema = StructType(Seq(BooleanType, ByteType, ShortType, IntegerType, LongType,
      FloatType, DoubleType, DateType, TimestampType, TimestampNTZType, NullType,
      DecimalType(38, 5), StringType, YearMonthIntervalType(), DayTimeIntervalType())
      .zipWithIndex.map { case (dataType, index) => StructField(s"c$index", dataType) })
    assert(DriverlessBroadcastBuildAdmission.supportsSchema(schema))
  }

  test("executor admission counts replicas independently of host placement") {
    val colocated = Seq(BlockManagerId("driver", "same-host", 1000),
      BlockManagerId("executor-1", "same-host", 1001),
      BlockManagerId("executor-2", "same-host", 1002))
    val ids = DriverlessBroadcastPolicy.executorIds(colocated.iterator)
    assert(ids == Set("executor-1", "executor-2"))
    assert(DriverlessBroadcastPolicy.executorRejection(ids, 1).isDefined)
    val executors = (1 to 32).map(i => s"executor-$i").toSet
    assert(DriverlessBroadcastPolicy.executorRejection(executors, 32).isEmpty)
    assert(DriverlessBroadcastPolicy.executorRejection(executors + "executor-33", 32).isDefined)
    assert(DriverlessBroadcastPolicy.executorRejection(executors + "executor-1", 32).isEmpty)
    val conf = new RapidsConf(Map.empty[String, String])
    assert(conf.driverlessBroadcastMaxExecutors == 32)
    intercept[IllegalArgumentException] {
      new RapidsConf(Map("spark.rapids.sql.driverlessBroadcast.maxExecutors" -> "0"))
        .driverlessBroadcastMaxExecutors
    }
  }

}
