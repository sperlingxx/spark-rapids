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

import com.nvidia.spark.rapids.RapidsConf
import org.scalatest.funsuite.AnyFunSuite

class DriverlessBuildReuseGateSuite extends AnyFunSuite {
  import DriverlessBuildReuseGate.Shape

  private val defaults = new RapidsConf(Map.empty[String, String])
  private val maxBlocks = defaults.driverlessBroadcastDirectReuseMaxBlocks
  private val minAverage = defaults.driverlessBroadcastDirectReuseMinAvgBlockBytes
  private val mib = 1024L * 1024

  private def reuses(shape: Shape): Boolean = {
    DriverlessBuildReuseGate.decide(shape, maxBlocks, minAverage).isRight
  }

  test("defaults are enabled with 1024 blocks or 1 MiB average blocks") {
    assert(defaults.isDriverlessBroadcastDirectReuseEnabled)
    assert(maxBlocks == 1024L)
    assert(minAverage == mib)
  }

  test("defaults reuse only where the 2026-11-30 fixed-size runs showed no regression") {
    // 1 GiB build from 32 mappers with every partition non-empty. Direct reuse measured
    // -12% at P=32, +19% at P=128 (within noise), +22% at P=512 and +78% at P=2048.
    val decisions = Seq(32, 128, 512, 2048).map { partitions =>
      partitions -> reuses(Shape(32, partitions, 1024L * mib))
    }
    assert(decisions == Seq(32 -> true, 128 -> false, 512 -> false, 2048 -> false))
  }

  test("the block limit and the average-size limit are inclusive alternatives") {
    assert(reuses(Shape(32, 32, 1L)))
    assert(!reuses(Shape(1025, 1, 1025L * mib - 1)))
    assert(reuses(Shape(1025, 1, 1025L * mib)))
    assert(!reuses(Shape(4096, 2, 8L * mib)))
    val rejection = DriverlessBuildReuseGate.decide(Shape(4096, 2, 8L * mib), maxBlocks,
      minAverage)
    assert(rejection.swap.exists(_.contains("estimatedBlocks=8192")))
  }

  test("only non-empty partitions count toward the block estimate") {
    val shape = Shape.fromPartitionBytes(64, Seq(0L, 5L, 0L, 7L))
    assert(shape == Shape(64, 2, 12L))
    assert(shape.estimatedBlocks == 128L)
    assert(shape.averageBlockBytes == 0L)
    assert(reuses(shape))
    val empty = Shape.fromPartitionBytes(512, Seq.fill(2048)(0L))
    assert(empty.estimatedBlocks == 0L)
    assert(reuses(empty))
  }

  test("block estimates saturate instead of overflowing") {
    val huge = Shape(Long.MaxValue / 2, 3, Long.MaxValue)
    assert(huge.estimatedBlocks == Long.MaxValue)
    assert(huge.averageBlockBytes == 1L)
    assert(!reuses(huge))
    intercept[IllegalArgumentException] {
      Shape(-1, 1, 1)
    }
  }
}
