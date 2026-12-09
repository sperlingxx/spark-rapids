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

import com.nvidia.spark.rapids.{ExecutorGpuMemoryRegistry, RapidsExecutorGpuMemoryMsg}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.scheduler.SparkListenerExecutorRemoved

class BroadcastOrShufflePolicySuite extends AnyFunSuite {
  private val cap = 8L * 1024 * 1024 * 1024

  test("Q8 rejects the exact hard cap even with a larger adaptive threshold") {
    assert(BroadcastOrShufflePolicy.rejection(cap - 1, Some(1), 10L << 30, cap, true).isEmpty)
    assert(BroadcastOrShufflePolicy.rejection(cap, Some(1), 10L << 30, cap, true).isDefined)
  }

  test("threshold equality is legal and disabled broadcast stays disabled") {
    assert(BroadcastOrShufflePolicy.rejection(1024, Some(1), 1024, cap, true).isEmpty)
    assert(BroadcastOrShufflePolicy.rejection(1025, Some(1), 1024, cap, true).isDefined)
    assert(BroadcastOrShufflePolicy.rejection(0, Some(0), -1, cap, true).isDefined)
  }

  test("no standard-broadcast allowance, including a tiny ineligible build") {
    assert(BroadcastOrShufflePolicy.rejection(1, Some(1), 1024, cap, false).isDefined)
  }

  test("unknown statistics and excess rows are not admitted") {
    assert(BroadcastOrShufflePolicy.rejection(1, None, 1024, cap, true).isDefined)
    assert(BroadcastOrShufflePolicy.rejection(1, Some(-1), 1024, cap, true).isDefined)
    assert(BroadcastOrShufflePolicy.rejection(-1, Some(1), 1024, cap, true).isDefined)
    assert(BroadcastOrShufflePolicy.rejection(1, Some(BigInt(Int.MaxValue)),
      1024, cap, true).isEmpty)
    assert(BroadcastOrShufflePolicy.rejection(1, Some(BigInt(Int.MaxValue) + 1),
      1024, cap, true).isDefined)
  }

  test("shared direct reuse costs zero marginal bytes, distinct repacks cost twice") {
    val direct = new QueryBroadcastMemoryBudget(100)
    assert(direct.admit(("shuffle", 1L), 60))
    assert(direct.admit(("shuffle", 1L), 60))
    assert(direct.reservedBytes == 60)
    val repack = new QueryBroadcastMemoryBudget(100)
    assert(repack.admit(("repack", 1L), 60))
    assert(!repack.admit(("repack", 2L), 60))
    assert(repack.reservedBytes == 60)
  }

  test("committed builds count once and a discarded pass cannot leak reservations") {
    Seq.fill(3)(new QueryBroadcastMemoryBudget(100)).foreach { pass =>
      pass.committed(("shuffle", 1L), 60)
      pass.committed(("shuffle", 1L), 60)
      assert(pass.admit(("repack", 2L), 40))
      assert(!pass.admit(("repack", 3L), 1))
      assert(pass.reservedBytes == 100)
    }
  }

  test("capacity telemetry uses the smallest positive pool and removes lost executors") {
    ExecutorGpuMemoryRegistry.clear()
    try {
      ExecutorGpuMemoryRegistry.register(RapidsExecutorGpuMemoryMsg("a", 100, 200))
      ExecutorGpuMemoryRegistry.register(RapidsExecutorGpuMemoryMsg("b", 80, 200))
      ExecutorGpuMemoryRegistry.register(RapidsExecutorGpuMemoryMsg("c", 0, 200))
      assert(ExecutorGpuMemoryRegistry.minimumPoolBytes.contains(80))
      ExecutorGpuMemoryRegistry.onExecutorRemoved(SparkListenerExecutorRemoved(0L, "b", "test"))
      assert(ExecutorGpuMemoryRegistry.minimumPoolBytes.contains(100))
    } finally {
      ExecutorGpuMemoryRegistry.clear()
    }
    assert(ExecutorGpuMemoryRegistry.minimumPoolBytes.isEmpty)
  }
}
