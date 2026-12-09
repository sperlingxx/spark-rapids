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
package com.nvidia.spark.rapids.spill

import org.scalatest.funsuite.AnyFunSuite

class SpillPlanBusyHandleSuite extends AnyFunSuite {
  private class DeviceHandle extends DeviceSpillableHandle[AutoCloseable] {
    override val approxSizeInBytes: Long = 64L * 1024 * 1024
    private[spill] override var dev: Option[AutoCloseable] = Some(new AutoCloseable {
      override def close(): Unit = ()
    })
    var calls: Int = 0
    override def spill(): Long = {
      calls += 1
      if (spilling) 0L else approxSizeInBytes
    }
    override def doClose(): Unit = {
      dev = None
    }
  }

  test("a spill in progress must not hide the next available device buffer") {
    val busy = new DeviceHandle
    val ready = new DeviceHandle
    busy.taskPriority = 0
    ready.taskPriority = 1
    busy.spilling = true
    val store = new SpillableDeviceStore
    store.track(busy)
    store.track(ready)
    try {
      // Invoke only planning, so this regression needs no CUDA or spill IO.
      val makePlan = classOf[SpillableStore[_]].getDeclaredMethod(
        "makeSpillPlan", java.lang.Long.TYPE)
      makePlan.setAccessible(true)
      val plan = makePlan.invoke(store, Long.box(ready.approxSizeInBytes))
        .asInstanceOf[store.SpillPlan]
      assert(plan.trySpill() == ready.approxSizeInBytes)
      assert(busy.calls == 0)
      assert(ready.calls == 1)
    } finally {
      busy.spilling = false
      store.close()
    }
  }
}
