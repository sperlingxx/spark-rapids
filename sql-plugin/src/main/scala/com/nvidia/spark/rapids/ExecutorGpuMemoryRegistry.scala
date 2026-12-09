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
package com.nvidia.spark.rapids

import scala.collection.mutable

import org.apache.spark.scheduler.{SparkListener, SparkListenerExecutorRemoved}

/** Driver-side startup capacity estimates, scoped to the plugin's SparkContext lifecycle. */
object ExecutorGpuMemoryRegistry extends SparkListener {
  private val pools = mutable.HashMap.empty[String, Long]

  def register(message: RapidsExecutorGpuMemoryMsg): Unit = synchronized {
    if (message.rmmPoolBytes > 0) pools(message.executorId) = message.rmmPoolBytes
  }

  def minimumPoolBytes: Option[Long] = synchronized {
    if (pools.isEmpty) None else Some(pools.values.min)
  }

  override def onExecutorRemoved(event: SparkListenerExecutorRemoved): Unit = synchronized {
    pools.remove(event.executorId)
  }

  def clear(): Unit = synchronized {
    pools.clear()
  }
}
