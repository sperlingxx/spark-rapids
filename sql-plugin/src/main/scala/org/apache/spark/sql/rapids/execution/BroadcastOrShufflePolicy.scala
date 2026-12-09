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

/** Pure admission policy. Runtime bytes are uncompressed columnar bytes, not map block lengths. */
private[execution] object BroadcastOrShufflePolicy {
  def rejection(
      bytes: BigInt,
      rows: Option[BigInt],
      threshold: Long,
      maxBroadcastBytes: Long,
      driverlessEligible: Boolean): Option[String] = {
    if (!driverlessEligible) Some("build is not eligible for Driverless broadcast")
    else if (bytes < 0 || rows.forall(_ < 0)) Some("runtime statistics are unavailable")
    else if (rows.exists(_ > Int.MaxValue)) Some("build exceeds the cuDF row limit")
    else if (bytes >= maxBroadcastBytes) Some("build reaches the broadcast byte limit")
    else if (threshold < 0 || bytes > threshold) Some("build exceeds the adaptive threshold")
    else None
  }
}

/** One optimizer pass owns this ledger. Discarding a candidate plan discards its reservations. */
private[execution] final class QueryBroadcastMemoryBudget(limit: BigInt) {
  private val charged = mutable.HashSet.empty[(String, Long)]
  private var used = BigInt(0)

  def committed(key: (String, Long), bytes: BigInt): Unit = {
    if (charged.add(key)) used += bytes.max(BigInt(0))
  }

  def admit(key: (String, Long), bytes: BigInt): Boolean = {
    if (charged.contains(key)) true
    else if (bytes >= 0 && (limit < 0 || used + bytes <= limit)) {
      committed(key, bytes)
      true
    } else false
  }

  private[execution] def reservedBytes: BigInt = used
}
