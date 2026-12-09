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

/**
 * Decides whether every executor replica may read a hash-partitioned build shuffle directly,
 * or whether the build should first be repacked into one partition.
 *
 * A direct read saves the repack stage but makes each replica read up to one block per mapper
 * and non-empty partition. Per-block read and concatenation work then dominates once blocks
 * are numerous and small. The decision uses only finished map-output totals, so it does not
 * depend on how the caller learned them.
 */
private[rapids] object DriverlessBuildReuseGate {
  /** Blocks each replica would read and their average size, before the threshold test. */
  case class Shape(numMappers: Long, nonEmptyPartitions: Long, totalBytes: Long) {
    require(numMappers >= 0 && nonEmptyPartitions >= 0 && totalBytes >= 0,
      s"Invalid build shuffle shape $this")

    /** An upper bound: a mapper need not write every non-empty partition. */
    val estimatedBlocks: Long =
      if (numMappers == 0L || nonEmptyPartitions == 0L) {
        0L
      } else if (numMappers > Long.MaxValue / nonEmptyPartitions) {
        Long.MaxValue
      } else {
        numMappers * nonEmptyPartitions
      }

    /** A lower bound, because the block count is an upper bound. */
    val averageBlockBytes: Long =
      if (estimatedBlocks == 0L) totalBytes else totalBytes / estimatedBlocks
  }

  object Shape {
    def fromPartitionBytes(numMappers: Long, bytesByPartitionId: Seq[Long]): Shape =
      Shape(numMappers, bytesByPartitionId.count(_ > 0L), bytesByPartitionId.sum)
  }

  /** Returns the accepted reason, or the rejection reason. */
  def decide(shape: Shape, maxBlocks: Long, minAverageBlockBytes: Long): Either[String, String] = {
    val description = s"mappers=${shape.numMappers}, " +
      s"nonEmptyPartitions=${shape.nonEmptyPartitions}, bytes=${shape.totalBytes}, " +
      s"estimatedBlocks=${shape.estimatedBlocks}, averageBlockBytes=${shape.averageBlockBytes}"
    if (shape.estimatedBlocks <= maxBlocks) {
      Right(s"estimatedBlocks <= $maxBlocks ($description)")
    } else if (shape.averageBlockBytes >= minAverageBlockBytes) {
      Right(s"averageBlockBytes >= $minAverageBlockBytes ($description)")
    } else {
      Left(s"fragmented build shuffle: estimatedBlocks > $maxBlocks and " +
        s"averageBlockBytes < $minAverageBlockBytes ($description)")
    }
  }
}
