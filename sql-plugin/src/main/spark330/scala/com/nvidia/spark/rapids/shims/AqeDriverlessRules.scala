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
/*** spark-rapids-shim-json-lines
{"spark":["330"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims

import org.apache.spark.internal.Logging
import org.apache.spark.sql.SparkSessionExtensions
import org.apache.spark.sql.execution.SparkPlan

/** Spark 3.3.0/3.3.1 have no runtime optimizer extension; do not install deferral alone. */
class AqeDriverlessRules extends Logging {
  def inject(extensions: SparkSessionExtensions): Unit = {
    logDebug("Driverless AQE admission and probe deferral require Spark 3.3.2 or later")
  }
}

object AqeDriverlessRules {
  def rejectPlan(plan: SparkPlan): Nothing = {
    // No admission rule is installed on these versions. Spark 3.3.0 also lacks the
    // InvalidAQEPlanException used to reject a proposal on supported versions.
    throw new IllegalStateException("Driverless AQE admission requires Spark 3.3.2 or later")
  }
}
