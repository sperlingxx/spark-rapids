# AQE Driverless build-first PoC

This PoC implements the default E6 route from [nvspark epic 36](https://gitlab-master.nvidia.com/groups/nvspark/-/epics/36) /
[private issue 4](https://gitlab-master.nvidia.com/alfxu/cudf-spark-private/-/issues/4),
with stacked pre-partition build staging enabled whenever probe deferral is active, and
the agreed first-version restriction: **admitted builds must stay Driverless**.
There is no standard-broadcast allowance, including for small admitted builds.
If GPU preparation rejects a proposed admission (including CPU-only joins, probe
subqueries, or incompatible shared consumers), Spark rejects the AQE proposal and
continues its existing shuffled plan. If eligibility is lost after a proposal has
already been adopted, execution still fails before driver collection.
Existing broadcasts outside this new admission route retain their existing behavior.

Base: NVIDIA/cudf-spark `main` at `c6b90cba01c5bcb5d3b73c5d669dc0bcea715a4a`.
The prerequisite Phase 0 direct-reuse changes are ported from commits
`7ee47a10ff`, `f96c714814`, and `55b31e06dd`.

## Development sequence and acceptance criteria

1. Fix the in-flight spill guard and port direct all-partition build-shuffle reuse.
   Verify busy spill handles and direct/repack eligibility.
2. Add runtime admission before Spark join selection. Enforce the exclusive platform
   broadcast byte cap, cuDF row cap, adaptive threshold, and Driverless eligibility.
   The optional per-query budget deduplicates direct reuse by actual shuffle ID and
   charges independent repacks separately. Reservations live only for one optimizer
   pass, so rejected replans cannot leak reservations.
3. Stage eligible builds in Wave 1 via a 1-partition `SinglePartition` staging exchange
   (`BuildStaging.wrap`) underneath the unmaterialized build hash exchange, and insert
   `DeferExec(probe, buildGate)` below the probe exchange before GPU preparation:
   - When the build is admitted for Driverless broadcast, `DriverlessBroadcastStage`
     reuses the 1-partition staging stage directly without hash partitioning or repacking.
     If an extreme mapper count triggers the reuse gate, `repackStagingStage` reads the
     staging stage in parallel via `CoalescedMapperPartitionSpec` instead of collapsing to
     a single reducer task.
   - When the build falls back to a shuffled join (oversized, budget-denied, or rejected
     replan), `BuildStaging.expandBuildStagingReads` in `GpuOverrides.updateForAdaptivePlan`
     rewrites the Wave-2 hash exchange over the materialized staging stage to read mappers
     in parallel via `PartialMapperPartitionSpec` / `CoalescedMapperPartitionSpec` (capped
     by `maxFallbackReadTasks`), and Wave-2 build/probe hash shuffles execute in parallel
     without re-deferring.
   - Naturally-gated builds (whose probe already waits on unmaterialized upstream exchanges
     or query stages, such as TPC-H Q2's outer join) are staged without inserting `DeferExec`
     when `stageNaturallyGatedBuilds` is `true` (default).
   - Builds exceeding the hybrid staging ceiling (`maxBuildBytes` or `maxThresholdMultiple`)
     or sharing the same canonical `HashExchange` with a non-staged consumer fall back
     cleanly to Hash-First deferral (`DeferExec` directly referencing the build
     `HashExchange`).
   - Direct reference preserves the exchange's tags and existing child stages without
     copying, and AQE exchange reuse deduplicates canonicalized exchanges into one
     underlying stage. An in-flight staging or hash build stage remains the gate across
     sibling replans; a materialized gate releases the original plan even if AQE rejects
     a broadcast replan.
   - `SparkPlanMeta.convertIfNeeded` (upstream #16738) automatically propagates
     `BuildStaging.stagingTag` and `AqeBroadcastAdmissionRule.required` through CPU-to-GPU
     conversion while `GpuShuffleExchangeExec` retains `cpuOutputPartitioning = SinglePartition`.
4. Clear dynamic join demotion (`NO_BROADCAST_HASH` / `SHUFFLE_HASH`) only on the owned
   deferred or staged join occurrence with an unfinished probe; preserve explicit user
   strategies. Carry the Driverless requirement through CPU/GPU exchange conversion and
   reject late standard collection.
5. Verify CPU scheduling and GPU result parity, plan structure, direct reuse, and zero
   driver collection. Check source selection across supported shims and compile the
   Spark 3.3 floor, 3.5, and 4.0 representatives.

Optional mid-stage early release, AQE-off adaptation, cross-query executor memory
reservation, partition-count tuning, and scale performance qualification are outside
this PoC. No Spark core changes are required.

## Enabling the PoC

Use Spark 3.3.2 or later, AQE, exchange reuse, the RAPIDS shuffle manager in UCX mode,
and the existing Driverless platform requirements. Canonical configuration keys use the
`spark.cudf.*` namespace (legacy `spark.rapids.*` aliases remain supported automatically
via `CudfConfKeys`). The three feature flags are off by default:

```properties
spark.cudf.sql.driverlessBroadcast.enabled=true
spark.cudf.sql.driverlessBroadcast.admission.enabled=true
spark.cudf.sql.aqe.probeDeferral.enabled=true
```

Pre-partition build staging is always active whenever `probeDeferral.enabled=true`, with
automatic Hash-First fallback above the staging ceiling or when a non-staged consumer
shares the same build `HashExchange`.

Probe deferral defaults:
- `spark.cudf.sql.aqe.probeDeferral.minProbeToBuildRatio` (default `10.0`)
- `spark.cudf.sql.aqe.probeDeferral.minProbeBytes` (default `1g`)
- `spark.cudf.sql.aqe.probeDeferral.maxBuildBytes` (default `500g`)
- `spark.cudf.sql.aqe.probeDeferral.maxBuildThresholdMultiple` (default `32.0`; waived for
  `LIKE`/`RLIKE`/UDF filters up to `maxBuildBytes`)

Pre-partition build staging guardrails and tuning:
- `spark.cudf.sql.aqe.probeDeferral.prePartitionStaging.stageNaturallyGatedBuilds`
  (default `true`): stage builds whose probe is already blocked by unmaterialized upstream
  exchanges/stages without inserting `DeferExec`.
- `spark.cudf.sql.aqe.probeDeferral.prePartitionStaging.maxBuildBytes` (default `32g`):
  static build ceiling for pre-partition staging; larger eligible builds use Hash-First
  deferral to bound Wave-2 fallback memory.
- `spark.cudf.sql.aqe.probeDeferral.prePartitionStaging.maxThresholdMultiple` (default `8.0`):
  static build ceiling relative to the broadcast limit for estimable filters; waived for
  unestimable filters up to `prePartitionStaging.maxBuildBytes`.
- `spark.cudf.sql.aqe.probeDeferral.prePartitionStaging.maxFallbackReadTasks` (default `512`):
  maximum parallel reader tasks when hash-partitioning a materialized staging stage on
  shuffle fallback or extreme-mapper repack.

Deferral inspects the logical build (including logical links retained on in-flight GPU
query stages), bypasses plans with unresolved build shuffle/subquery dependencies or
exchange reuse disabled, and never inserts `DeferExec` on probes with an upstream exchange
or query stage (preventing Spark's coalescing rule from grouping an upstream probe stage
with the scheduling gate). Completed gates are removed through CPU/GPU shuffle readers and
batch coalescers. The Spark 3.3.0/3.3.1 shim does not install these rules.

The optional budget is planning admission, **not an executor memory reservation**:

```properties
spark.cudf.sql.driverlessBroadcast.memoryBudget.enabled=true
spark.cudf.sql.driverlessBroadcast.maxTotalBytes=4g
```

Without an explicit total, use 25% of the smallest reported executor RMM pool
(`spark.cudf.sql.driverlessBroadcast.maxMemoryFraction`), or a 4 GiB fallback
(`spark.cudf.sql.driverlessBroadcast.fallbackMaxTotalBytes`) before telemetry is
available. Enable the budget at application startup to collect executor capacity messages.
Per-query enabling without startup telemetry uses the fallback. Task-time RMM
initialization also skips the startup capacity message and uses that fallback. Completed
replicas still visible in the current AQE plan count against the budget. Pending standard
broadcasts are not charged. Pending required Driverless builds reserve the smaller of the
adaptive threshold and platform build cap; explicitly hinted Driverless builds retain the
platform-cap reservation, since hints can exceed the adaptive threshold. Other queries and
old replicas outside that plan are not tracked.

## Validation

Squashed rebase and unified-staging validation on 2026-12-09 (on `origin/main` `c6b90cba01`):

- Spark 3.5.6 / Scala 2.12 (`-pl tests,dist -am -Dbuildver=356`): all 69 focused Scala
  tests pass (`BuildStagingSuite` 14, `AqeDriverlessSchedulingSuite` 21,
  `BroadcastOrShufflePolicySuite` 7, `DriverlessBroadcastCancellationSuite` 21,
  `DriverlessBuildReuseGateSuite` 5, `SpillPlanBusyHandleSuite` 1), along with `dist`
  packaging, scalastyle, and the `forbid-legacy-rapids-conf-keys` guard.
- Spark 4.0.2 / Scala 2.13 (`-f scala2.13/pom.xml -pl tests -am -Dbuildver=402`): all 47
  focused Scala tests pass (`BuildStagingSuite` 14, `AqeDriverlessSchedulingSuite` 21,
  `BroadcastOrShufflePolicySuite` 7, `DriverlessBuildReuseGateSuite` 5).
- Spark 3.3.0 floor (`-pl sql-plugin -am -Dbuildver=330 -DskipTests`): production
  compilation succeeds with the unsupported-version no-op shim.
- Python syntax (`py_compile` on `integration_tests/src/main/python/shuffle_broadcast_test.py`)
  and `git diff --check` pass.

Reproduce the focused Scala run from the repository root:

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export MAVEN_OPTS='-XX:ReservedCodeCacheSize=1g -Xmx8g'
mvn -B -ntp package -pl tests,dist -am -Dbuildver=356 \
  -Drapids.parallelUnitTests=false \
  -DwildcardSuites=org.apache.spark.sql.rapids.execution.BuildStagingSuite,org.apache.spark.sql.rapids.execution.AqeDriverlessSchedulingSuite,org.apache.spark.sql.rapids.execution.BroadcastOrShufflePolicySuite,org.apache.spark.sql.rapids.execution.DriverlessBroadcastCancellationSuite,org.apache.spark.sql.rapids.execution.DriverlessBuildReuseGateSuite,com.nvidia.spark.rapids.spill.SpillPlanBusyHandleSuite
```

For Spark 4, use `-f scala2.13/pom.xml -pl tests -am -Dbuildver=402` with
`BuildStagingSuite,AqeDriverlessSchedulingSuite,BroadcastOrShufflePolicySuite,DriverlessBuildReuseGateSuite`.
For the 3.3 floor, use `-Dbuildver=330 -pl sql-plugin -am -DskipTests`.

Reproduce the GPU integration cases after building `integration_tests` and installing its
Python requirements (set `SPARK_HOME` to Spark 3.5.6):

```bash
TEST=driverless_admission TEST_PARALLEL=1 \
PYSP_TEST_spark_master='local[4]' \
PYSP_TEST_spark_shuffle_manager=com.nvidia.spark.rapids.spark356.RapidsShuffleManager \
PYSP_TEST_spark_cudf_shuffle_mode=UCX \
PYSP_TEST_spark_cudf_sql_concurrentGpuTasks=1 \
PYSP_TEST_spark_cudf_sql_driverlessBroadcast_memoryBudget_enabled=true \
bash integration_tests/run_pyspark_from_build.sh
```

Remaining qualification: distributed multi-executor UCX transport and fan-out,
Databricks (Driverless remains unsupported), other Spark release runtimes, and large
TPC-H/TPC-DS memory/performance measurements. Planning budgets do not guarantee that
executor allocations succeed under concurrent queries.
