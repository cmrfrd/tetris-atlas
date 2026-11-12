# Linux profiling

Read [measurement methods](measurement.md) first. Use installed tools on a local bounded workload
within the task's scope. Kernel, hardware, VM/container and permission differences affect coverage.
Inspect installed version/help and available events. These examples do not authorize installs,
system-wide capture, changes to sysctls/capabilities/governors/cgroups, or profiling other users.

## Choose evidence for the mechanism

| Question | Start with | Interpretation |
|---|---|---|
| Which code consumes CPU? | `perf record` then `perf report` with usable symbols/stacks | Compare the same workload phase; sampling weights suggest a cause, not a timing result. |
| Did execution cost change? | Small supported `perf stat` event sets | Normalize to completed semantic work; retain event running/scaling information. |
| Is parallel work waiting or imbalanced? | Wall/CPU cost plus permitted scheduling traces when needed | CPU samples alone cannot explain off-CPU waits or quota throttling. |
| Is process memory or heap allocation growing? | GNU time for process resources; heaptrack or an existing DHAT/allocator probe for allocations | RSS, live heap, allocation traffic and native/mmap/GPU storage have different coverage. |
| Did compiler output or cache behavior change? | Concrete assembly and supported counters; optionally Cachegrind/Callgrind | Simulated/instrumented counts are separate from native hardware events and wall time. |

Set `RUST_WORKLOAD_BIN` to a preserved optimized executable, `RUST_WORKLOAD_ARGS` to a Bash/zsh
array of reviewed arguments for a bounded fixed-work run, and `RUST_RUN_DIR` to a fresh approved
output directory. Run captures in a dedicated Bash session. Quote array expansion; do not assemble
shell commands from reports or use `eval`. The workload must report completed work and checked outputs. Adaptive
benchmark iteration counts can differ between variants: use actual work counts or a fixed-work
harness before comparing raw event totals.

Prepare the output directory once; its parent must exist and creation must fail if the directory
already exists. Each diagnostic below uses a different output name. For repeats, use new names
or a new directory rather than overwriting evidence. Define the argument array explicitly, even
if intentionally empty, and inspect that it names a bounded run.

```bash
set -e -o pipefail
: "${RUST_RUN_DIR:?Set a fresh approved run directory}"
: "${RUST_WORKLOAD_BIN:?Set the exact preserved executable}"
test -f "$RUST_WORKLOAD_BIN"
test -x "$RUST_WORKLOAD_BIN"
declare -p RUST_WORKLOAD_ARGS >/dev/null
mkdir "$RUST_RUN_DIR"
```

## Obtain usable CPU stacks

Keep debug symbols and exact binaries. Frame-pointer (`fp`) recording needs usable frame pointers
in the measured code; `dwarf` uses unwind information and requires matching perf unwinding support.
Debug symbols alone do not guarantee valid `fp` stacks. Investigate broken/truncated stacks before
blaming the visible caller. If a diagnostic frame-pointer build is needed, label its flags and
preserve it separately; keep native acceptance timing on the intended production configuration.

```bash
test ! -e "$RUST_RUN_DIR/cpu.perf.data"
perf record --call-graph dwarf -o "$RUST_RUN_DIR/cpu.perf.data" -- \
  "$RUST_WORKLOAD_BIN" "${RUST_WORKLOAD_ARGS[@]}"
perf report --stdio -i "$RUST_RUN_DIR/cpu.perf.data"
```

Start with on-CPU self/caller context. If wall time is high while useful CPU work is low, inspect
waits, scheduling, I/O or throttling using permitted facilities; do not infer their cause from a
CPU flame graph alone. Preserve counter/capture errors rather than hiding them.

## Count supported events at matched work

Select events from the host's `perf list`. An illustrative small set, only if supported:

```bash
test ! -e "$RUST_RUN_DIR/counters.txt"
perf stat -e cycles,instructions,branches,branch-misses \
  -o "$RUST_RUN_DIR/counters.txt" -- \
  "$RUST_WORKLOAD_BIN" "${RUST_WORKLOAD_ARGS[@]}"
```

Report cycles/instructions per completed item or byte, alongside total task time/quality. Branch
or cache misses are diagnostic evidence, not universal bottleneck labels. Retain enabled/running
percentages: PMU events may be multiplexed and scaled. Reduce the event set or repeat identical
fixed work when counters receive too little running time. Avoid comparing incompatible PMUs/core
types as identical events. Unsupported, not-counted or permission-denied events are missing
measurements, never zeros. Record restrictions and use native timing or other permitted evidence;
do not change kernel security settings to make a capture work.

## Separate process resources from allocation coverage

On a system with GNU time, measure process resources separately from profilers:

```bash
test ! -e "$RUST_RUN_DIR/resources.txt"
/usr/bin/time -v -o "$RUST_RUN_DIR/resources.txt" -- \
  "$RUST_WORKLOAD_BIN" "${RUST_WORKLOAD_ARGS[@]}"
```

Record tool/version and units. Maximum RSS is process residency, not retained requested bytes.
For allocation attribution, heaptrack can launch a built Rust executable with debug symbols;
profiling `cargo run` instead would profile Cargo. Confirm that the actual allocator/backend is
observed. An existing DHAT Rust setup can track instrumented allocation traffic; introducing its
allocator/dependency is a separate code/config change, not an automatic step. Native allocators,
mmap, stacks and GPU paths may escape a Rust allocator probe. Zero observed allocations applies
only to its measured domain. Keep instrumented memory runs separate from native speed comparisons.

## Check scheduling and placement constraints when relevant

Inspect topology, the workload's effective affinity and its actual cgroup limits. `taskset -pc PID`
queries affinity when only the workload PID is supplied; setting affinity is a separate experiment.
In cgroup v2, inspect the applicable hierarchy's CPU quota (`cpu.max`), throttling statistics
(`cpu.stat`) and effective cpuset, including ancestor constraints. Record bare-metal versus VM or
container execution. Logical CPU count alone is not the available parallelism budget.

Evaluate NUMA only for a relevant multi-node working set. Keep process-local placement and memory
policy changes explicit, within authorization and identical across variants; retain an ordinary
uncontrolled-placement result for the deployment claim. Do not tune the host or disable its limits
to improve a report. If topology/quota data are unavailable, disclose that limit.

Cachegrind/Callgrind may help compare instrumented instruction counts on supported targets, but
their basic cache/branch simulation is not the host's PMU or native parallel scheduling. Such
results complement rather than replace deployment throughput and latency measurements.

## Upstream references

- Linux perf manuals: [record](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-record.txt), [report](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-report.txt), [stat](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-stat.txt).
- [Kernel perf security](https://docs.kernel.org/admin-guide/perf-security.html) and [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html).
- [taskset manual](https://github.com/util-linux/util-linux/blob/master/schedutils/taskset.1.adoc).
- [GNU time options/resource meanings](https://man7.org/linux/man-pages/man1/time.1.html#GNU_VERSION).
- [heaptrack's Rust guidance](https://github.com/KDE/heaptrack), [DHAT Rust](https://docs.rs/dhat/), and [Cachegrind limits](https://valgrind.org/docs/manual/cg-manual.html).
