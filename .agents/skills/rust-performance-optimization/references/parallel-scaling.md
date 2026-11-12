# Parallel scaling, batching and placement

Use this recipe for a parallel implementation or configuration decision. Obtain the real workload,
worker/batch controls and resource limits from the host project. Use [bottleneck diagnosis](bottleneck-diagnosis.md)
when the cause is unclear and [measurement methods](measurement.md) for baselines and comparisons.
The NUMA branch applies only to a relevant host and working set; it is not a prerequisite elsewhere.

## 1. Fix the work, controls and decision

Choose the primary task metric and CPU, memory and latency limits before collecting data. For a
bounded job, keep total input and required output fixed while varying concurrency. Record completed
items and checked results, including failures, retries and internal work that can change. Increasing
input per worker measures a different scaling question; label it separately.

For a service-style throughput/latency test, also define offered load, arrival pattern, run duration,
queue limits and the latency boundary. Include queueing when it belongs to the user-visible task;
measure completed requests and backlog rather than counting accepted requests as completed work.
Use a bounded local replay within scope, not an unbounded or live load test by default.

Establish a sequential correctness reference where available and a one-worker parallel control.
The latter includes the parallel path's queue/dispatch behavior and need not equal the sequential
implementation's cost. Preserve ordering, ownership, termination and error semantics across worker
counts. If an algorithm intentionally changes work or quality, use that explicit acceptance contract.

Inspect actual pool configuration, nested pools/native-library threads, effective allowed CPUs,
quota/throttling, core classes/SMT and memory limits. Choose a small worker set fitting the host,
such as 1, 2, 4 and a relevant higher count; those values are examples, not universal defaults.
Record what cannot be inspected. Logical CPU count alone is not the usable capacity.

## 2. Execute a bounded matrix

Build and preserve artifacts before timing. Discover the actual command/configuration for each
cell from source and help; there is no universal CLI for worker count or batch size. Fix ordinary
deployment placement initially and choose a baseline batch size and queue capacity. Record whether
the queue limit counts records, batches or bytes; a fixed batch count does not fix queued bytes.

| Stage | Vary | Hold fixed | Purpose |
|---|---|---|---|
| Controls | Sequential path and one-worker parallel path | Work, timed boundary and build settings | Separate algorithm/reference cost from the parallel execution path. |
| Worker sweep | A small set of relevant worker counts | Batch size, queue limit, input and placement | Find useful concurrency and its CPU/memory tradeoffs. |
| Batch sweep | A small set around the incumbent batch size | A promising worker count, work and placement | Compare dispatch overhead, balance, queueing and scratch costs. |
| Interaction check | Neighboring worker/batch combinations | Same required work and ordinary placement | Check that tuning one parameter did not hide an interaction with the other. |
| Confirmation | Selected candidate versus incumbent | Declared protocol and matched tasks | Verify representative/held-out inputs and required resource/quality limits. |

For each cell, launch a fresh process when pool configuration is initialized once. Rayon's global
pool is one example; changing its environment after initialization does not reconfigure it. An
explicitly owned pool is another option when its lifetime matches the experiment. Verify the
active worker count. Keep pool creation, scratch initialization, warm-up and teardown boundaries
consistent, including their cost when production pays it. Account for all pools to avoid accidental
oversubscription. A worker-count label without a corresponding pool change is not a valid cell.

Use the same input reset and warm/cache protocol per cell. Repeat bounded native runs with balanced
or randomized configuration order to control drift; do not run competing cells or profilers at the
same time on the measurement host. Apply [paired comparisons](paired-comparison.md) when useful.
Estimate scratch, stack and queue requirements before launch; skip cells already known to violate
resource bounds. Stop unexpected overruns and retain the reason. Keep diagnostic timelines,
allocation probes and counters separate from native timing. Limit the exploratory matrix, then
confirm selected settings on fresh runs rather than adopting the best noisy cell.

## 3. Collect costs with explicit denominators

- **Task cost:** wall time and completed-work throughput. At fixed work, report speedup as
  `T_sequential / T_workers`; label `T_one_worker_parallel / T_workers` separately if also used.
  Record run count and dispersion/uncertainty. A flat curve alone does not identify the bottleneck.
- **CPU cost:** summed CPU time and CPU time per completed item, over the same interval. Additional
  scheduled CPU time can buy lower latency or just add overhead. Do not interpret CPU/wall ratios
  as useful-work efficiency, particularly across heterogeneous cores or differing quotas.
- **Work distribution:** per-worker phase/chunk durations and completed work where needed to test
  imbalance. Equal item counts can conceal unequal costs. Distinguish active processing, waits,
  spinning and the final-worker tail using available evidence.
- **Memory:** retained/peak scratch, queues and process residency, with coverage stated. Sum actual
  per-worker footprints at the tested batch size, plus shared storage and queued payloads; scratch
  need not scale linearly with batch size. Reserved stack address space differs from committed or
  resident memory; inspect rather than treating the configured stack size as measured RSS. Include
  queue growth or backlog.
- **Latency:** define whether samples are items, batches or whole jobs, and whether queue time is
  included. Use enough observations for the claimed tail; a few repeated job totals do not justify
  a per-request p95. Throughput gains can coexist with worse latency or memory consumption.

## 4. Test NUMA or affinity only when relevant

First inspect the workload's accessible CPU/memory topology. A multi-node physical machine can
still expose a restricted single-node container. On a single-node host, skip NUMA comparisons and
report their scope; core placement or bandwidth may still matter. Do not infer a NUMA cause from
a worker plateau or transfer a result between hosts as though their topology were identical.

For a relevant multi-node working set, keep the chosen worker/batch configuration and completed
work fixed. Preserve an ordinary deployment result, then test process-local changes within scope:

1. **CPU placement:** compare ordinary placement with a reviewed allowed CPU set, keeping the
   initialization and memory-policy procedure unchanged. Record actual page distribution where
   observable; moving execution can change allocation placement even without an explicit policy.
2. **Initialization ownership:** at the same CPU placement, compare the original initialization
   with partition-owner initialization for independently owned data. Preserve initialized values
   and include its construction cost where relevant. Allocation/reservation alone does not establish
   where backing pages live. Check placement evidence rather than assuming first touch guarantees it.
3. **Memory policy, if warranted:** compare a permitted process-local policy with the incumbent
   policy under the same CPU set and initialization procedure. State the allowed nodes and capacity.
   Verify actual placement when possible; a requested policy is not a measurement of locality.

Verify effective CPU affinity of the actual workers, not just the launcher/main thread. On Linux,
a task memory policy applies to the setting thread and subsequently created threads; existing
sibling workers retain their earlier task policies. Establish policy before relevant pool creation
and allocation, or deliberately apply and verify the appropriate per-thread/VMA scope.

Existing faulted-in pages need not move when a new allocation policy is installed. Use a suitable
fresh allocation/initialization protocol and establish page residency or disclose its uncertainty.
A fresh process alone does not reset shared backing or host policy; shared mappings and allocator
reuse require care. Record automatic placement/migration behavior where relevant. A
policy or initialization change may affect memory bandwidth, locality and setup cost together;
retain that scope instead of claiming an isolated remote-access effect without evidence.

Use installed facilities from the [Linux profiling guide](linux-profiling.md) or equivalent supported
host tools. Missing topology/counters restrict the locality claim. Do not change machine-wide
policy, security settings or container limits. Keep binding/allocation failures as failed cells;
do not silently fall back and label the result as bound. Node-local placement is a candidate, not
an automatic improvement: concentration can reduce available bandwidth or create capacity pressure.
Confirm a retained configuration under its intended deployment conditions and state any placement
dependency explicitly.

## 5. Worked configuration decision

These are **synthetic illustrative summaries**, not actual measurements. Suppose every cell
completes the same fixed replay, uses the same batch/queue settings and passes output checks.
The example limits retained worker scratch to **384 MiB**; this is not a total-process memory cap.

| Path | Workers | Wall ms | Aggregate CPU ms | Retained worker scratch MiB |
|---|---:|---:|---:|---:|
| Sequential reference | 1 | 150 | 145 | 0 |
| Parallel path | 1 | 160 | 154 | 64 |
| Parallel path | 2 | 95 | 180 | 128 |
| Parallel path | 4 | 70 | 250 | 256 |
| Parallel path | 8 | 72 | 500 | 512 |

The one-worker control exposes a cost difference between execution paths; it does not attribute
that difference entirely to pool startup. Four workers show `150 / 70 = 2.14` times the sequential
throughput at matched work, or `160 / 70 = 2.29` times the one-worker parallel throughput. More CPU
time and scratch are part of that tradeoff. Eight workers violate the example scratch limit, so
that cell is ineligible even before resolving the small wall-time difference. These summaries
contain no raw repeats or uncertainty and cannot establish a reliable ranking by themselves.

Next, investigate a bounded batch-size sweep at four workers, check neighboring two-worker cells
for interactions, and confirm selected settings against the incumbent with raw repeated runs and
held-out inputs. Keep two workers viable if the CPU budget or latency distribution favors them.
Reject a larger batch that wins throughput but breaches required latency/memory bounds. If native
results or worker evidence contradict the hypothesis, use the diagnosis guide instead of adding
workers indefinitely. No NUMA or bandwidth conclusion follows from this table.

## Upstream references

- [Rayon pool configuration and lifetime](https://docs.rs/rayon/latest/rayon/struct.ThreadPoolBuilder.html); inspect the host's actual runtime/version.
- Linux kernel: [CPU/cpuset limits](https://docs.kernel.org/admin-guide/cgroup-v2.html) and [NUMA memory-policy scopes and existing pages](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html).
- [numactl process-local CPU/memory policy documentation](https://github.com/numactl/numactl/blob/master/numactl.8). Check installed support and scope before any placement experiment.
