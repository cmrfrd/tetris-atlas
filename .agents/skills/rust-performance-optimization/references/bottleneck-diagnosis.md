# Diagnose the next performance experiment

Use this reference when a workload is slow but the cause or next change is unclear. Start from
the host project's workload and correctness contract. Investigate the relevant branches below;
there is no requirement to collect every metric or run every profiler.

## Locate the cost and choose a distinguishing test

1. **Locate the expensive phase.** Use a bounded representative task and checked completed work.
   Separate startup, construction, steady processing and teardown where relevant. Identify whether
   the decision concerns total time, throughput or a latency tail; an average can hide a slow phase.
2. **Check scope and conditions.** Confirm executable/build identity, actual thread pools, effective
   CPU/quota limits and host load. Align phase timings, CPU activity and profiles to the same work
   interval. Summed process CPU time can exceed wall time across threads; high CPU activity can
   include spinning or memory stalls. Neither a utilization percentage nor a CPU/wall ratio alone
   identifies useful computation or the bottleneck.
3. **Keep competing explanations.** State a plausible cause and at least one relevant alternative.
   Name the observation expected if each were true, and what would weaken the leading explanation.
   Use the table below to choose the smallest useful diagnostic or controlled experiment.
4. **Test one distinction.** Keep semantic work and required outputs matched when comparing variants.
   A deliberate input-size, worker-count or layout sweep can probe a mechanism, but its changed
   configuration is part of the experiment. Record probe overhead; separate diagnostic builds and
   captures from native acceptance timing. Check full cost as well as cost per completed item.
5. **Update the hypothesis.** Record what the result supports and leaves unresolved. If it
   contradicts the prediction, revise the cause rather than continuing the same optimization.
   Once a source-level change has a testable mechanism, return to the skill's correctness and
   comparison loop. Stop at the agreed budget or report an unresolved diagnosis when evidence
   cannot distinguish the remaining causes.

## From observation to the next investigation

| Observation | Distinguishing investigation | Interpretation and remaining uncertainty |
|---|---|---|
| One function dominates CPU samples | Inspect self versus caller weight, call counts and executed inputs. Look for repeated work, copying or a costly concrete loop; inspect its optimized caller when needed. | High total weight may belong to callees. Distinguish high frequency from high cost per call before choosing a change. A sample share alone establishes neither elapsed cost nor an instruction-level cause. |
| Allocation or copying appears expensive | Attribute allocation traffic and copy volume to the relevant phase. Compare construction/first use with valid storage reuse; measure retained capacity and temporary peaks separately. | Reuse can test repeated construction cost, but also changes cache state and retention. External profiles may include setup excluded from the benchmark's timed kernel. Confirm full-operation cost before choosing an allocator or storage change. |
| Cost per item rises as data grows | Sweep controlled working-set sizes and access patterns; inspect record layout and available memory-access evidence. Account for algorithmic work, allocation and I/O changes across sizes. | A size cliff suggests an investigation, not proof of a cache or bandwidth limit. Locality, dependent loads and algorithmic growth can coexist; smaller records need a matched-work comparison. |
| More workers stop improving throughput | Check allowed CPUs/quotas, actual pool size, per-worker work/time distribution, waits and scheduling. Sweep relevant worker counts or batch sizes; examine bandwidth/placement evidence when available. | Distinguish imbalance, shared-state contention, scheduling overhead, serial phases and memory limits. Busy workers can spin; idle workers can lack tasks. A plateau alone does not establish bandwidth saturation. |
| Wall time is high while useful CPU activity is low | Inspect the relevant thread timeline, I/O and synchronization waits, queueing, throttling and errors/retries. Find the resource or producer preventing progress. | On-CPU samples omit blocked time. Long waits can reflect a slow producer, exhausted capacity or an external dependency; establish the dependency before changing the waiting function. |

Once evidence supports a mechanism, use [optimization methods](optimization-methods.md) to select
a candidate. For concrete capture commands, use the relevant [macOS](macos-profiling.md) or
[Linux](linux-profiling.md) reference. Missing counters remain unavailable evidence. Use permitted
phase timing, thread/work distribution and controlled sweeps to narrow the claim; do not label a
cache, NUMA or bandwidth cause confirmed without supporting evidence. When sources conflict, first
check interval, units, work counts, build identity, stack coverage and instrumentation effects.
Repair inconsistent measurements before combining them into an explanation.

## Worked investigation: throughput stops scaling

This hypothetical investigation illustrates the reasoning; it reports no actual measurements.

1. **Observe:** adding workers does not improve a bounded transform's throughput. Preserve the
   baseline, fixed record replay and checked outputs. Verify the pool really changes size, the
   deployment allows the requested workers, and setup is not dominating the measured phase.
2. **Separate explanations:** lock contention predicts workers waiting or spinning on shared state;
   imbalance predicts a long tail with some workers idle while another processes expensive chunks;
   bandwidth pressure calls for active-worker and supported traffic/locality evidence. Choose
   per-worker phase/work evidence and a thread timeline as the first distinction, then investigate
   memory limits if the worker behavior leaves that explanation plausible.
3. **Interpret a possible result:** suppose the timeline shows most workers finish early, while
   one continues in the transform on an unusually expensive chunk. Work counts plus chunk cost
   support an imbalance hypothesis; equal record counts alone would have missed unequal costs.
   This does not establish that queue contention or bandwidth costs are absent. If the evidence
   instead shows widespread waits or active spinning, follow those observations rather than
   forcing the imbalance explanation.
4. **Change one cause:** split oversized independent chunks or rebalance their assignment, keeping
   worker count and other implementation choices fixed. Preserve complete processing, output order
   where required, ownership and failure behavior. Predict a shorter final-worker tail, with a
   possible increase in task dispatch, coordination and scratch memory.
5. **Verify and compare:** check outputs against the reference on ordinary and skewed inputs.
   Use native matched-work comparisons, including dispatch/setup costs paid in production, then
   inspect the tail separately in a diagnostic run. Check relevant worker counts, held-out input
   mixes and memory costs. Apply [paired comparisons](paired-comparison.md) when drift or uncertain
   effects warrant them.
6. **Retain or revise:** keep the change only when the primary task metric and resource/semantic
   requirements pass. A shorter tail can still lose overall through excessive dispatch. If the
   predicted improvement is absent, preserve that evidence and revise the hypothesis. Reprofile
   a retained candidate before choosing the next cause; the limiting phase may have moved.

## Further reading

- [The Rust Performance Book: profiling](https://nnethercote.github.io/perf-book/profiling.html) for CPU/allocation profiling and usable symbols/stacks.
- [Brendan Gregg: the USE method](https://www.brendangregg.com/usemethod.html) for resource utilization, saturation, errors and limits of individual metrics. Apply relevant questions rather than treating this reference as a mandatory system-wide audit.
