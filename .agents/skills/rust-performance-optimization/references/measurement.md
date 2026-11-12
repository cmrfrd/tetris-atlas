# Measurement methods

Use this reference for cross-platform experiment design. Obtain project-specific targets, fixtures,
constraints and artifact paths from the host project's `AGENTS.md`, manifests and source. Platform
commands are conditional references: [macOS](macos-profiling.md) or [Linux](linux-profiling.md).

## Contract and representative work

Choose a primary metric and completed-work denominator, then secondary resource/quality limits.
Record whether construction, allocation, reset and teardown are timed. A kernel may be measured per
item or byte; an algorithm comparison also needs total cost at a matched task size/horizon and the
same required result. Failed or prematurely terminated jobs do not count as completed work.
Internal operations can change legitimately: cost per internal step and end-to-end improvement
answer different questions.

Define a small matrix around expected use and affected boundaries: size, occupancy, hit/miss mix,
working-set class, concurrency and relevant configurations. Keep stable inputs for paired comparisons
and different fixed seeds/cases for confirmation after tuning. A proposed specialization must
actually run on the measured configuration. Inputs tied to an internal encoding are unsuitable
cross-version fixtures when that encoding can change.

Predeclare warm-up, run budget/order and rejection reasons, such as output failure or unrelated
host load. Keep rejected blocks with their reasons. Outliers may be true tail behavior; investigate
rather than deleting observations because they weaken the conclusion. Revising the protocol after
seeing results is a disclosed new experiment, not permission to search indefinitely for significance.

## Discover the Rust harness before choosing commands

Use Cargo metadata to find package and benchmark targets; inspect `[[bench]]`, harness configuration,
features and actual source. A target may use Criterion, the Rust harness, another framework or
custom argument parsing. Set `RUST_BENCH_PACKAGE` and `RUST_BENCH_TARGET` from those observations.
The `--locked` examples assume the host maintains a committed lockfile; otherwise follow its
lockfile policy. Run the following blocks in a dedicated Bash session; fail on missing variables
or failed commands rather than continuing into an unintended run. Build without timing compilation
as part of a runtime result:

```bash
set -euo pipefail
cargo metadata --locked --no-deps --format-version 1
: "${RUST_BENCH_PACKAGE:?Set the inspected package}"
: "${RUST_BENCH_TARGET:?Set the inspected benchmark target}"
cargo bench --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" --no-run
```

For a confirmed Criterion harness, list the real benchmark IDs before setting a filter:

```sh
cargo bench --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" -- --list
```

Confirm a nonempty match and the intended variant/throughput definition. Set a narrow filter from
the listed IDs; anchor the regular expression when selecting one exact benchmark. Inspect its
filtered listing before measurement. An empty filter can unintentionally run the entire suite.

## Criterion timing-loop recipes

Choose the measured operation before choosing a loop. Check the installed Criterion version's API
and timing model; setup excluded from reported time still consumes real time and affects cache state.

| Intended boundary | Loop | Important cost |
|---|---|---|
| Read-only kernel or reused storage | `iter` | Work inside the closure and destruction of its returned value are timed. Reset/copy inside the closure is also timed. |
| Fresh owned input, setup excluded | `iter_batched` | Setup and returned-output destruction are excluded; input destroyed inside the routine is still timed. Returning the owned input moves its destruction outside. |
| Fresh mutable input, setup and input destruction excluded | `iter_batched_ref` | Routine accepts a mutable reference; input and returned-output destruction occur outside the measured interval. |
| Complete allocating lifecycle | `iter` with explicit destruction | Construction, operation and destruction all belong inside the closure. Returning or dropping an output elsewhere changes that contract. |

These independent registrations can be added to an existing Criterion harness. The first measures
a read-only kernel; the second measures sorting fresh data without cloning or freeing the input;
the third measures the allocating lifecycle. Their numbers answer different questions.

```rust
use criterion::{BatchSize, Criterion};
use std::hint::black_box;

pub fn benchmark_examples(c: &mut Criterion) {
    let fixture: Vec<u64> = (0..256).map(|i| (i * 73 + 19) % 1021).collect();
    let checksum = |values: &[u64]| {
        values.iter().fold(0_u64, |sum, &value| sum.wrapping_add(value))
    };

    // Check behavior before entering the timed loops.
    assert_eq!(checksum(&fixture), fixture.iter().sum::<u64>());
    let mut expected = fixture.clone();
    expected.sort();
    let mut actual = fixture.clone();
    actual.sort_unstable();
    assert_eq!(actual, expected);

    c.bench_function("checksum/reused_input", |b| {
        b.iter(|| black_box(checksum(black_box(fixture.as_slice()))));
    });
    c.bench_function("sort/fresh_input_kernel", |b| {
        b.iter_batched_ref(
            || fixture.clone(),
            |data| {
                black_box(data).sort_unstable();
            },
            BatchSize::SmallInput,
        );
    });
    c.bench_function("sort/allocating_lifecycle", |b| {
        b.iter(|| {
            let mut data = black_box(fixture.as_slice()).to_vec();
            data.sort_unstable();
            drop(black_box(data));
        });
    });
}
```

Keep the correctness oracle meaningful for the real candidate, including error/boundary cases;
the small sorting check above is illustrative. `black_box` does not validate correctness or make
an unrealistic workload representative. For an output-buffer kernel, allocate the output once
only if production reuses it; overwrite all required contents each iteration. If input restoration
requires a copy, either time it as part of the operation or exclude it explicitly with a setup loop.

Choose `BatchSize` for the actual input/output footprint. `SmallInput` amortizes timer overhead
but retains more live inputs/outputs; consider `LargeInput`, bounded `NumIterations`, or
`PerIteration` for expensive/large resources, accepting their different overhead. Include batch
memory in the experiment budget. `iter_with_large_drop` defers output destruction but can retain
memory proportional to the iteration count; it is not a default fix for allocation benchmarks.
Warm-up must not turn later iterations into sorted, exhausted, terminal or empty no-ops unless
that is the intended case. A new timed boundary or reset policy needs a fresh baseline.

An external profiler observes setup, cloning, destruction and harness work even when a Criterion
timing loop excludes them from reported time. This remains true in `--profile-time` mode. Separate
those stacks/phases from the measured kernel before choosing a cause; if needed, profile a bounded
dedicated workload with a known work count. A hot setup clone does not establish that the measured
sorting kernel spends its time allocating.
When profiling the executable directly, inspect its mode-selection arguments: some Criterion
versions require `--bench` alongside the filter and `--profile-time` to enter profiling rather
than test mode. Verify the intended mode actually runs before interpreting a capture.

## Preserve baselines across worktrees and rebuilds

Keep three things distinct: build outputs, Criterion's comparison data, and an experiment archive.
Separate worktrees/target directories isolate builds; they do not automatically share Criterion
baselines. Before timing, establish the following layout in an approved artifact location:

- Separate build directories for baseline and candidate, with matching intended flags/toolchain.
- An archive with separate baseline/candidate executables, matching symbols and runtime dependencies
  where needed, commands, input identity and run logs. Copy artifacts before rebuilding; a saved
  path into `target/` is not an immutable executable. Record hashes and test the preserved workload.
- A known Criterion output root containing the named baseline. Inspect the harness configuration:
  an explicit `output_directory` can override defaults; some versions support `CRITERION_HOME`,
  while a different `CARGO_TARGET_DIR` also changes the default report location.

For a harness/version confirmed to honor `CRITERION_HOME`, set the same absolute output path in
both worktrees, run them sequentially, and retain separate snapshots of the reports. Do not share
the whole build directory merely to share measurements. Alternatively, copy the saved Criterion
directory into the candidate's actual output location, preserving benchmark ID paths and baseline
names. Check it is found before interpreting the comparison. Do not merge incompatible versions'
data blindly. Missing baseline data means repair the comparison, not substitute an unrelated run.

In the dedicated Bash session, initialize a new experiment directory once (its parent must exist):

```bash
: "${RUST_EXPERIMENT_DIR:?Set a new absolute approved experiment directory}"
case "$RUST_EXPERIMENT_DIR" in /*) ;; *) exit 1 ;; esac
mkdir "$RUST_EXPERIMENT_DIR"
mkdir "$RUST_EXPERIMENT_DIR/criterion"
export CRITERION_HOME="$RUST_EXPERIMENT_DIR/criterion"
```

The directory creation deliberately fails if it already exists. Resume a comparison only after
inspecting its contents and identities, rather than rerunning initialization or clearing evidence.
Once both worktrees are configured to use that confirmed output root, a comparison can use:

```bash
: "${RUST_BENCH_PACKAGE:?Set the inspected package}"
: "${RUST_BENCH_TARGET:?Set the inspected benchmark target}"
: "${RUST_BENCH_FILTER:?Set a reviewed nonempty benchmark filter}"
: "${RUST_BASELINE_NAME:?Set a new descriptive baseline name}"
: "${CRITERION_HOME:?Set the verified Criterion comparison directory}"
cargo bench --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" -- \
  "$RUST_BENCH_FILTER" --list
# In the baseline worktree, after verifying the match and unused baseline name:
cargo bench --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" -- \
  "$RUST_BENCH_FILTER" --save-baseline "$RUST_BASELINE_NAME"
```

Snapshot the baseline reports and executable. Then, in the candidate worktree, with the same
verified variables/output root, build conditions and fixture:

```bash
: "${RUST_BENCH_PACKAGE:?Set the inspected package}"
: "${RUST_BENCH_TARGET:?Set the inspected benchmark target}"
: "${RUST_BENCH_FILTER:?Set a reviewed nonempty benchmark filter}"
: "${RUST_BASELINE_NAME:?Set the existing baseline name}"
: "${CRITERION_HOME:?Set the verified Criterion comparison directory}"
cargo bench --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" -- \
  "$RUST_BENCH_FILTER" --baseline "$RUST_BASELINE_NAME"
```

Execute the baseline and candidate steps in their respective worktrees, not as an unattended block
in one checkout. Use the project's approved feature flags on both sides; these examples do not
select targets or enable all features automatically. `--save-baseline` overwrites an existing
baseline of that name; `--baseline` compares without replacing that named baseline, but other
current reports can change. Snapshot candidate reports too, and keep raw command output/failures.
Framework warm-up and adaptive iteration counts are part of the protocol, not completed-work counts
to guess from elapsed time. Historical comparisons still need current-host drift controls below.

## Native timing, drift and statistical controls

For runtime work use equivalent optimized configurations and exact executable identities. Keep
sampling, heap profiling, simulated instruction counts and native timing as separately labelled
runs. A diagnostic build with different allocator, flags or instrumentation is not the production
binary's performance result.

Alternate bounded A/B or ABBA blocks and compare run-level results. Samples within a run share
machine state; pooling them can hide between-run drift. Report absolute cost, relative difference,
run/sample counts and uncertainty alongside the practical benefit. Rerun a preserved old binary
under current conditions when historical measurements shift. An old/old or other identical-binary
control tests whether the method can resolve the intended effect. Improve controls or report
inconclusive evidence when it cannot. Small percentage-only CI gates require a suitably stable
runner; a fixed-work instruction-count diagnostic has different scope from native throughput.

For raw paired blocks, effect calculations, drift controls and both a timing-gate pass and an
inconclusive decision, read the [worked measurement example](paired-comparison.md). Its synthetic
data illustrate an analysis, not default thresholds or a required statistical model.

## Cache and working-set protocol

When locality or caching is the hypothesis, state the regime: warm reuse, first-use initialization,
or a larger streaming working set. Record input sizes, access order/reuse, warm-up and relevant
cache occupancy/hit evidence. Test realistic small and large cases; memoization or precomputation
can help repeated lookups while losing on low reuse, construction cost, or memory pressure.

Keep process-start, allocator, CPU-cache and OS page-cache effects distinct. A fresh process does
not guarantee cold filesystem caches. Do not clear host caches or change machine-wide policy to
manufacture a cold result. If a controlled cold-state method is unavailable, describe the actual
protocol and limit the claim. If cache priming/eviction is intentional, label its work and timed
boundary; avoid adding artificial work to only one variant.

## Parallel scaling and placement

For thread, lock, batching or shared-state changes, compare a sequential reference and a small
relevant thread-count sweep at matched completed work. Record speedup, CPU cost, throughput/tail
latency, memory and queue/working-set growth. Keep batching, initialization and pool lifetime
comparable. Diagnose scheduling, imbalance and waits as well as active CPU time before adding
workers; scaling can be limited by coordination, false sharing, bandwidth or oversubscription.

Record the actual pool configuration, effective allowed CPUs, core/topology class, VM/container
quotas and native architecture. A library's global pool setting may not control a caller's custom
pool. Include per-thread stacks and scratch in resource costs. Make affinity or NUMA placement a
separate relevant process-local experiment within authorization, use identical conditions for both
variants, and preserve an ordinary deployment comparison. Do not silently tune the host to improve
reported scaling.

## Allocation coverage, size and build cost

Measure live retained requested heap, temporary peak, cumulative allocation traffic/counts and
process RSS separately. Validate probe coverage: native allocators, mmap, GPU storage, stacks and
allocator metadata may be outside a Rust allocator wrapper. Changing allocators for measurement
creates an instrumented configuration. Confirm steady and peak phases and include retention or
export scratch; zero observed allocations means zero in the measured domain, not all storage.

For binary size, compare the same artifact sections and symbol/debug/strip policy. For compilation,
time a named Cargo operation with controlled dependency and target-cache state; distinguish fresh,
incremental, check and optimized builds. Prefer isolated target directories over deleting shared
caches. Capture build timings or monomorphization evidence before changing crate boundaries, LTO
or generic structure. A faster linker, PGO or target-CPU change is its own experimental variable.

End with tested and held-out regimes, unresolved limitations and whether the predeclared decision
rule was met. Keep the original raw blocks and rejected cases so another agent can audit the claim.

## Upstream references

- Criterion: [timing loops](https://bheisler.github.io/criterion.rs/book/user_guide/timing_loops.html), [Bencher timing models](https://docs.rs/criterion/latest/criterion/struct.Bencher.html), and [batch sizes](https://docs.rs/criterion/latest/criterion/enum.BatchSize.html).
- Criterion: [baseline and profiling options](https://bheisler.github.io/criterion.rs/book/user_guide/command_line_options.html) and [output-directory configuration](https://docs.rs/criterion/latest/criterion/struct.Criterion.html#method.output_directory). Inspect the version in the host lockfile for exact API/default behavior.
