# macOS profiling

Read [measurement methods](measurement.md) first. Discover the host project's workload, benchmark
harness, constraints and artifact location before choosing a capture. Inspect installed help and
templates; these examples grant no tool-installation, signing/entitlement, host-setting, unrelated
process or upload permissions. Keep instrumented profiles separate from native A/B timing.

## Choose evidence for the mechanism

| Question | Start with | Interpretation |
|---|---|---|
| Which functions or inlined lines consume CPU? | Samply or Instruments CPU Profiler when supported; Time Profiler otherwise | Inspect self and total weight, callers and the relevant phase. Samples suggest a cause, not a wall-time gain. |
| Are threads blocked, oversubscribed or unbalanced? | Instruments System Trace and thread timeline | Separate useful work, waits and scheduling before changing synchronization. |
| Which allocations churn or remain live? | Instruments Allocations or an existing allocator probe | Check allocator/native-backend coverage; process footprint is not live requested heap. |
| What are wall time and process peak memory? | `/usr/bin/time -l` on a bounded built executable | Preserve tool units and distinguish process memory from allocator statistics. |
| Are pipeline, branch or memory-access costs implicated? | Supported Instruments CPU Counters and concrete disassembly | Normalize counters to completed work and test the proposed source-level cause independently. |

Apple's CPU Profiler uses cycle-based sampling when supported, which helps interpret asymmetric
Apple Silicon cores. Record instrument/version, native architecture versus translation, core mix,
power and thermal conditions. Compare the same operation phase; a wide parent may mostly represent
its callees, and a higher sample percentage can reflect changes elsewhere rather than more total
cost. Use self weight, caller context and time range to form a specific causal hypothesis.

Check `uptime`, `top`, `pmset -g batt`, and `pmset -g` for conditions. Avoid competing builds,
profilers, training and benchmark sessions; record interference you cannot remove. Allow cooling
after heavy builds and use consistent power settings. Do not change host settings automatically.

## Prepare a bounded capture

Use the project's build command and preserve the exact optimized executable and symbols. Set
`RUST_WORKLOAD_BIN` to that path, `RUST_WORKLOAD_ARGS` to a Bash/zsh array of reviewed bounded-run
arguments, and `RUST_RUN_DIR` to a fresh approved output directory. Build paths/hashes may change;
verify the binary is the intended baseline or candidate. Run captures in a dedicated Bash session.
Create a new directory once, then use distinct output names for each diagnostic; do not rerun a
capture over its previous output. Do not construct shell commands with `eval`.

```bash
set -e -o pipefail
: "${RUST_RUN_DIR:?Set a fresh approved run directory}"
: "${RUST_WORKLOAD_BIN:?Set the exact preserved executable}"
test -f "$RUST_WORKLOAD_BIN"
test -x "$RUST_WORKLOAD_BIN"
# Define RUST_WORKLOAD_ARGS as a reviewed array, even if intentionally empty.
declare -p RUST_WORKLOAD_ARGS >/dev/null
mkdir "$RUST_RUN_DIR"
samply record --save-only -o "$RUST_RUN_DIR/cpu.json.gz" -- \
  "$RUST_WORKLOAD_BIN" "${RUST_WORKLOAD_ARGS[@]}"
```

The workload arguments must terminate the run; do not wrap an unbounded service or loop without
an explicit capture/lifetime plan. Inspect stacks and operation intervals, then compare speed
without the profiler. If frames are missing, check symbols, binary identity and unwinding before
interpreting the remaining frames as the entire cost. For code-generation hypotheses, use the
cross-platform [generated-code workflow](optimization-methods.md#generated-code).

## Instruments and optional integrated profilers

Full Xcode is needed for `xcrun xctrace`. List available templates before selecting CPU Profiler,
Time Profiler, System Trace, Allocations, or supported counters:

```sh
xcrun xctrace list templates
```

Use the selected installed template, fresh trace path and bounded workload/duration. Choose waits
or allocation evidence when CPU samples do not explain the symptom. For supported counters,
record the event meanings and work denominator rather than translating a counter change directly
into a promised speedup.

For a confirmed Criterion harness, `--profile-time` runs each selected benchmark for a fixed
profiling interval without statistical analysis. It does not inherently mean pprof: inspect the
harness's configured profiler. With no conflicting in-process profiler, this mode can reduce
unrelated sampling/analysis work in an external Samply or Instruments capture. Put the reviewed
filter, required harness arguments and `--profile-time` in the preserved executable's argument
array; keep the selection narrow, since the duration applies per benchmark.

If the harness configures pprof, run that integration separately from external captures. Its
diagnostic command may use the actual package/target and listed benchmark filter:

```bash
: "${RUST_BENCH_PACKAGE:?Set the inspected package}"
: "${RUST_BENCH_TARGET:?Set the inspected benchmark target}"
: "${RUST_BENCH_FILTER:?Set a reviewed nonempty filter}"
cargo bench --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" -- \
  "$RUST_BENCH_FILTER" --profile-time 5
```

Do not infer a pprof report exists merely because the flag was accepted. Avoid conflicting double
instrumentation, and preserve generated output before another run. Profiling mode is diagnostic;
it does not produce Criterion speedup evidence. Permissions or unavailable counters limit those
diagnostics, not all native wall-time evidence. Keep traces local unless sharing is authorized;
inspect paths, command lines and sampled process data before any publication.

## Upstream references

- [Samply usage](https://github.com/mstange/samply) and [CLI options](https://github.com/mstange/samply/blob/main/samply/src/cli.rs).
- [Apple: CPU profiling and counters](https://developer.apple.com/videos/play/wwdc2025/308/).
- [Apple: call-tree interpretation](https://developer.apple.com/documentation/xcode/analyzing-cpu-profiles-with-call-tree-views).
- [pprof-rs integration](https://github.com/tikv/pprof-rs).
- [Criterion profiling mode](https://bheisler.github.io/criterion.rs/book/user_guide/command_line_options.html).
