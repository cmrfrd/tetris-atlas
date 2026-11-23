# Kernel refinement: throughput and proof contracts

This records the experiment delivered at `167ef832` on `perf/bend-kernel`.
The later `feat/bend-rule-proofs` extension adds eleven laws (22 total) without
changing the candidate core or its SHA-256 below. No performance rerun or new
speed claim accompanies that proof-only extension; see `RULES.md` for current
proof coverage. References to eleven laws below describe the experiment's
original validation snapshot.

Both extensions are now integrated into `feat/tetris-proofs-bend` in
`tetris-proofs-bend`. Commit `0dd1be04` remains the comparison baseline. The
kernel experiment worktree and its original measurement artifacts are retained;
retiring the rule-proof worktree does not remove that evidence.

The `perf/bend-kernel` candidate uses one direct read of a four-column window,
places into those four values, and writes the window back with one dispatch.
Shape masks are pre-aligned in the high four bits; their bottom offsets occupy
two otherwise unused low bits. Seven geometry-named constants fold away in the
generated C. The drop no longer recomputes four trailing-zero counts or shifts
four masks into their spawn alignment.

`init`, `draw`, `play`, the ten-word board, bag semantics, physical column order,
clear-before-loss behavior and canonical orientation labels are unchanged. The
board is not packed into an opaque integer. This preserves direct geometric
reasoning and avoids decoding in the transition path.

## Result and scope

**Measured improvement in the short advancing-game protocol; sustained throughput
remains inconclusive under the observed timing variability.** Independent-successor throughput is
indistinguishable from the baseline in the interleaved probe. Keep this branch
isolated; the original `feat/tetris-proofs-bend` worktree/commit remains the
benchmark and rollback baseline. No general speedup or survival claim is made.

Baseline: `0dd1be044173d5d6c8756979080610944b214e0d`, core SHA-256
`a2e5fd72e613e65ed0b358b1cbc88a6a2faa34b31952a9417fea4aa57ca03397`.
Candidate core SHA-256:
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
Host: Apple M1 Pro, macOS 26.6.2, Apple clang 21.0.0, Bend 2.0.40 at the
`toolchain.env` revision, Bun 1.3.9, one CPU thread, GPU off.

The final interleaved probe randomized the order of baseline, an identical-binary
control, the low-nibble candidate, and the retained pre-aligned candidate within
each of 80 blocks per workload. Each process performed 1,000,000 attempts, after
a 1,000,000-attempt warmup for each executable. Timing includes process startup
and output, excludes compilation. All outputs matched their baseline. Ratios are
geometric means of paired baseline/candidate times; intervals resample whole
blocks 2,000 times (95% bootstrap intervals, not a universal guarantee).

| Workload | Retained candidate speed ratio | 95% interval | Identical-binary control |
|---|---:|---:|---:|
| Advancing games, fixed bag cycle, varied rotations/columns 0..6, reset on loss | 1.1665x | 1.0919–1.2555x | 1.0147x (0.9521–1.0867x) |
| Synthetic normalized boards, all piece/rotation families and legal columns | 0.9966x | 0.9570–1.0377x | 0.9873x (0.9509–1.0182x) |

The process-start boundary dilutes the kernel cost. Neither workload is a full
policy/search evaluation; synthetic boards are not asserted reachable. The
32-bit checksums detect regressions on these traces but are not an equivalence
proof. The JS cell oracle separately compares full returned boards and bag masks.

Longer runs were also retained: 50,000,000 attempts/process, three candidate ABBA
blocks per workload, bracketed by identical-baseline controls. The low-nibble
direct-window version measured 0.9883x on advancing games and 1.0314x on
successors, while its controls deviated by about 7–9%. Those runs cannot resolve
a sustained benefit. Earlier shorter screens showed gains up to about 20%, which
must not be substituted for a stable long-run conclusion.

## Size and folding

For the original advancing-game harness, generated native code has these sizes
on this compiler/host (the executable includes the runtime and IO harness):

| Measurement | Baseline | Retained candidate |
|---|---:|---:|
| Core source bytes | 8,798 | 10,471 |
| Core gzip bytes, deterministic `mtime=0` | 2,473 | 2,816 |
| Generated C bytes | 146,449 | 147,500 |
| Mach-O `__text` bytes | 25,476 | 25,368 |

Source text grew to name the geometry and expose the read/write contract.
Compressed text size is not stored-state size; no state compression improvement
is claimed. `Window4` is scalarized into four native values by this compiler.
The seven `col_…` helpers leave no calls/definitions in generated C. This is
evidence of their folding, not a claim that arbitrary programs fully specialize.
Allocation traffic and GPU performance were not measured.

## Proof structure and validation

All eleven laws pass the ordinary Bend checker. Six new laws establish shape
cell count, correct encoded offsets, exact occupied width, window read/write
round-trip for arbitrary boards/indices, equality of all O-rotation outcomes,
and rejection of every placement past the right wall. Proof-only predicates
live in `LAWS.bend`. There is one shape catalog; no separately optimized catalog
is trusted to agree with the proofs.

Five deliberately broken core copies are rejected by the relevant laws: changed
cells, wrong bottom offset, wrong width, a write to the wrong physical columns,
and a weakened bounds guard. The original false/open/unsafe controls also pass.
The unchanged JS oracle passes 896 bag choices, 32,599 placements and 10,000
trace steps. The successor generator visits all 240 legal piece/rotation/column
combinations in its first million attempts. Shell/Python syntax and Git whitespace
checks pass. Both Python benchmark drivers reject step counts outside the pinned
Bend Nat range, avoiding the native harness's invalid-input fallback.

These laws do not prove landing maximality, clear correctness, reachable-state
preservation, Rust correspondence or survival. The upstream BendTT kernel gate,
additional skill tools, GPU checks, remote CI and root Cargo gates remain unrun.
No Rust files changed and no merge is performed. See `OBLIGATIONS.md` for the
remaining mathematical work.

## Rejected experiments and retained evidence

| Candidate | Decision |
|---|---|
| One-word packed shape | Slower in warmed screening; unpacking did not pay for the smaller descriptor |
| Per-shape template dispatch | No gain; larger generated C |
| Whole-board rotation, then inverse rotation | Faster advancing-game screen, but the paired successor workload regressed; replaced by physical window reads/writes |
| Runtime encoding factory for the catalog | Did not outperform folded constants; introduced extra emitted helper paths |
| Precomputed offsets with the original ten separate merge operations | No reliable benefit in its screen |
| Four separate getters versus one direct window read | Retained the direct read: fewer repeated selections and a simple read/write proof contract |
| Fully staged scalar-column templates | No throughput gain; generated C grew to 279,109 bytes and the screen binary to 89,184 bytes, with a duplicate geometry dispatch requiring another proof bridge |

Source snapshots, binaries, raw screens and rejected variants are under
`artifacts/kernel-refinement/`. The final randomized probe is `interleaved.py`,
`interleaved.json` and `interleaved-manifest.json` there; the manifest records
binary/source hashes, exact outputs, toolchain, order seed and parameters.
The longer runs are under `artifacts/bend-compare/`, especially
`run-1795195645560528000/comparison.json`. They remain ignored runtime artifacts.

To reproduce a fresh archived long comparison with the pinned toolchain:

```sh
make test
python3 scripts/compare.py --steps 50000000 --blocks 3
```

For future work, prefer larger effects that hold on both workloads and exceed
the identical-binary variation. Do not pack the board or fuse away proof-facing
operations solely to reduce source length. Any such change needs correctness
evidence, useful geometric lemmas and an honest performance comparison.


## Proved solid-return pruning

The NativeDag search refinement following `28b3c9f9` is measured separately from
the unchanged game kernel. `POTENTIAL.md` records the exact proved cutoff, fixed
sixteen difficult starts, four workers, A-B-B-A repeats, depth seven, height six,
cache power sixteen and 32m-tick caps. The baseline exhausts all sixteen queries;
the candidate completes fourteen positives and two producer negatives in both
repeats. Summed process wall time falls from 124.52 to 25.43 seconds, with nearly
unchanged maximum producer RSS (10,256,384 / 10,272,768 bytes). The positive
programs pass actual replay and compiled pure Bend graph checking.

This compares capped finite search completion, not equal-work transitions/second
or universal kernel speed. Native work units now include a physical potential
check at positive-depth solid-target cache misses. Negative producer results
remain uncertified. Frozen sources/binaries, exact starts, all repeats, resource
logs and acceptance reports remain under `artifacts/potential-native/`. No game
operation, toolchain pin or Rust source changed; the existing game microbenchmark
and root Cargo merge gates were not rerun for this search-only refinement.

## Exact external-target membership

[PHASE-SIX.md](PHASE-SIX.md) measures a fixed 2 MiB negative prefilter before
the unchanged exact SQL membership lookup. Fresh sequential ABBA, with hints
disabled, performs the same 3,294,240 Game calls and reproduces the identical
previously accepted certificate in every run. Median full search time changes
from 21.053 to 2.795 seconds, a 7.53x improvement on that workload. Membership
SQL lookups fall from 1,999,106 to 9,140. Every possible filter hit still uses
SQL; all 986,580 stored members pass, finite guard/false-positive/corruption
controls pass, and an independent Python reconstruction matches all filter bits.

The game kernel and toolchain are unchanged. This is an equal-certificate
host-search comparison, not a universal Game/native/Rust throughput result.
The largest completed process in the subsequent phase-six experiments reports
228.73 MiB RSS; a 2 MiB filter does not bound the entire process or concurrent
pipeline. Frozen inputs, modules, all raw ABBA runs and proof receipts are under
`artifacts/external-phase-six/`. Prior unchanged kernel/ordinary/native evidence
applies without rerun; optional kernel and root Cargo merge gates remain unrun.


## Experimental native SQL DAG baseline

`SQLITE-DAG.md` introduces a separate exact-SQL native producer. The first empty-
board/full-bag pilot uses two million native machine-work units, cache power 13,
one runtime thread, GPU off and a forty-five-second cap against the unchanged
986,580-state family. It remains UNKNOWN after 595,960 actual Game calls,
1,079 candidate rows and 500 cache hits, in 12.268 observed seconds. The timed
command reports 55.36 MiB maximum RSS; aggregate/hard memory is unproved.

This exploratory timing overlaps native regression checks. Work units, heuristic
and memo policy differ from JS; it is not an equal-workload backend comparison
or a speed/memory improvement claim. Frequent SQL/IO is a profiling lead, not
an isolated attribution. Existing accepted search/verification sources remain
fixed. Next compare a conservative bitset against this frozen raw baseline,
requiring exact SQL on possible hits and identical-work/certificate evidence.


## Native fixed-bitset acceleration with preserved rows

`NATIVE-PREFILTER.md` uses the unchanged 2 MiB data with a pure native Bend hash,
fixed-size U32 array and 8 KiB chunk loader. Every possible hit still needs SQL.
All 986,580 stored members, 10,000 differential cases, 29 SQL-rejected false
positives, full-word guards and corruption/size controls pass. Game stays unchanged.

Sequential same-instrumented-binary ABBA at two million native work units emits
identical 1,079-row prefixes and makes 595,960 Game calls per run. Raw times are
9.882099 / 10.066872 seconds; filtered times 0.500801 / 0.480376. Median ratio
is 20.3317x on this workload. SQL calls fall 349,085 to 1,302. The previously
accepted 931-row subgame reconstructs identically; the full root stays UNKNOWN.
Raw command RSS is 60.08-60.63 MiB; filtered 63.19-63.25 MiB. This is not a
universal/native-versus-JS speedup or process/aggregate memory theorem.

A four-worker, one-root-per-phase batch uses fresh 64m native-work / fifty-wall
budgets and unchanged row/output/proof limits. It makes 67,976,057 Game calls
in 13.62 driver seconds and yields one subsequently fully checked root. These
are discovery parameters/results, not a worker-scaling comparison. The maximum
timed RSS in all retained stage commands is 594.59 MiB for a regression's native
compilation, separate from runtime search measurements. All evidence remains
under ignored `artifacts/native-prefilter/`.

## Whole-root negative reuse in bounded witness search

[NEGATIVE-REUSE.md](NEGATIVE-REUSE.md) records a fixed 63-query ABBA experiment.
The inner-loop negative lookup is rejected; offline planning avoids a prechecked
root's work with unchanged search workers. This is separate from Game transition
throughput above, and no runtime speedup or hard memory bound is promoted.
