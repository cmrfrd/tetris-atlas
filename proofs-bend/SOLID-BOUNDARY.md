# Hole-free boundary-family experiment

The active goal remains an all-order closed safe family with actual new-game
membership or guaranteed entry. This experiment tests a more structured target
than a height bound: at an exhausted bag, each column is a contiguous prefix of
occupied cells from the floor, and the board height is at most H. This property
is called hole-free here. It is now the typed `SolidBoundary` target, with a
proved column interpretation and tracked native search/replay support. The
family is not certified safe under another bag. The original isolated experiment
below predates that typed integration; the later integration is recorded below.

## Source and scope

The unchanged native DAG producer was copied into an ignored source snapshot at
`artifacts/solid-boundary-probe/project/`, based on `231c07d2`. Only its terminal
predicate was strengthened: `Return.boundary(H,state)` AND a ten-column test
`column & (column + 1) == 0`. The fixed-height query and exact state/depth cache
remain unchanged. Game.bend and tracked producers are untouched. The fork's own
driver records its actual transitive sources and binary; `sources.json`, the
full snapshot, build/typecheck logs and pinned toolchain identify the experiment.

The existing JSON/binary format still advertises the ordinary height target.
Therefore its WIN footer and ordinary replay do not establish the extra target.
A separate audit recomputes every reachable actual draw/play, follows exact
checked references, checks all terminal boards by both structural hole count
and contiguous-prefix equality, and exports exact reachable endpoints. It
counts logical paths through shared nodes, requiring all 5,040 next-bag orders.
The audit is host computation, not a new proof term or decoder theorem.

## Empty-board first bag

The earlier height-three first-bag policy had 1,638 endpoints: 762 have zero
holes, 538 have one, 236 have two, and 102 have three through seven. This suggested
trying a hole-free target rather than simply accepting every low endpoint.

All new root probes used cache power 16, one CPU thread per query / GPU off,
the actual empty/full-bag initial state and a seven-piece horizon:

| Hole-free endpoint height | Tick budget | Producer result | Work used | Evidence beyond solve-only |
|---:|---:|---|---:|---|
| 3 | 64m | UNKNOWN | 64m | None |
| 3 | 512m | UNKNOWN | 512m | None |
| 4 | 64m | WIN | 31,697,194 | Full streamed graph replay, independent solid-leaf audit, compiled Bend height-graph acceptance |
| 5 | 64m | WIN | 29,579,267 | Solve-only; emitted program not checked |
| 6 | 64m | WIN | 29,543,802 | Full streamed graph replay and independent solid-leaf audit |

The checked height-four graph has 5,542 stored rows, 5,474 reachable rows and
2,597 reachable terminal edges, with **1,416 distinct hole-free endpoints**.
Their heights are 1:11, 2:191, 3:569, 4:645. Cell counts are 8:280, 18:1,006,
28:130; all are eight modulo ten, as required after one bag. The 576,368-byte
binary table has SHA-256
`6af1a0bcf828a7e24d26cd714732a1ea75d5d11b11aa3ed94da1b1dca5677379`.
Its graph report, solid audit, exported `solid-starts.json` and compiled Bend
height acceptance are retained. The compiled Bend check asserts the existing
height target; the stronger hole-free conclusion comes from the separate audit.

The height-six program has 5,525 stored rows and 1,507 distinct solid endpoints,
with heights up to six and the same cell-count phase. The height-four solve
measured 4.29 seconds wall / 4.26 CPU and 10,158,080 bytes producer RSS. The 512m
height-three attempt measured 66.95 seconds wall / 66.54 CPU and 10,108,928 bytes
RSS. These are component observations, not a pipeline memory bound or controlled
paired speed comparison. UNKNOWN is not a proof of impossibility.

An initial audit incorrectly read a `holes` field that the existing metrics API
does not export. It rejected before writing acceptance. The corrected audit
computes hole count directly and separately checks prefix equality. The failed
source and corrected version are retained; no failed audit counted as accepted.

## Continuation screening

Four CPU workers tested sixteen deterministically selected height-four frontier
states, plus sixteen arbitrary even-cell normalized hole-free profiles of height
at most four. Those arbitrary profiles are not asserted reachable from init.
Explicit starts, deterministic generation, input hashes and all statuses are in
`continuation-samples.json`, `continuation-screen.json` and the retry report.

| Starts / target | Per-start budget | WIN | UNKNOWN |
|---|---:|---:|---:|
| 16 frontier / hole-free H=4 | 8m | 0 | 16 |
| 16 arbitrary profiles / hole-free H=4 | 8m | 0 | 16 |
| First two frontier / hole-free H=4 | 64m | 0 | 2 |
| First two arbitrary profiles / hole-free H=4 | 64m | 1 | 1 |
| All sixteen frontier / hole-free H=6 | 32m | 4 | 12 |

All five solve-only winners were then emitted into separate graphs and passed
independent replay and the stronger solid-leaf audit. They cover all 5,040 next-
bag orders from each recorded start. Four are actual first-bag endpoints; their
height-six successor counts are 497, 405, 639 and 506. The arbitrary profile's
height-four successor count is 259. `continuation-accepted.json` binds exact
starts to those reports. These are five accepted macrosteps, **not** all 1,416
continuations, a composed all-order two-bag solid-entry result, or closure.

## Remaining obligation

A normalized hole-free board has at least one empty column; a height-four board
is specified by ten heights in 0..4 with minimum zero. There are 8,717,049 such
profiles before parity/reachability restrictions, so a structured representation
does not by itself ensure a small certificate. Every relevant bag-boundary cell
phase must be retained. A successful target family must be closed under an
online response to every legal bag order, with safe intermediate play under the
actual 20-row engine. No boundary-height restriction is imposed mid-bag.

The typed target and column interpretation are now established. Next is to
refine/search its actual continuation and closure obligations using exact
profiles and shared graphs. The existing evidence does not justify
assuming this whole family, or the 1,416 observed endpoints, is closed.

For the original isolated experiment, the fork typecheck/build, independent
replay/audits and ordinary compiled Bend height check passed. No tracked runtime
or proof source changed at that checkpoint; the ordinary/native suites passed at `231c07d2` and were not rerun
for this documentation/evidence increment. Optional kernel, external skill,
remote/GPU/native-exhaustive and unrelated root merge/performance gates remain
unrun. No new public law, imported solid witness or infinite-play result is
claimed.


## Typed target and tracked native integration

`Rules/Solid.bend` implements the fast column test as
`column & inc(column) == 0`. `solid_column_exact` proves equality with an
independent structural specification: read constructor bits from row zero upward,
accept a run of ones and then only zeros. The proof handles every raw U32,
including zero and all 32 bits set with wrapping increment. `solid_boundary_exact`
lifts this to all ten raw columns plus exactly the existing exhausted-mask and
maximum-height predicate. Both laws pass the ordinary Bend checker. Their
separate blind review included the exact pinned Base definitions.

This is not a flat-surface condition; column heights may differ. The target
predicate itself does not require normalization or a live board: for example,
a full-row board qualifies at a sufficient height, and an overflowing all-one
column qualifies at height 32. Actual Return.check and the graph checker
separately require valid states and successful Played transitions. CLI heights
remain 0..20. No canonical Game.bend rule or representation changed.

The tracked native DAG producer now accepts the explicit target throughout a
fresh query; memo entries must not be reused after changing target kind/height.
Use `--target solid` with `dag-return.mjs`; the default remains `boundary`.
The direct native modes are `solve-solid`/`emit-solid`, alongside existing
`solve`/`emit`. Headers and reports bind the requested kind. The binary row
format is unchanged. Older reports without a target mean boundary; null/unknown
kinds are rejected. Reverification uses the recorded target, and parallel workers
check the same predicate. The host checks prefix equality against the numeric
height mask rather than repeating the Bend bitwise implementation.

From the worktree root, with a fresh output directory:

```sh
./proofs-bend/scripts/bend proofs-bend/research/NativeDagMain.bend \
  -o artifacts/dag-return/native-dag
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/dag-return.mjs --native artifacts/dag-return/native-dag \
  --engine artifacts/parallel-return/game.mjs --out artifacts/dag-return/my-solid \
  --target solid --depth 7 --height 4 --work 64000000 --cache 16
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/dag-return.mjs --engine artifacts/parallel-return/game.mjs \
  --verify artifacts/dag-return/my-solid/report.json --workers 4
```

The tracked source reproduces exactly the prototype height-four binary table
hash above, with 31,697,194 ticks, 8,806,240 placements and 5,542 rows. Source/
binary/report identities are retained in `artifacts/solid-proof/official-native-run.json`.
The two entry graphs and five sampled continuation graphs also pass compiled
pure Bend graph checking directly with `SolidBoundary`. Their stronger-target
manifests preserve the original report digest and leave the original reports
unchanged. Checker SHA-256 is
`a94f81c1a4bc8cd246ab4edbffdd66cd370696e879c5ca696ca011df607169ad`. These remain computational
large-instance checks, not imported literal proof terms or a proved file/backend
correspondence.

The ordinary suite now passes 86 public laws, nineteen examples, 34 core and
33 spec mutations, twelve negative controls and 66,112 raw-column tests. New
mutations break increment, omit column ten, omit solidity or omit the bag/height
boundary. Direct controls include every physical column, raw overflow/full-row
cases, S-only drops that cannot meet the one-piece solid goal, and invalid target
metadata. Native integration passes 25 small decisions, full-bag explicit-solid
production, serial/parallel/compiled-Bend replay and wrong-target-header rejection.
A parallel rejection test initially required identical serial/parallel diagnostic
order. It was fixed to accept only either relevant rejecting guard; actual
nonzero exit is required and timeouts never count. Failed and final logs remain
under `artifacts/solid-proof/`.

## Literature scope check

The primary [Gehnen–Venier 2024 paper](https://drops.dagstuhl.de/storage/00lipics/lipics-vol291-fun2024/LIPIcs.FUN.2024.16/LIPIcs.FUN.2024.16.pdf)
uses an adversary that can choose arbitrary piece sequences, despite its similar
hard-drop model. Its loss construction therefore does not settle this seven-bag
objective. The [dynamic-tilings repository](https://github.com/KJH-code/tetris-dynamic-tilings)
documents fixed-order seven-bag perfect-clear solvers with hold. Those results
are not imported as this project's no-hold, no-lookahead survival theorem. This
was a scope audit of leads, not a complete literature survey or an impossibility
proof for the present rules.


## Full frontier screen at 32m ticks

The source-bound four-worker screen has finished all 1,416 exact height-four
endpoints at a seven-piece, hole-free height-six target, cache power 16 and 32m
ticks per start. The untrusted producer reports **590 WIN and 826 UNKNOWN**, with
zero LOSE/error reports. Inputs are bound by the original starts-file digest;
`all-h4-endpoints-to-h6-32m/run.json`, every per-start log, `results.jsonl` and
`summary.json` are retained under `artifacts/solid-boundary-probe/`. Index/root
coverage was checked exactly before auditing the winning programs. A solve-only
WIN is not a checked certificate; the subsequent emission/replay results follow.
The 826 exhausted cases are unresolved, and no full continuation or safe-family closure follows from this screen.


## Accepted continuation corpus and exact sharing

At source `d4b587b5`, all 590 screened winners were independently emitted with
tracked `--target solid`, depth seven, height six, 32m ticks and cache power 16.
Four workers used a frozen source/binary snapshot. Every program passed actual
Game draw/play replay and the compiled pure Bend SolidBoundary graph check.
The corpus audit checks unique indices against exactly the screened WIN set,
exact complete starts, report/acceptance/table digests, target, rank and all
5,040 next-bag paths. There are **590 accepted roots and 826 UNKNOWN roots**;
no screen loss or error is promoted to a theorem. Evidence is retained in
`artifacts/solid-proof/accepted-590/`, `screen-coverage-audit.json` and
`corpus-audit.json`. The latter's SHA-256 is
`8b9e2edc540b8ae3cbdc747c14df0bdaf233ed63d1439ee7f8372859e033a2f7`.

The fixed first-bag entry policy reaches those 590 roots for **2,270 of 5,040**
first-bag orders. Following the corresponding checked continuation covers
11,440,800 ordered two-bag pairs. The other 2,770 first-bag orders reach the
826 unresolved roots. `entry-coverage.json` records exact incoming path weights
through shared nodes and verifies the original 1,416-state frontier. This is
conditional finite coverage under one online entry policy, not a composed
all-order solid two-bag result or safe-family closure. It does not replace the
separate all-order height-only two-bag result.

The 590 programs store 1,839,441 rows / 191,301,864 binary bytes and
141,433,618 JSON trace bytes. An on-disk exact key census finds 929,853 distinct
positive tasks, keyed by all eleven state words and remaining depth with the
same fixed target. Depth counts 1..7 are 344,080, 323,339, 174,538, 64,816,
18,490, 4,000 and 590. No approximate hashes or board-only equivalences are used.

A subsequent ignored prototype merges tasks, selects one existing response per
exact key, rewrites every child reference and binds all 590 requested roots in
one manifest. It produces **929,853 rows / 96,704,712 bytes**, a 49.45% reduction
in rows and binary size. Independent streamed host replay accepts every stored
actual transition, target leaf and exact root: 1,894,216 edges, including
344,080 terminal edges. The shared table SHA-256 is
`3f5609da1f323c9d4aed715192e4edaa6ad7c63f24373a406558e2e0b4654444`.
`shared-590/manifest.json` remains the untrusted producer declaration; separate
`acceptance.json` binds the successfully replayed bytes and host sources. Scripts,
source-corpus/report hashes, SQLite tables and resource logs are retained.

The census used an 8 MiB SQLite page cache / 4,096-record chunks and measured
12.77 seconds wall / 44,761,088 bytes process RSS. The merger measured
16.41 seconds / 128,188,416 bytes RSS; its disk index is 60,567,552 bytes.
Shared replay measured 3.84 seconds / 85,688,320 bytes RSS. These are individual
component observations, not hard process/pipeline memory caps or a controlled
speedup comparison. Exact graph sharing reduces certificate size here without
changing Game.bend. It does not yet reuse solved tasks inside native search.
The original 590 programs pass compiled Bend individually; the merged graph has
host acceptance only, not a compiled-Bend merged-instance check, imported literal
proof, merger theorem or decoder/backend correspondence theorem.

This increment changes documentation/evidence only. Ordinary and native gates
remain the passing `d4b587b5` source gates; no proof/runtime source changed and
those suites were not rerun. Artifact digests, exact root/path coverage and the
merged graph were checked as described above. Optional kernel/external/GPU/remote
and unrelated Cargo/performance merge gates remain unrun. README, RULES and agent
guides were reviewed; no setup, law coverage or workflow changed. Next is to
resolve the 826 missing continuations and close the resulting successor family
across all five bag-boundary cell phases, with actual new-game entry.
