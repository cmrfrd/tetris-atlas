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


## Continuation refinement after the 590-root checkpoint

At `d8fe660f`, source-frozen experiments increased exact continuation coverage to
**607 of the 1,416 first-bag endpoints**, leaving **809 unresolved**. All seventeen
additional programs pass actual Game draw/play replay and the compiled pure Bend
SolidBoundary graph checker, each for all 5,040 next-bag orders. Game.bend and
all tracked proof/runtime sources are unchanged. This remains finite continuation
evidence, without whole-frontier coverage or safe-family closure.

### Placement ordering and bounded cache comparison

Sixteen original UNKNOWN states were selected by evenly spaced ranks in the
sorted 826-state list, including both ends. Six frozen producer variants changed
only candidate scoring weights `(sum, holes, roughness, maximum height)`, retaining
every actual move, exact keys, target and quantifier order. Four CPU workers ran
one-thread/GPU-off queries, each with depth seven, height six, 32m ticks and cache
power 16. The 96-query coverage and all per-query logs are retained under
`artifacts/solid-proof/heuristic-portfolio/`.

| Scoring weights | WIN / UNKNOWN out of 16 |
|---|---:|
| Baseline (10,120,3,7) | 0 / 16 |
| More holes penalty (10,1000,3,7) | 1 / 15 |
| More height penalty (10,120,3,80) | 1 / 15 |
| More roughness penalty (10,120,30,7) | 0 / 16 |
| Combined (10,1000,20,80) | 1 / 15 |
| Flat score (1,1000,0,0) | 0 / 16 |

The three winning queries represent two distinct roots, indices 102 and 1249.
One program per root was emitted and independently accepted. No global heuristic
change, dominance theorem or speedup is inferred from this small selected sample.
The portfolio run digest is
`c01694027b2b7e6848f30986ddf179e1c2c8e67a13fefdd76e926daea878b924`.

An isolated cache fork raised only its local CLI/controller maximum from 16 to
18; the tracked interface remains capped at 16. On the same sixteen starts with
baseline ordering, cache power 18 still yielded 0 WIN / 16 UNKNOWN at 32m ticks.
At 128m ticks, both powers 16 and 18 yielded the **same five WIN / eleven UNKNOWN
roots**. All 48 additional queries completed. This does not show an extra accepted
root from the larger cache on this sample, nor establish universal cache behavior.
Three roots (0, 198, 938) were new relative to the checked corpus and were emitted
with power 16, then accepted by actual replay and compiled Bend. Evidence, exact
source/binary identities and rejected/exhausted queries are in `cache-probe/`;
its run digest is
`55a1820279e2564418891378473b5ff28f5cc02c750b84ddddcafb9243333aa7`.
No controlled timing or process-memory comparison was performed for these probes.

### Reflection as an untrusted program transformation

Eleven unresolved first-frontier boards were exact horizontal reflections of
already accepted roots. Reflecting boards, swapping S/Z and L/J bag bits and
current-piece branches, and matching each reversed packed sprite against the
actual canonical catalog produced eleven new finite programs. Every transformed
row was independently replayed, including actual move columns, exact successors,
rank references and targets. All eleven also passed compiled Bend checking.
After adding the ordering/budget winners, the same procedure found one further
frontier root, index 1326, and its program passed both checks. Thus reflection
adds twelve roots in total, without assuming a general reflection theorem or
changing the canonical J rotation labels. The transformation uses no future draw.

`reflected-11/` and `reflected-extra-1/` retain source reports, catalog mappings,
transformed tables, checks and hashes. The final `corpus-v4.json` audits exactly
607 unique original-frontier indices and complete starts, rehashes every report,
table and Bend acceptance, and binds the same compiled checker identity. Its
SHA-256 is
`30fc3abd17055a4f96ee853723390831e14bcbcc66683809355397abf5bece89`.
Under the original fixed first-bag policy, these roots cover **2,344 of 5,040**
first-bag orders, or 11,813,760 ordered two-bag pairs after their checked
continuations. `entry-coverage-v4.json` recomputes exact incoming path weights.
The 2,696 other first-bag orders still lead to uncertified continuations.
Earlier sharing/size measurements concern the original 590-program corpus only.

### Restricted entry attempt and next search obligation

At the intermediate 603-root checkpoint, an isolated producer strengthened its
terminal predicate to exact raw-state membership in those checked roots as well
as the existing solid height-four condition. A generated literal match contains
all 603 eleven-word states. From actual init, depth seven and cache power 16,
64m ticks exhausted with **UNKNOWN**, 16,737,960 placements and 32 stored rows.
This is solve-only evidence; no accepted entry program or all-order composition
result follows. `restricted-entry-603/` retains the exact allowed-set digest,
frozen source/binary, command parameters and result. Its weaker solid header
would require a separate exact-membership check for any future positive result.

These results favor trying fair bounded exploration of alternative placements,
rather than assuming one long depth-first branch is necessary. Such a producer
must propagate local UNKNOWN separately from LOSE and never cache an interrupted
branch as a negative result. That change is not implemented here. The required
end state remains an all-order closed family with actual init membership/entry
across all five boundary cell phases; 607 finite continuations do not establish it.

This increment changes maintained documentation and ignored experiments only.
Artifact coverage/digests, actual transition replay and compiled Bend checks for
all seventeen new programs passed. The ordinary/native source suites remain the
passing `d4b587b5` gates and were not rerun because tracked sources did not change.
Optional kernel/external/GPU/remote and unrelated Cargo/performance merge gates
remain unrun. README, RULES and agent guides were reviewed; no setup, public law
coverage or workflow change is needed. Experimental source changes are confined
to ignored snapshots, and all failed/exhausted evidence is retained.


## Fair current-piece sharding follow-up

`FAIR-RETURN.md` records a source-frozen coordinator that tries alternative
placements under local budgets and reuses exact positive child tasks. All 61
new child programs and ten additional complete-root programs pass actual replay
and compiled Bend checking, including two reflected roots. Current checked
coverage is 617 / 1,416 endpoints, leaving 799 unresolved; under the original
entry policy this covers 2,376 first-bag orders and 11,975,040 two-bag order pairs.
The final exact rank-six bank has 4,183 tasks, but its remaining-root rescan settles
no further complete root. Five damaged composed-root controls are rejected by
both checkers. The note records parameters, corpus/index hashes, component
resources, failed/exhausted evidence and the open potential/pruning obligations.
Tracked runtime/proof sources and Game.bend are unchanged; no closed safe family
or infinite-play result follows. Earlier proposed fair exploration now exists
as an ignored experiment, not a change to the tracked native scheduler.


## Proved-cutoff follow-up

After `28b3c9f9`, the missing-cell placement/history bound is proved in ordinary
Bend and NativeDag applies its strict physical-count cutoff to solid targets.
The fixed 1,416-endpoint / depth-seven / H=6 / cache-power-16 / 32m-tick screen
now reports 1,344 WIN and 72 producer LOSE. All 727 new positive programs pass
actual-transition replay and compiled Bend graph checking. Corpus-v8 therefore
has **1,344 accepted / 72 unresolved** roots; its exact digest and full evidence
are in `POTENTIAL.md`. Uncertified producer negatives remain unresolved.

The unchanged original first-bag policy now has continuations for 4,738 of its
5,040 orders, or 23,879,520 conditional ordered two-bag pairs. The other 302 first-
bag orders still miss accepted continuations. These finite macrosteps do not
establish safe-family closure at subsequent cell-count phases or infinite play.
Earlier 590/617-root and storage figures remain historical checkpoints.


## Complete finite solid entry with a revised initial policy

The latest refinement in `SOLID-ENTRY.md` replaces the original initial policy
with one reaching exactly 1,133 checked continuation starts. Its 955 original
and 178 independently checked reflected next-bag programs cover every ordered
pair of bags from actual init: 25,401,600 pairs, ending exhausted, solid and height
at most six. Compiled Bend accepts the initial graph against exactly that Atlas
family. The old 1,416-endpoint/72-missing coverage remains historical; the new
policy does not require those missing continuations. Closure of the subsequent
height-six endpoint family, all five phases and infinite play remain open.
