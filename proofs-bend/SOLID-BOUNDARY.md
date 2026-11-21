# Hole-free boundary-family experiment

The active goal remains an all-order closed safe family with actual new-game
membership or guaranteed entry. This experiment tests a more structured target
than a height bound: at an exhausted bag, each column is a contiguous prefix of
occupied cells from the floor, and the board height is at most H. This property
is called hole-free here. It is not yet a new formal `ReturnTarget`, nor is the
family certified safe under another bag.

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

Useful next work is to make the stronger target explicit in the typed checker,
prove its column interpretation, and refine/search its continuation obligations
using exact profiles and shared graphs. The existing evidence does not justify
assuming this whole family, or the 1,416 observed endpoints, is closed.

The fork typecheck/build, independent replay/audits and ordinary compiled Bend
height check passed. No tracked runtime or proof source changed in this
experiment; the ordinary/native suites passed at `231c07d2` and were not rerun
for this documentation/evidence increment. Optional kernel, external skill,
remote/GPU/native-exhaustive and unrelated root merge/performance gates remain
unrun. No new public law, imported solid witness or infinite-play result is
claimed.
