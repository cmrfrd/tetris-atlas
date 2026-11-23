# Exact parent-board recovery

Four universal ordinary Bend laws connect row restoration and actual placement
removal. `Rules/ParentRestore.bend` contains two proof-facing operations:
`erase(merged,sprite)` removes the sprite's set bits in each of ten U32 columns;
`restore(child,removed,sprite)` inserts the retained full rows, then erases that
sprite. The Game runtime and its fixed-size representation remain unchanged.

| Law | Exact premise and guarantee |
|---|---|
| `erase_disjoint_overlay` | Corresponding columns of two arbitrary raw boards are disjoint. Erasing the sprite from their OR recovers the old board. |
| `erase_actual_merge` | Parent is live. Erasing the actual canonical landed sprite from `Game.merge` recovers that parent. |
| `restore_parent_after_clear` | Parent is live and has no full row. The correctly initialized actual four-fuel clear board recovers using the original merged full-row mask and actual sprite. |
| `restore_parent_after_play` | Those live/normalized premises plus an exact actual `Played{next,lines}` result. Restoring `next.board` with the same retained mask and sprite recovers the parent board. |

All 32 stored bits are retained, including overflow rows 20–31 in generic
operands and temporary merged boards. Row zero is the floor. Masks and sprites
use original coordinates **before compaction**. Erasing before inserting deleted
rows changes those coordinates and is deliberately rejected by a mutant.

The raw merge and clear claims include every Nat column, including clipped
right-edge writes and columns at least ten. They do not assert legal placement
or a live cleared result. The successful-play claim has actual placement
validation and post-clear classification through its equality premise.
There is no packedness, width-fit, valid-bag, accepted-draw or reachability
premise. A Turn's remaining mask may be any U32; this theorem recovers only the
board, without reconstructing a previous bag mask or certifying a draw.

The mask and sprite are **retained metadata**, expressed as functions of the
parent in these statements. The reconstruction operation itself only receives
child/mask/sprite. These laws do not infer that metadata from the child or
establish that a producer enumerates it. They show that when the actual metadata
is included among inverse candidates, that candidate recovers the exact parent.
They are a left-inverse fact on actual forward steps, not a two-sided inverse
on arbitrary triples and not an unrestricted inverse-search completeness theorem.

`Proofs/ParentRestore.bend` proves per-bit OR removal under disjointness, lifts
it through all ten columns and composes `Merge.actual` with `Collision.actual`.
Existing complete-clear and row-restoration theorems then recover the pre-clear
merge. A proof-local outcome predicate transports recovery through placement
validation, finish classification and the specified successful result. No new
axiom or admitted goal is introduced; old laws and helper implementations stay
unchanged.

Liveness is essential even when a raw play returns `Played`: a parent with
row 31 occupied in column 0 and columns 4–9, and no other cells, is already lost
and normalized. A horizontal I at column 0 overlaps its existing row 31 cell,
completes row 31 and clears to the empty board. Removing the entire sprite from
the restored row would also remove that old cell. This raw counterexample is
not reachable from init. Likewise, a live parent with five existing full rows
can return `Played` after the four-fuel clear, but restoring its complete full
mask cannot reverse that insufficient-fuel operation. The normalization premise
supplies the earlier production clearing budget.

A fresh blind reviewer read stripped general/literal statements and permitted
pure dependencies before proof construction. Its translation agrees with all
premises, raw-word/clipping scope, board-only conclusion and literal fields.
The record and exact source hashes are under `artifacts/parent-restore/review/`.
The separate literal `Examples/ParentRestore.bend` pins a successful horizontal
I one-row clear, recovery with computed/explicit sprite metadata and independent
low/high-bit erasure in distinct columns. It constructs a Turn directly and
does not claim initial reachability or perform a draw/refill.

Finite compiled falsification checks all 1,048,576 one-row overlay pairs plus
10,000 seeded raw overlays: 59,049 disjoint cases recover exactly, and all
999,527 overlapping cases do not. It checks 354,064 canonical merge cases,
353,545 normalized clears (282 nonzero clears) and 245,840 actual successful
plays. Another 10,000 raw restoration triples agree with an independent row
coordinate model. Seed is `0x71ab329f`; 5,203,440 probe entry calls finish in
8.109139 seconds under forty internal / fifty external wall seconds and sixteen
million calls. These checks are finite falsification, not a universal backend
proof or a throughput benchmark.

Seven typed canaries instantiate disjoint high-bit overlay recovery, a live
nonnormalized merge, an actual clear, an actual play, clipped column 9, outside
column 10 and the already-lost-but-Played counterexample above. Ten registered
mutants omit disjointness; omit liveness from merge/clear/play; omit normalization
from clear/play; omit accepted-play equality; replace erase's AND by OR; ignore
the tenth sprite column; or erase before restoring rows. Five persistent literal
negatives demonstrate overlapping erasure, missing merge/play liveness, missing
normalization and an invented successor.

The final `make -C proofs-bend test` passes in 430.312046 seconds: 143 public,
35 example and two helper laws across 123 pure files; 51 fresh positive
baselines; all 161 mutants (34 Game / 127 specification); all 44 negatives;
sixteen tooling-control groups; and every existing finite integration. Observed
maximum child RSS is 635,420,672 bytes, a component observation rather than an
aggregate or enforced memory bound. The seven typed canaries pass separately
with exit zero and the exact ordinary verdict banner.

The independent audit binds all four reviewed statements and the closed literal,
preserves all 139 previous public statements and all prior pure implementations/
examples, retains all 151 old mutation rows, checks every selector and source
closure, and verifies all fresh mutation/baseline logs and target hashes. Exact
sources, reports and review bindings are under `artifacts/parent-restore/`;
`audit.json` binds the final source and companion evidence manifest. Checker
limits remain ten CPU / sixty wall seconds per entry, with at most four actual
Game workers. Optional BendTT kernel rechecking and uninstalled upstream
lawcheck/statechart tools remain unrun; no new state machine is added. Native,
SQLite and root Rust gates are skipped because their source/dependency closures
are unchanged. No installation, root-main merge or push is performed. The root
guide, kernel PERFORMANCE and SQLite documentation need no edit: routing, runtime and backends
remain unchanged.

[SUBMASKS.md](SUBMASKS.md) subsequently establishes complete mask coverage
for fixed placement metadata and the sixteen-candidate bound.
[INVERSE-GRID.md](INVERSE-GRID.md) then supplies complete action/shift/geometric
candidate coverage. [INVERSE-STATE.md](INVERSE-STATE.md) subsequently supplies
pure bag inversion and exact candidate admission/replay. Host correspondence
remains open. These bridges do not establish a nonempty safe closed
family or universal safe entry from the actual empty-board initial state.
