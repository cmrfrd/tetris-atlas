# Floor-hole barrier under the prefix-only restriction

Two universal laws establish the local obstruction suspected in
`REGIONAL-POLICY-SEARCH.md`. They are ordinary Bend checks, not a BendTT verdict
or an infinite-play result. The actual game kernel is unchanged at `167ef832`,
SHA-256 `ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.

## Claims and proof dependencies

`Rules/FloorBarrier.bend` observes one of the ten fixed columns. Indices at
least ten return zero, so the blocked premise is impossible there. `Blocked`
means precisely row zero empty and row one occupied; higher cells are arbitrary.
`Prefix(mask)` is `mask & (mask + 1 modulo 2^32) == 0`, including zero and the
all-ones word. It describes the experimental row-mask restriction, not a rule
of canonical Tetris.

- `floor_barrier_merge`: for every live raw board, catalog piece, rotation,
  natural drop column and observation index, a blocked column remains blocked
  through actual `Game.merge`. There is no placement-width, reachability or
  normalized-row premise. Invalid/clipped raw merge columns are also covered;
  no conclusion says that the corresponding complete play succeeds.
- `floor_barrier_prefix`: for every raw board with a blocked observed column,
  if its actual full-row mask is a bottom prefix, that mask is zero. This law
  needs no liveness or reachability premise. Row-one occupancy is redundant
  for this second implication, but shares the first law's barrier contract.

The first proof reuses `PotentialLanding.actual`, selects its corresponding
column order, and observes bit one. Filling the missing bottom cell would erase
the old overhang marker at row one, contradicting that proved order. `Merge.actual`
connects the sprite union to the executable merge. The second proof uses
`Rows.exact` and `Count.all_true` to rule out a full row zero, then
`Potential.overhang` to prove a prefix with low bit false is zero. All helper
proofs live in `Proofs/FloorBarrier.bend`, outside the game runtime.

The pinned skill's fresh blind review saw only stripped statements, imported
definitions and pinned Base. It confirmed these scopes, inhabited premises,
out-of-range vacuity and the lack of a complete-play invariant. Its independent
O-drop example clears row one and destroys the barrier. The review matches the
intended local claims; it supplies no proof term.

## Validation

The root check passes under the unchanged ten CPU / sixty wall-second limits.
Four supplemental literal laws check inhabited applications, selector boundaries
and prefix edge cases. Finite pre-proof falsification checks 235,200 actual merges
on six hundred live boards, 10,000 arbitrary raw-board full-row masks (9,772
prefix-premise hits), and 1,800 impossible out-of-range observation cases.
These finite controls do not replace the universal proofs.

Four new spec mutations alter the observed column, bottom row, cover row and
prefix arithmetic. Two new negative controls reject omitting Prefix and extending
preservation through actual row clearing. The initial decrement mutant used a
nonexistent Base name; that harness failure is retained and corrected to the
well-typed `U32.sub(mask,1)` before counting any rejection. The first scalar
proof attempt also needed the sprite's next word constructor exposed; its
diagnostic and correction are retained without changing either law.

Evidence is under `artifacts/floor-barrier/`, including frozen review inputs,
blind report, falsifier, literal checks, proof attempts and final gate logs.
Final suite totals and results are recorded in `PROGRESS.md`. No native producer,
Game, or existing worklist changed. Optional BendTT, external lawcheck/statechart,
GPU and unrelated root Cargo/merge gates remain unrun; no dependencies were added.

## Consequence for discovery and remaining work

Once this barrier exists, a successful live continuation restricted to prefix
row clears cannot clear a row on the next move: merge preserves the barrier
and the prefix mask must then be zero. Ordinary Tetris permits non-prefix
clears; its row-one recovery is demonstrated by the already checked history
from empty in `REGIONAL-POLICY-SEARCH.md`.

These local laws do not yet formalize the whole restricted-history cell-growth
bound, regional impossibility, or an all-opening S/Z quantifier. They justify
ending further prefix-only controller searches. Discovery must retain all
canonical row clears or supply a proved abstraction that handles them. A
replacement pressure family now has two checked finite programs recorded in
`FULL-PRESSURE.md`, but remains a proposed safe set until it has an actual
closed online policy, independently checked transitions and safe entry from
empty. The full finite-memory parallel infinite-play objective remains open.
