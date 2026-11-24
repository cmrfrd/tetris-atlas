# Complete the phase-six predecessor of the 45-board target

The [rank-four frontier search](RANK-FOUR-FRONTIER.md) fixed 45
phase-four destinations with two checked bags after arrival. At the
full-height occupancy budget of 204, its exact first-I preimage
of the checked upper layer contained 8,233 boards. Its two-draw
screen reduced that to 397 boards. Forward searches classified 271
as losses for this target, accepted 44 policies and left 82 starts
above 96 occupied cells unresolved.

We reran exactly those 82 starts with the same target, Bend Game
transitions and inverse tables. The retry keeps a 65,536-state
memo per root and allows eight million placement calls and eleven
wall seconds per root. All 82 succeed, using a combined
30,827,690 calls and at most 418,005 calls at a single root. None
exhausts the new limits. The additional starts have 106, 116 or 126
occupied cells, with counts of 28, 32 and 22 respectively. Each
emitted policy uses at most 127 rows and ends at the same single
phase-four destination, regardless of the bag order.

The compiled Bend Atlas checker and separate Game replay verify
all 5,040 orders for each new start. Removing the reached
destination, forging its exhausted bag or removing the response
to I causes rejection. The final audit binds each replay and
binary table to exactly one previously unresolved start. Together
with the old exclusions and positives, this gives exactly **126
full-height phase-six boards** that can force a one-bag handoff
into the 45. Each guarantees three bags using the checked
continuation at its endpoint.

## Effect on the search from empty

The additional phase-six boards provide a larger target for the
previous [four-bag phase-eight search](PHASE-EIGHT-FOUR-BAG.md).
A one-bag handoff into the new slice requires at least 78
occupied cells at the preceding phase-eight boundary, since a bag
adds at most 28. The two reached 68-cell phase-eight winners
therefore still need a route through a different successor family.
The earlier [full-height obstruction](PHASE-ZERO-HIGH-RETURN.md)
continues to apply to the old 321-board phase-eight target.
The expanded target's predecessors and eventual closure require
separate checks.

## Evidence and limits

Four Game workers ran concurrently. The retry took 5.24 seconds
at 214.2 MiB peak RSS per observed command, and acceptance took
2.85 seconds at 78.6 MiB. Aggregate RSS was unmeasured. Evidence
at revision `91dbaf7b` is indexed by
`artifacts/phase-six-wide-retry/delivery.json`, SHA-256
`1d0e8aa930d9af52a8bd8bc9b7b837296f2b4b5d3a6a11e34145705659104ae0`.
The ordinary `make -C proofs-bend check` passed all four entries.
The full Bend and Rust suites and optional kernel verdict were
skipped. Guaranteed entry from empty and infinite play remain open.
