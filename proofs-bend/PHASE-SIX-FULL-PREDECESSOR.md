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
The expanded target's low-cell predecessors are checked below.
The higher predecessor tiers and eventual closure stay open.

## Check the low-cell phase-eight predecessors

A direct full-height inverse at budget 206 verifies 19 exact
suffix layers, and the upper pass covers 20 masks. The six-piece
layer after I remains unresolved after the work and audit caps.
No full-height exclusion follows from that run.

Reapply the occupancy budget at the low phase-eight counts. A
78-cell start can reach at most 106 cells in one bag, and an
88-cell start at most 116. Those bounds leave 40 and 73 eligible
targets respectively, including both earlier and new phase-six
winners. The column and row-grid enumerators agree on all 63
nonempty suffix masks for both budgets. The six-piece layer
after I is empty in both cases. In particular, no phase-eight
board with at most 88 cells can guarantee entry to the union of
126. Any closed family restricted to these phase-six boards
would need at least 98 occupied cells at every phase-eight
boundary. The first bag from empty can produce at most 28.

The 78- and 88-cell passes take 11.09 and 49.03 seconds with
73.5 and 105.2 MiB peak RSS per observed command. The 78-cell
launcher initially proceeded to the forward screen after the
empty-layer receipt and failed because there were no candidate
rows to read. The checked empty layer already supplies the
exclusion. The next launcher gates forward screening on an
actual preimage receipt. The capped full-height and bounded
runs are indexed by the two local manifests below.

| Tier | Manifest | SHA-256 |
| --- | --- | --- |
| 78 | `artifacts/phase-eight-expanded-78/delivery.json` | `09e1ef163aa44cbbfc737ec65ca6872c4ee5a2e95bd6935f7e3d99b53e9aae8f` |
| 88 | `artifacts/phase-eight-expanded-88/delivery.json` | `a9a34dcd94b7e249c5f16bf369c88de40a36928fd0b567060b1c7a78f0b9b245` |

## Check the 98-cell tier

The 126-cell occupancy budget leaves 98 eligible phase-six
targets. An exact reverse pass verifies 55 suffix layers. One
work cap prevents seven dependent layers from running. A
conservative pass verifies 62 layers by dropping uncomputed
draw constraints. Its six-piece upper layer after I contains
three boards.

The independently checked preimage of those three under I
contains 24 possible full-bag starts. For each start, some legal
two-draw prefix ending in I cannot reach its checked five-piece
upper layer under any placements. Four workers exhaust these
tests in 65,196 placement attempts. The coverage audit leaves
zero starts unresolved. A guaranteed one-bag handoff into the
expanded 126-board family therefore requires a phase-eight start
with at least **108 occupied cells**.

The reverse and conservative passes take 112.08 and 22.07
seconds, peaking at 127.8 and 118.8 MiB RSS per observed
command. The first preimage launch used the same log path as
its parent shell redirect. Its restart uses separate logs and
verifies the existing input manifest before resuming. Both
attempts are preserved in the evidence index at
`artifacts/phase-eight-expanded-98/delivery.json`, SHA-256
`89b0f94f63345e1d06168a45762a1b364c35168b9c608ea2e30bed19f8be77ea`.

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
