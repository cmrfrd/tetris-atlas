# Exact obstruction to guaranteed empty-board renewal

In the canonical Bend hard-drop model, no reachable exhausted
board has an online policy that guarantees an empty board at
the end of its next bag for every legal order. An independent
exhaustive computation gives an empty winning layer with six
pieces remaining, for every six-piece mask. A safe family can
still contain nonempty boards.

## Complete backward calculation

Index states by their exact ten column words and remaining
pieces in the current bag. The rank-zero target has ten zero
columns and exhausted bag. At positive rank, a board wins
exactly when each remaining piece has at least one actual
successful placement into that draw's winning child layer.
The piece is chosen before the placement.

To generate all candidates for a mask, pick any available
piece and take the inverse of its already computed child
layer. Every winning parent must appear in that inverse.
For each child, restore every candidate set of deleted full
rows, then subtract each contained translated sprite of the
chosen piece. Every deleted row must meet the placed sprite
because the parent has no full row. Replay actual draw and
play to check the exact child. Check all other available draws
against their full child layers by exhausting all forty move
codes.

The packed-row history and merge laws in
[OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md) cover every successful
history from empty. Thus the merged board's height equals the
child height plus the number of cleared rows. The full scan
uses all 20 playable rows and allows 24 pre-clear rows.
It retains canonical line clears at every height.

| Remaining pieces | Exact winning states over all masks |
|---:|---:|
| 1 | 68 |
| 2 | 1,392 |
| 3 | 4,984 |
| 4 | 4,007 |
| 5 | 240 |
| 6 | 0 |
| 7 | 0 |

The independent checker reconstructs the same recurrence in
row grids, enumerating row insertions separately from sprite
placement. It compares every exact state in all 127 masks.
Its singleton set also agrees exactly with the 68 empty
offers in [FIVE-PHASE-RETURN.md](FIVE-PHASE-RETURN.md). The
three-, four- and five-clear bounded scans are exactly the
corresponding projections of the full layers.

After the first draw of any bag, every successful move leaves
six pieces. None of those successor states can guarantee empty
at exhaustion. An adversary can therefore choose a legal
continuation avoiding empty while the player survives.
Repeating that choice at successive boundaries rules out a
guaranteed eventual return to exhausted empty, even with a
variable number of bags. This conclusion concerns empty-board
renewal. It leaves the broader survival and safe-set questions
open.

This is a finite checked computation using compiled Bend Game
and existing structural laws. The backward verifier's soundness
argument is stated above and is outside the ordinary Bend
proof corpus.

## Necessary size of a safe family

Any nonempty family of reachable exhausted boards closed under an
online bag policy must contain a nonempty board with a multiple of
ten occupied cells. The [successful-play conservation law](LAWS.bend)
adds four cells per success and subtracts ten per line. Over a
bag, occupancy therefore advances by eight modulo ten. Every
reachable boundary has even occupancy. Starting from any member
and following legal bags visits all five even residues, including
phase two. At that member, the next boundary has phase zero.
The empty-return obstruction gives a legal order that forces
a nonempty phase-zero destination under the family's policy.

Thus every such family contains a board with at least ten occupied
cells. Successful boundaries have no full row, so a board with
ten occupied cells needs at least two rows. This rules out all
height-one boundary families reachable from empty. The deduction
uses the phase cycle and the exact empty-target computation.

## Exact positive suffixes and reached starts

Only mask 115, O/I/T/L/J remaining, has positive states at rank
five. All 240 boards have 20 occupied cells. Each receives
an exact compiled Bend certificate for all 120 remaining orders
to exhausted empty. The removed-leaf and wrong-bag controls
reject.

None of the 246 selected fifth-bag starts in the previous
experiment can reach one of these boards by playing S and Z
in the first two moves. A separate inverse census works back
from the 240 suffix starts for S then Z and Z then S, and
joins both predecessor sets to the exact fourth-bag frontier.
It finds 75 actual reached starts with a conditional return,
68 of which support either order. Fresh actual refill and
two-move replay bind each origin to its checked rank-five
program. The 143 checked root and prefix pairs cover 17,160
local bag orders. Their exact incoming weights give
736,810,779,120 five-bag orders under the earlier verified
programs and these conditional replies. The conditional
replies do not extend the selected full-bag policy.

## Checks and bounds

All producer layers finish. The full search takes 7.49 observed
seconds. The independent row-grid scan initially hits a work
cap, then finishes in 7.50 seconds after caching compatible
restoration plans by child height. The work caps remain unchanged.
The independent scan makes 10,615,375 compiled Game placements.
At most four Game processes overlap. The largest observed
command RSS is 122,044,416 bytes. Data, typed certificate
checks and the delivery audit are under
`artifacts/exact-empty-return/`.

Fresh finite checks passed. The maintained Game and proof
sources are unchanged. The full Bend suite, optional BendTT
and native/SQLite gates, and root Rust gates were skipped.


[PHASE-ZERO-TARGET.md](PHASE-ZERO-TARGET.md) extends this recurrence
to the 53 checked phase-zero destinations and exact small-board budgets.
