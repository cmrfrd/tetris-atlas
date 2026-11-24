# Search for new ways into the expanded phase-eight family

The [phase-four closure exclusion](PHASE-SIX-FULL-PREDECESSOR.md)
shows that a closed family from empty needs a phase-four board
outside the original 45. Two finite checks constrain where to
look for new routes.

## Check the four known phase-zero return starts at full height

The four 130-cell phase-zero boards that can finish the
74-cell anchor's three-bag route would have to be entered
from a phase-two board. The anchor-specific check only
needed to cover 102 occupied cells. Here the normalized
phase-two domain has at most 172 cells, giving a full-bag
budget of 200.

Both inverse enumerators check all 31 suffix masks after I
then L. The exact five-piece layer has 20 states. Independently
verified inversions give 768 starts before L and 22,646 starts
before I. L then I excludes 12,895. Among the remaining 9,751,
each fails a legal three-draw prefix containing I, L and one
other piece. Separate replay checks every assigned obstruction
over 69,048,541 placement attempts. The finite exhaustion
covers arbitrary legal placements.

No normalized phase-two board can guarantee entry to these
four in one bag. A new anchor cannot close through just these
four starts, even if its phase-two boards exceed 102 cells.
Policies into a larger phase-zero target remain separate.

The reverse pass takes 11.41 seconds at 81.9 MiB peak RSS.
Four workers run at most concurrently. The largest observed
independent replay command peaks at 84.3 MiB. Evidence is
indexed by `artifacts/phase-two-four-global/delivery.json`,
SHA-256
`6b5490da49bac8454836e461957f0fe28b1c67532014279320cf57b90a3347de`.

## Check the first pressure range for different phase-zero starts

From phase zero at or below 90 cells, the next bag ends at or
below 118. Exactly 118 members of the checked 4,490-board
phase-eight family are in that range. Use every such member as
a joint target, so the policy can choose among them after each
draw. The independent inverse checks cover all 63 suffix
masks at budget 118. The exact layer after I then O is empty.

No normalized phase-zero board through 90 occupied cells can
guarantee the next-bag handoff into the 4,490. The reverse pass
takes 12.55 seconds at 72.8 MiB peak RSS per observed command.
Evidence is indexed by
`artifacts/phase-zero-expanded-low-90/delivery.json`, SHA-256
`0a6d97f48bcd23430a6f986b197ef2194e855a9bf6f8247e5fcf0bd662d66e58`.

## Extend the exclusion through 100 cells

At 100 cells the next-bag budget is 128. Exactly 790 of
the 4,490 phase-eight boards can fit that budget. Reuse the
previous occupancy layers and check the new layer in 126
partitions across the 63 suffix masks. The checked six-piece
upper layer after I is empty, as is its independently verified
first-I preimage. This rules out a guaranteed one-bag handoff
to the 4,490 from every normalized phase-zero start through
100 cells. The four-worker reverse pass takes 118.96 seconds
at 104.0 MiB peak RSS per observed command.

## Narrow the cataloged phase-four candidates

A phase-four start with at most 44 cells can leave at most 100
by the next phase-zero boundary. A three-bag handoff into the
4,490 therefore requires at least 54 phase-four cells. Of the
2,776 phase-four boards in the checked catalog, 1,710 fall
below this bound.

Compare each of the other 1,066 with all phase-eight targets
within its three-bag area budget. The surviving original rows
must still occur in order at the bottom of the endpoint, each
containing all of its old cells. The allowed deletion count
is the number of lines cleared under cell conservation. Two
implementations test the same retention condition in opposite
row orders. They agree on all 4,022,814 in-range pairs and
reproduce the previous compatible target lists for both known
anchors.

This excludes 451 more phase-four boards, leaving 615 that pass
these necessary checks. Of those 615, 591 lie outside the
original 45. A bag-closed family that uses cataloged phase-four
boards and keeps its phase-eight slice within the checked
4,490 would have to use at least one of these 591.

| Occupied cells | Possible phase-four candidates outside the original 45 |
| --- | ---: |
| 54 | 24 |
| 64 | 93 |
| 74 | 293 |
| 84 | 75 |
| 94 | 106 |

From a 54-cell candidate, two bags can reach 110 cells only
by clearing zero lines. Whether any 110-cell state can force
the final handoff, or whether these phase-four states support
a closed family, remains open.

Evidence for both checks is indexed by
`artifacts/phase-four-expanded-census/delivery.json`,
SHA-256
`c4ae86745e62c58938e9c9fc286124cc67315571f7be4455614f71ac54a40183`.

## Use hard-drop obstructions to narrow the phase-four search

A hard drop cannot add a cell below an occupied cell in the
same column. Until an original row is cleared, its cells keep
their relative order with the other surviving original rows.
Thus before clearing an original row, every original cell above
one of its holes in the same column must have been cleared in an
earlier drop. For a surviving original row, an endpoint cannot
fill a hole that still has a surviving original cell above it.
Line clearing follows placement, so clearing the blocker and
the blocked row on the same drop cannot bypass the obstruction.
The Bend law `hard_drop_descent_clear` checks the underlying
clear-path property of the Game kernel.

Apply these conditions to all 269,969 pairs that passed the
retained-row screen. For each pair, cell conservation bounds
the number of original rows that may be cleared. One host
enumerator tests subsets of cleared original rows against
their blocker masks, then compares surviving packed rows
with the endpoint. An independent enumerator visits feasible
deletion orders and checks the endpoint column by column.
Both agree on every pair and reproduce a separate check of
the 54-cell slice. The screen runs in 4.69 seconds with
80.8 MiB peak process RSS and uses no Game workers.

| Occupied cells | Starts still possible | Outside the original 45 | Possible endpoint union |
| --- | ---: | ---: | ---: |
| 54 | 22 | 21 | 482 |
| 64 | 77 | 63 | 1,206 |
| 74 | 221 | 220 | 1,167 |
| 84 | 67 | 66 | 1,056 |
| 94 | 107 | 106 | 1,097 |
| All | 494 | 476 | 1,206 |

Across all five occupancies, 93,419 pairs survive. For the
same catalog-restricted closure scope, at least one of the 476
remaining boards outside the old 45 is necessary. For the
remaining 22 starts at 54 cells, the search can use each
start's surviving endpoint list and require zero clears
in the first two bags. These are geometric necessary
conditions. A surviving pair still needs legal placements,
and the return needs a single online policy across all bags.

The evidence manifest is `artifacts/phase-four-hard-drop/delivery.json`,
SHA-256 `b53c9096a641f6f7cf15fc0f796fd6a192b9dafd5bb6bc4e035c78733e3f01af`.

The direct Game and proof sources are unchanged. The ordinary
Bend gate passed. Full suites and the optional kernel verdict
were skipped. Higher phase-zero tiers, safe closure and
guaranteed entry from empty remain open.
