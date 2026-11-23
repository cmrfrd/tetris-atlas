# Exact return to the 53 phase-zero continuation boards

The exact backward game shows that a normalized, collectively packed two-cell or
twelve-cell board cannot guarantee a one-bag return to the 53 checked
phase-zero destinations. It also yields checked replies to specific
first draws. Those replies support 62 new complete fifth-bag programs
into the broader pressure family.

## Exhaust the small-board return game

Use the 53 exact phase-zero destinations from
[FIVE-PHASE-RETURN.md](FIVE-PHASE-RETURN.md), with all ten column words
and exhausted bag. Every destination has a checked finite
continuation. Seed the recurrence from
[EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md) with that entire set.

A state with `n` occupied cells and `r` remaining pieces has
remaining budget `n + 4*r`. Each successful move reduces this
quantity by ten per cleared row. Two-cell and twelve-cell
exhausted roots begin with budgets 30 and 40. Their entire
histories stay within the respective budget, even if an
intermediate board grows in height. The exact backward scan keeps
the full playable height and every allowed line clear. It tests
the complete predecessor of one available draw, followed by
every other draw against its exact winning layer.

| Remaining pieces | Budget 30 | Budget 40 |
|---:|---:|---:|
| 1 | 8,350 | 11,830 |
| 2 | 65,870 | 144,577 |
| 3 | 108,048 | 341,663 |
| 4 | 45,824 | 217,315 |
| 5 | 3,026 | 23,240 |
| 6 | 18 | 80 |
| 7 | 0 | 0 |

Every one of the 127 masks finishes in each budget domain.
An independently implemented row-grid enumerator compares all
exact states. Restricting each budget-40 layer to budget 30
reproduces the entire smaller layer. An unrestricted-budget
scan completes 67 masks before caps and omitted dependencies
leave the rank-seven result UNKNOWN.

At rank six, only masks reached after a first S, Z or T
draw have winning boards in either completed domain. The
empty rank-seven layers therefore rule out all-order one-bag
return to this target from either starting cell count.
The result covers that target and horizon. Safe play, a
larger destination family and longer renewals remain open.

## Verify actual openings and complete their other branches

All 80 budget-40 rank-six starts pass compiled exact Bend
against their replayed phase-zero leaves for all 720 remaining
orders. Removing one reached leaf or using only full-bag
versions of the terminals makes the checker reject.

Try first placements from all 40,003 two- and twelve-cell
boards in the actual fourth-bag frontier. The exhaustive
scan finds one supported draw each at 63 twelve-cell
boards, with 19 S, 18 Z and 26 T replies. It finds no
supported draw at a two-cell reached board. Fresh Game
replay verifies every selected refill, draw and placement.
The 63 first-draw replies account for 3,293,000,809,200
five-bag orders from the earlier checked entry.

These 63 roots lie outside the previous full fifth-bag cohort.
At 62 roots, the bounded native producer supplies the other
branches into the existing height-four pressure target. Replace
the one checked draw with the exact phase-zero response and
replay the whole bag. Compiled Bend, strict pressure checking
and paired all-order replay accept all 62 complete programs.
They cover 22,843,197,387,360 additional five-bag orders.
Of those, 3,376,081,795,128 reach a checked phase-zero board.
The remaining root has a checked first-draw reply and its
whole-bag completion remains UNKNOWN.

Across both full fifth-bag cohorts, the total is
1,814,327,088,950,880 covered five-bag orders, including
13,828,860,560,976 ending on one of the 53 checked phase-zero
boards. These finite results leave universal entry and safe
closure open.

## Evidence and bounds

The data and delivery audit are under
`artifacts/phase-zero-return/`. The independent checks take
16.20 and 82.60 observed seconds for budgets 30 and 40.
The actual first-move scan uses 4,798,904 Game placements.
At most four Game processes run concurrently. The backward
producer bounds each mask at 65,536 output rows, 262,144
candidate keys and sixteen million charged operations. The
largest observed command RSS is 262,684,672 bytes.

Fresh finite checks pass. The maintained Game and proof
sources and build gates are unchanged. The full Bend suite,
optional BendTT and native/SQLite gates, and root Rust gates
were skipped.


[COMPACT-PHASE-ZERO.md](COMPACT-PHASE-ZERO.md) follows the broader
height-three target and checks a full continuation at every leaf
of a folded fifth-bag policy.
