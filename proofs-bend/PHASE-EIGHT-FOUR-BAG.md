# Verify a four-bag phase-eight predecessor family

Freeze the [44 phase-six starts with three checked bags](RANK-FOUR-FRONTIER.md).
For an exhausted phase-eight board, ask whether one online
policy can enter this exact set after any of the 5,040 bag
orders. An accepting policy and the three guaranteed bags
at every destination give four bags of survival. All search
and replay use the actual hard-drop implementation compiled
from Bend.

## Resolve every phase-eight candidate

The [normalized capacity law](NORMALIZED-CAPACITY.md) and
cell conservation give a full-height budget of 206 for
occupied cells plus four times the remaining pieces.
Starting from the 44 exact targets, the independent column
and row-grid implementations verify 39 exact inverse layers.
Three computations hit caps and 21 depend on missing layers.
The conservative pass verifies 49 layers, dropping unresolved
draw constraints to enlarge the winning sets.

The upper layer after I first contains 184 boards. Inverting
the I placement gives 14,425 checked full-bag upper starts.
For each start, check the available two-draw tests in which
I occurs second. Four upper layers are available for this
screen. A start is eliminated if one of these prefixes has
no legal placement pair reaching its upper layer. The screen
makes 14,114,289 placement attempts and leaves 1,217 boards.

Run the exact forward recurrence for each remaining board.
At every draw, try legal placements until one has a winning
continuation. Reuse membership in completed exact layers as
an exact verdict and use conservative layers only for
rejection. The first pass returns 21 positives, 896
negatives and 300 unresolved starts at its 400,000-call
cap. All 300 pass on retry with a 3,200,000-call cap.

The compiled Bend exact Atlas checker accepts each of the
**321** emitted policies. Independent replay checks every
one of the 5,040 orders per policy and all destination boards.
Removing a required endpoint, forging its exhausted bag
mask or removing the response to I is rejected in every
policy. The accepted witnesses use at most 226 rows each and
reach one, two or four distinct boards. Across all candidates, they use
17 of the 44 targets. This exhausts the normalized phase-eight
predecessors of the frozen 44-board set. The winning starts
have 108, 118, 128 or 138 cells, with counts 1, 5, 99 and 216.

## Bound a five-bag return

The expanded catalog has 31,692 policies and 30,577 starts.
Independent pruning streams 39,788,305 endpoint edges and
retains **463, 380, 321 and zero** in successive rounds.
The new 321 phase-eight boards are exactly the four-bag
starts in this catalog.

The 463 first-round survivors cannot form a closed family
even with arbitrary legal placements. Such a family must
visit every even occupancy phase. Its phase-zero boards
have at most 30 cells, so its next phase-eight board has at
most 58. The next phase-six board has at most 86, below
the 96-cell minimum of the 44 new phase-six starts. The only
remaining candidates are the nine older phase-six survivors.
All nine fail the I-first handoff into the 45 phase-four
survivors, as established in the earlier search.

A phase-zero predecessor of any of the new phase-eight
winners needs at least **80 cells**, since one bag can
add at most 28. Stream the checked catalog to find the best
guaranteed terminal occupancy at phase zero for each new
phase-eight start, using stored options through the frozen
phase-six and phase-four targets. At each handoff take the
minimum across destinations and the maximum across available
policies. The best guarantee over the 321 starts is **20
cells**. Thus every such four-bag chain admits a bag history
that cannot return to this phase-eight group on the fifth
bag, regardless of the fifth-bag moves.

The two previously reached phase-eight winners have 68
cells and fall outside the exact predecessor family. This
increment certifies finite survival from new boards. A later
full-height check rules out guaranteed entry into this family
from empty and closure restricted to it. Whether a particular
sequence can reach one of these boards, and whether a larger or
different family can close, remain open.
[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md)

## Check resources and evidence

The forward search indexes exact ten-column words in a
packed table. Hash matches require equality of all ten
words. The controls cover a slot collision, duplicate
input and an empty index. An A–B–B–A comparison using 55
prior layers matches 162,668 hits and 162,668 misses with
the string-based index. Resident memory immediately after
index construction and collection falls from 94–96 MiB to
56 MiB. The observed end-to-end profile is 0.23–0.24
seconds for strings and 0.13–0.14 for packed words.

The exact and upper inverse passes take 129.04 and 64.38
seconds, the two forward passes 15.42 and 14.05 seconds,
and independent pruning 49.62 seconds. Up to four Game
workers run at once. The largest observed command peaks at
251.4 MiB RSS during the retry. Aggregate memory was
unmeasured.

The evidence and search sources are under
`artifacts/phase-eight-four-bag/` at revision `b4059f8b`.
The SHA-256 of `delivery.json` is
`040aa879db5f8ff4fc7c7ac8fac6132b9f53b6a521618aacfbff9f82f5f49cd6`.
`make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, external
skill tools and optional kernel verdict were skipped.
