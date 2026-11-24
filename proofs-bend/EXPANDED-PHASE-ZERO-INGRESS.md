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
by clearing zero lines. This reduces the three-bag question
at 54 cells to checking the 110-cell handoff.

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
22 starts that passed this screen at 54 cells, a return
would start with two bags without any clears. These are
geometric necessary conditions. A surviving pair still needs
legal placements and a single online policy across all bags.

The evidence manifest is `artifacts/phase-four-hard-drop/delivery.json`,
SHA-256 `b53c9096a641f6f7cf15fc0f796fd6a192b9dafd5bb6bc4e035c78733e3f01af`.

## Exclude phase-zero handoffs through 110 cells

A 110-cell phase-zero start has a one-bag budget of 138 cells.
Exactly 2,896 members of the 4,490 fit that budget. Reusing
the earlier layers, the two inverse enumerators agree across
1,813 partitions covering all 63 masks after I. The resulting
layer after I contains 24 boards. The independently verified
first-I inversion gives 233 possible 110-cell starts.

The forward screen exhausts the two-placement responses to
prefixes with I second. It excludes 209 of those starts in
508,106 placement attempts. For the remaining 24, the full
alternating search requires a reply to each legal next draw,
using compiled Bend Game and the verified layer lookups. It
excludes all 24 in 305,276 more placement attempts. The host
coverage audit accounts for all 233 starts with zero unknown
results and no accepted policies.

Consequently no phase-zero start through 110 cells can
guarantee a bag into the expanded family. Likewise, every
phase-four start through 54 cells fails the three-bag return,
since two bags can add at most 56 cells. A separate check
also excludes the 22 surviving 54-cell catalog entries
before using the forward verdicts. In a prefix without
clears, all original cells survive and cells below the
original column tops retain their occupancy. Both row
and column comparisons find zero compatible pairs between
the 22 starts and the 233 first-I candidates.

The catalog-restricted closure would therefore need at least
one of the 455 phase-four candidates outside the original 45
that survive the earlier row and hard-drop checks at 64
cells or above. The next phase-zero tier is 120 cells.
A route from a 64-cell phase-four start must reach that tier
with no clears in the first two bags, then complete a bag
into the expanded family.

The four-worker reverse run takes 800.15 seconds. The
largest observed command RSS is 232.8 MiB in reverse and
285.9 MiB in the forward checks. These are per-command
measurements. Two additional geometric screens at 54 cells
use the exposed slots before the first clear. They check
checkerboard capacity, connected-component capacity and room
for two disjoint translations of each tetromino. These
screens exclude none of the 1,211 earlier compatible pairs.
Their reports are retained with the exact search evidence.

Evidence is indexed by `artifacts/phase-zero-expanded-low-110/delivery.json`,
SHA-256 `cb4bbaad7b6f78130b28326b05a8b6e4eba464cb646fb92c3a7ddb5d02e312a6`.

## Narrow ingress from the existing phase-six family

A closure that uses the checked 4,490 phase-eight boards,
the 126 known phase-six predecessors and cataloged phase-four
boards has 472 eligible phase-four starts after the 110-cell
exclusion and the earlier hard-drop screen. Of those, 455
are outside the original 45.

Compare each of the 126 phase-six boards with every eligible
phase-four board using the one-bag cell budget. Check that
all surviving source cells can match the endpoint and that
an original cell above a hole cannot block a required fill.
One host implementation enumerates feasible original-row
deletion orders and compares the resulting fixed column
bits. The other walks the source rows top-down and tracks
the columns blocked by the surviving rows. Both agree on
all 59,472 pairs. The two implementations retain 13,248
pairs involving every phase-six source and only 258
phase-four targets, of which 242 are outside the old 45.

This narrows the joint target to 258 for an exact next-bag
check from the 126. Restricting the phase-six slice to those
126 is a hypothesis of this reduction. Phase-six boards
outside that family could give other routes into the catalog.
The host screen runs in 12.37 seconds at 45.4 MiB peak RSS.

For the independent 120-cell handoff search, an additional
64-cell screen checks two-bag packing into the slots that
could lead to each endpoint. It also charges one omitted
slot per row that would otherwise fill before the first
clear. Two implementations agree on all 13,362 pairs.
The screen leaves all those pairs open, so the return
search retains them.

Evidence is indexed by `artifacts/phase-six-to-expanded-four/delivery.json`,
SHA-256 `1c8faa8e78e7229e5d4cba3feadedfc56c7af5fecc2560cc1bb50f27f0c4bc85`.

## Preserve verified suffix layers beyond the row cap

The 120-cell search verifies suffix partitions against the
4,490-board target under budget 148. At rank two, three
high-pressure unions exceed the 131,072-row cap, and two
more exceed it when combined with their lower-pressure
carriers. All 554 partitions of those five masks passed the
independent inverse verifier.

A separate sorted disk merge verifies the partition hashes
and contiguous slices of the selected child, checks the other
child inputs, and merges the distinct state words. It then
combines each result with the checked lower-pressure layer.
The five combined carriers contain 1,171,388 rows in total.
The largest has 366,636 rows. The merge takes 2.98 seconds
with 68.0 MiB peak process RSS. The live reverse run
continues with its original settings.

A 64-cell phase-four start must add 56 cells without clearing
in the first two bags. At an intermediate boundary in its
third bag, the retained original rows must still match the
board, and a surviving original cell blocks additions below
it in the same column. At most four lines may have cleared,
since the full route can supply 148 cells and the smallest
target has 108. The partial checker audits the available
suffix layers and uses packed cell bitmaps to find a
compatible board for each source. Any empty intersection
is independently checked against every board in that carrier.
Across the six one-piece and fifteen two-piece masks, all
77 starts still have a compatible board per mask. Witnesses
may differ by mask. The bitmap scan takes 38.86 seconds
at 163.9 MiB peak RSS, and uses no Game workers.

Evidence is indexed by `artifacts/phase-four-64-suffix/delivery.json`,
SHA-256 `b47c9340a1ac529f1aea6a71883502ac067d74a7867b6239108f2abce0d992d0`.

## Index the recovered carriers without string keys

The T/L/J suffix has mask 112. Its three immediate child
carriers were all omitted by the live row cap. The disk
merge restores all three. The subsequent split can hold
two complete children for membership checks while
streaming a partition of the third.

`research/packed-board-index.mjs` indexes the ten canonical
column words directly. The hash selects candidate slots,
and a full ten-word equality check decides membership. The
loader checks the digest, file length, duplicates and the
600,000-row per-carrier ceiling.

A paired string/packed/packed/string experiment
loads all 903,702 boards across the three restored children.
Every stored board and its corresponding high-bit mutation
are checked, for 1,807,404 probes per arm. Both lookups
give the expected verdict on every probe. The packed
commands both take 0.54 seconds and peak at 228.6–256.6 MiB
RSS. The string commands take 1.60–1.63 seconds and peak
at 475.2–648.9 MiB RSS. Empty, forged digest, truncated,
duplicate and size-cap controls also pass.

The measurements cover host lookup during the live reverse
run. The packed replay reproduces a frozen partition's
155 rows and digest and verifies 2,687 rows in the first
T/L/J partition. The O/T/L forward replay checks both
previously omitted draw obligations and reduces its upper
carrier from 846,089 rows to 176,619. The T/L/J result
covers one partition.

Lookup evidence is indexed by `artifacts/phase-zero-120-cap-repair/index-delivery.json`,
SHA-256 `29aeaf6525200a8c89b58cb4c04490a8b73701ecc49623798c06aab49023448b`.

## Exclude 23 more 64-cell starts with three pieces remaining

An audited snapshot combines 965 completed rank-three
partitions into eleven suffix carriers while the other
partitions run. It checks every selected-child slice,
the supplied sibling descriptors, and the independent
verification digest. It merges the verified 148-pressure
rows with the previous occupancy tiers on disk.

For a 64-cell phase-four start, any guaranteed three-bag
return into the 4,490 must finish the first two bags at 120
cells. The next bag can start with I, T, L, J in that
order. At that point O, S and Z remain. There are 21,723
boards in the audited upper carrier for that suffix.

The retained-row and hard-drop intersection with that
carrier is empty for 23 of the 77 remaining 64-cell
starts. The bitmap scan checks all eleven available
masks, and an independent top-down row search exhausts
the carrier for each empty intersection. All exclusions
come from the O/S/Z carrier. Of the 23 excluded starts,
19 are outside the original 45. The broader phase-four
catalog now has 449 candidates, including 436 outside the
45. Under the additional restriction to the 126 phase-six
boards, the target narrows to 240, including 227 outside the
45.

The snapshot takes 4.06 seconds with 63.6 MiB peak RSS.
The streamed geometry check takes 37.97 seconds with
83.1 MiB peak RSS. Both run without Game workers. The
snapshot also preserves the 846,089-row O/T/L upper
carrier. A queued forward replay can tighten it using
the two required draw checks that the row cap prevented
during the live inversion.

Evidence is indexed by `artifacts/phase-four-64-rank-three/delivery.json`,
SHA-256 `5236e292d20b65ad2a2d3417077991ca971cc770aa085143c17bbac806afb37d`.

## Exclude two more starts by the colors of their added cells

Four more audited rank-three carriers leave the remaining
54 starts geometrically possible. In the 21,723-board O/S/Z
carrier, those 54 starts have 11,637 compatible pairs.
Checking room for the first fourteen pieces above the
initial column tops leaves those pairs unchanged.

Two starts can only match boards with 136 cells. Each has
exactly 13 such matches. A 64-cell start reaches 136 cells
after eighteen drops only with zero clears. The new cells
then retain their checkerboard colors. The first two bags
and the I/T/L/J prefix contain three T pieces. Each T
contributes one or three dark cells, and the other
fifteen pieces contribute two each. The possible dark
counts are 33, 35, 37 and 39. All 26 matches require 36.
The canonical orientations were checked directly for
those color counts and for cell connectivity. The ordinary
Bend checker also proves the exact sprite populations in
`shape_checkerboard_counts` and the coordinate parity shift
in `checkerboard_translation`. The finite exclusion uses
the independently audited search carrier and host geometry
check. A history-level color theorem remains open.

An independent row search exhausts all 21,723 boards for
each of the two starts and confirms the exact match set.
This leaves 52 starts at 64 cells. The broader phase-four
catalog has 447 candidates, including 434 outside the
original 45. With the additional restriction to the
126 phase-six boards, 239 remain, including 226 outside
the original 45.

Evidence is indexed by `artifacts/phase-four-64-rank-three-followup/delivery.json`,
SHA-256 `3ecb61da9149c8324712a3bdc9897759ab76cb8c2b1701baf08c8d86d845c56d`.

## Exclude eight starts one drop earlier in the third bag

After I, L and J in the third bag, O, S, Z and T remain.
A snapshot audits 43 partitions for that four-piece
suffix and combines the high-pressure states with the
previous occupancy tiers. Its upper carrier has 9,601
boards. For each of the remaining 52 starts, the
retained-row and hard-drop screen checks whether any
carrier board could follow the source. It exhausts the
carrier a second time for each empty intersection.

Eight starts fail the three-bag return on that legal
prefix. This leaves 44 starts at 64 cells. The broader
catalog has 439 candidates, including 428 outside the
original 45. With the additional restriction to the 126
phase-six boards, 234 remain, including 223 outside the
original 45.

Evidence is indexed by `artifacts/phase-four-64-rank-four/delivery.json`,
SHA-256 `30fccb767da506ec9702877e43689fca67532a037e2490a266c1244e0471da6e`.

## Exclude four more starts by checkerboard parity after I/L/J

Six additional four-piece carriers pass the partition
audit. They leave all 44 remaining 64-cell starts
geometrically possible. A stronger check on the O/S/Z/T
carrier excludes four of those starts.

After two full bags and I, L and J, there have been 17
drops and exactly two T pieces. With zero clears the
68 added cells must contain 32, 34 or 36 dark cells.
Across all 9,601 boards for the suffix, the only 11
geometric matches for the four starts require zero
clears and have 33 or 35 new dark cells. An independent
checker exhausts the carrier for each start and confirms
both the clear counts and the checkerboard counts.

This leaves 40 starts at 64 cells. The broader phase-four
catalog has 435 candidates, including 424 outside the
original 45. With the additional restriction to the 126
phase-six boards, 231 remain, including 220 outside the
original 45.

Evidence is indexed by `artifacts/phase-four-64-rank-four-followup/delivery.json`,
SHA-256 `cdbf561c5a02b33dfa94665dbcba9b9dbc5ca63b95e7c3dbce0920c9185788fa`.

## Track tetromino footprints across clears in the third bag

The first two bags from a 64-cell candidate must end at
120 cells with zero clears. For an audited four-piece
suffix, the third bag's first three drops may clear rows.
The host check assigns the cleared rows to these three
drops and reconstructs their labels before compaction.
The [packed-row invariant](OCCUPIED-HISTORY.md) ensures
that every label through the highest touched row is either
present at the end or counted among the clears.

The original cells and all 68 added cells can then be
compared in the same row coordinates. Each late tetromino
must fit in those added cells when projected through the
previously removed labels. It must also touch each row
cleared by that drop. A cell beneath an original blocker
can only be filled once that blocker row has cleared. The
remaining 56 cells must be available above the original
column tops for the first two bags, with their required
checkerboard counts and room for two disjoint placements
of each piece.

Exhausting those relaxed footprints after I/L/J excludes
two starts. Each had four row-compatible matches, all
with two clears. An independent row scan exhausts all
9,601 suffix states, and the late-footprint check repeats
the failed searches in reverse enumeration order. A
query that reaches the 30,000-node work cap stays open.
A surviving footprint indicates geometric compatibility.

The remaining 21 orders beginning with I across the eleven
audited four-piece carriers exclude one more source. Both
I/J/S and I/J/Z exclude that same board. Combining the
exclusions leaves 37 starts at 64 cells. The broader
catalog has 432 candidates, including 421 outside the
original 45. Restricting ingress to the 126 phase-six
boards leaves 228 candidates, including 217 outside the 45.

Evidence is indexed by `artifacts/phase-four-64-rank-four-second/delivery.json`,
SHA-256 `ec0762e604afeeb22d5f29e20a1c5ea9c272214546f19414dbb4b75089e693cb`.

## Exclude the remaining cataloged 64-cell starts

The 120-cell reverse run completes all high-pressure
layers required for an upper after I. It has 82 new rows
at pressure 148 and 106 including the lower layers.
An independent first-I inversion bounds possible 120-cell
starts by 1,743 boards. Forward screening before an
I-second suffix excludes 1,671. The full alternating
search first reaches its work cap on the remaining 72.
The follow-up below settles all 72.

For a cataloged 64-cell source, the first two bags must
reach 120 cells with zero clears. The column masks of
the 1,743 candidates must agree with each source below
its original column tops. Independent row and column
comparisons find an empty intersection for 36 of the
37 remaining sources. The last source has 39 possible
destinations in the first-I upper. Only eleven survive
the I-second screen.

The sole source must guarantee two bags into these
eleven boards. For each of its seven opening draws,
two searches exhaust the online reply obligation using
compiled Bend transitions. They use different
enumeration orders and compare retained cells by columns
and rows respectively. Both report a loss for every
opening draw, with no capped results. Across the fourteen
checks, they try 1,559,609 placements. Every successful
transition under consideration clears zero lines. An
intermediate board can retain a target only while its
cells through each column's current top agree with the
target. Future hard drops cannot fill a hole below that
top unless an intervening clear removes the blocker.

This excludes all cataloged phase-four starts through
64 cells for the three-bag return into the 4,490. It
leaves 395 candidates in the broader catalog, including
392 outside the original 45. If the phase-six slice
also stays within the 126 checked predecessors, the
joint phase-four target has 191 candidates, of which
188 are outside the original 45.

Evidence is indexed by `artifacts/phase-four-64-exact-120/delivery.json`,
SHA-256 `eb49712ad834c7a125c73fdf4315d45d512eef7a6c20a020ba5b7a06e4cdc880`.

## Check the unique 120-cell handoff into the expanded family

A three-draw forward test checks the 72 open starts
against the verified four-piece suffix layers. It covers
84 legal prefixes and excludes 71 starts. Every exclusion
is replayed over all replies with the move enumeration
reordered. The remaining board also passes the 336
available fixed four-draw checks and all 14 restricted
online four-draw checks.

The full-bag retry restores the verified occupancy-128
upper lookups and uses exact single-piece membership when
available. It finds a 293-node policy for the last board.
The independent compiled Bend acceptance replays all 5,040
bag orders from the actual exhausted state. Its ten
destinations are in the 4,490-board family. Removing a
leaf, changing a bag mask, and omitting a response each
fail the acceptance controls. The 120-cell tier therefore
has exactly one guaranteed one-bag handoff. The focused
search tries 728,741 placements.

The 191-target phase-six reverse retry checks eleven
suffix masks. The O/T layer reaches its work cap, leaving
the dependent suffix obligations open.

## Exclude full-height entry into the five known handoffs

The joint target includes the unique 120-cell board
and the four earlier 130-cell boards. Independent
inverse enumeration checks all 31 suffix masks after
I then L. The exact 20-board layer for that prefix is
byte-identical to the one for the four-board target.
Its checked preimage of 22,646 phase-two possibilities
and the 12,895 exclusions by L then I therefore carry over.

The other 9,751 starts need fresh checks against the
enlarged three-draw suffix layers. Compiled Bend
replays each earlier counterprefix, testing the other
prefixes containing I and L when needed. All 9,751
are excluded in 61,190,880 placement attempts. No
normalized phase-two board at any playable height can
guarantee entry into the five in one bag.

A closure through this expanded phase-eight family now
needs a different phase-zero handoff somewhere in its
cycle. The full 130-cell tier and higher tiers remain open.

Evidence is indexed by `artifacts/phase-two-five-global/delivery.json`,
SHA-256 `12a0a4506191c94f0b7e71a8fbdd5e682de002f50264c985892ed2859d74fa97`.

## Start the 130-cell tier with a restricted draw prefix

Any strategy from a 74-cell start guaranteeing three bags
into the 4,490 must finish its first bag without clearing
on every legal draw history. From the resulting phase-two
state it cannot guarantee the second bag ends within the
five known handoffs. Some second-bag order must therefore
reach a different handoff. The first two bags can supply
at most 130 cells, and every winning handoff through 120
is already in the five. This forces a new 130-cell
destination without clears on that history.

A row and column enumeration checks the necessary
no-clear packing condition for all 36,174 earlier
compatible source and target pairs. Each restores
possible cleared-row labels and requires room for the
first fourteen tetrominoes in cells exposed before the
first clear. All 221 source candidates and all pairs
remain. The two checks agree throughout. The host
process takes 70.26 seconds with 49.6 MiB peak RSS.

The 130-cell reverse run uses all 4,490 targets and the
19 masks needed for a forced prefix beginning with I
and continuing with L and J in either order. An exact
winning policy must support both of those continuations.
The independent verifier and partition audit have finished
the first 14 masks across 791 partitions. The checked
three-piece suffixes exclude 58 of the 221 starts at 74
cells. A complete row scan rechecks each empty intersection.
After I/T/L/J the O/S/Z carrier excludes 55 starts, and
after I/O/L/J the S/Z/T carrier excludes three more. The
remaining phase-four catalog has 337 candidates, including
334 outside the original 45. Restricting the phase-six
slice to the 126 leaves 177 targets, including 174 outside
the original 45.

The higher layers are in progress. The queued forward
screen checks all six orders of I, L and J and preserves
the surviving upper candidates for a full-bag online search.

Evidence is indexed by `artifacts/phase-four-74-no-clear/delivery.json`,
SHA-256 `876b4fa7eaf255bc879c763dec5de365145bdd2b798fb7b0538df47784bbe200`.

## Narrow the 74-cell routes after I/L/J

The audited O/S/Z/T carrier at pressure at most 158 has
25,877 boards. After two no-clear bags from 74 cells
and the I/L/J prefix in the third bag, a surviving
source must have a row-compatible board in that carrier.
The bitmap intersection and independent row scan exclude
54 more starts.

Restoring candidate cleared rows and assigning them to
I, L or J then excludes eleven further starts. The three
late footprints must fit around the surviving original
blockers. The other 56 cells must fit in the space
available before any clear, and their board at the end
of the second bag must be packed and have no full row.
The independent row scan exhausts every compatible
carrier board for each exclusion. An alternate move
enumeration checks the failed footprint searches.
The 30,000-node cap leaves 88 queries open.

This leaves 98 starts at 74 cells. The broader
phase-four catalog has 272 candidates, including 269
outside the original 45. Restricting the phase-six slice
to the 126 leaves 153 targets, including 150 outside
the original 45.

## Prepare bounded disk recovery for the 130-cell root

Eighteen continuation masks have now been audited
across 1,394 partitions. The 130-cell continuation
layer after I has 476,160 boards. The inverse of that draw
is partitioned into 930 blocks of 512 child boards. The disk fallback
checks partition bytes and verifier receipts, then
sorts each individual run and merges up to 64 runs at
once. It publishes a sorted, distinct union after
the final row count and digest are known. Unverified
partitions and resource-limited unions remain open.

The merge reproduces all 803,588 high-pressure rows
from the frozen 192-partition O/T/L carrier byte for
byte. It takes 2.74 seconds with 36.7 MiB peak RSS.
A smaller row-cap control publishes no carrier.

The live inverse completes all 930 partitions and exceeds
the in-memory row cap. The independent disk audit and
merge recover 3,102,525 distinct 130-cell boards in
11.50 seconds with 34.6 MiB peak process RSS. This is
an upper set for the forced prefix. The forward screen
checks the six I/L/J draw orders in digest-bound slices
of 512 boards. The full 130-cell verdict is pending.

Evidence is indexed by `artifacts/phase-four-74-no-clear/rank-four-delivery.json`,
SHA-256 `66e8dd6ec1ca92321a274f2fa41d750de6bc1193df2f87eb8eb714e504379503`.
The recovered root is indexed by `artifacts/phase-zero-expanded-130-prefix/root-delivery.json`,
SHA-256 `5104a613d6deeda866d3d1367513a830f74f757fdbd2af658188ae064809d494`.

## Screen the 74-cell catalog against the recovered carrier

Intersecting all 3,102,525 carrier rows with the 98 remaining
74-cell sources leaves 85 sources and 567,060 pairs across 52,661
destinations. With hard drops and no clears, each column keeps
every cell through its original top, including holes. The
intersection compares a direct check of those cells against a
transposed bitmap check on every pair. It
omits the four previously known 130-cell handoffs, since the
required continuation must reach a novel one. Peak RSS is 66.5 MiB.

The 56 added cells must partition into two of each tetromino.
Only T has nonzero checkerboard imbalance, so the full difference
has 26, 28 or 30 cells of either color. Every connected component
must have a size divisible by four, and the sum of the absolute
deviations from half its size across components is at most two.
A packed flood and a separate grid traversal agree on every pair.
This leaves 17 sources, 17,460 pairs and 5,478 distinct
destinations. Peak RSS is 106.2 MiB. These are necessary tests.
Legal hard-drop reachability needs a separate check.

The combined screens exclude 81 cataloged starts. The broader
catalog now has 191 unresolved starts, 189 outside the 45.
The slice with phase six restricted to the 126 has 99 unresolved
starts, 97 outside the 45. These counts include other population tiers.

The compiled Bend replay reused 405 digest-checked slices and
put the 82 slices that contain all 5,478 destinations first.
All 82 priority slices finished. The six I/L/J draw orders
leave 2,443 destinations and 6,591 pairs across the same 17
sources. Every source still has a possible destination. The
full carrier replay continues. The driver keeps only receipt
metadata in memory for completed slices and streams their
records when assembling the final result.

Evidence is indexed by `artifacts/phase-four-74-no-clear/raw-footprint-delivery.json`,
SHA-256 `e6b99ea212bbad9b89c336f2de2246d7c001afab6db9467a661bc6f9290e5302`.

## Check exact two-bag reachability for candidate pairs

The 6,591 pairs from the priority replay enter two host searches
with the sprite columns read from the pinned Bend source. The reverse
search removes only a whole surface tetromino, preserves every source
cell and requires the recovered parent to support the hard drop.
The forward search computes the hard-drop landing and checks all
changed columns against the destination through their new tops.
Both track the remaining pieces separately in each bag. The
per-pair limits are 300,000 placement probes and 32,768 memo entries.

The two directions agree wherever both finish. They exclude 321
pairs, find concrete paths for 1,464 pairs, and leave 4,806 open at
the cap. Across all 17 sources, 2,316 destinations remain possible.
The two directions emit 1,673 witnesses between them. A fresh
compile of the pinned game matches the replay engine byte for byte.
Compiled Bend accepts all 1,673 paths with zero clears, exact bag
refill and consumption, and the expected exhausted destination.
An impossible single-bag target with cells confined to two
nonadjacent columns is rejected in both directions. An earlier
negative control reached the work cap and remains inconclusive.

The reverse and forward cohorts each contain four host workers.
Peak per-worker RSS is 203.8 MiB in reverse and 195.9 MiB forward.
The compiled replay uses one Game worker with 73.1 MiB peak RSS.
It runs after the active global workers drain. The global scan
then resumes from 738 verified receipts and rechecks the priority
summary. These paths establish existential reachability of their
endpoints. An online three-bag handoff still needs a response to
every legal draw, including an all-order final-bag policy from its
novel endpoint.

Evidence is indexed by `artifacts/phase-four-74-no-clear/reachability-delivery.json`,
SHA-256 `e959a8cc09623b3f2274edc142cd15acd1a38c8b5edfbcc792d3495ae8297eef`.

## Check the all-order final bag from the possible destinations

The 2,316 destinations of the preceding section enter a full
bag search. At each state it requires a legal reply to each
remaining draw before advancing. The search uses compiled Bend
for moves and exact membership in the 4,490-board target at bag
exhaustion. Digest-checked suffix carriers are used to reject
states with no possible continuation. Membership in a carrier
alone supplies no successful reply.

A 120,000-placement pass excludes 2,306 destinations. All of
those failures occur after an adversarial first I, and each is
reproduced with the placement enumeration reversed. Ten remain
open after a retry capped at four million placements each. The
same discovery routine also exceeds its cap on five known
positive controls. The positive control for acceptance uses
the saved 293-node policy from the 120-cell singleton. It
passes a fresh compiled Bend replay of all 5,040 orders. The
checker rejects a removed endpoint, a wrong endpoint bag and a
missing draw response.

The four-worker coordinator scans fixed batches and caps each
worker at 65,536 memo entries and 4.5 million indexed rows. Peak
per-worker RSS is 512.6 MiB across the main passes and 737.3 MiB
for the focused retry. The global prefix scan resumes from
1,108 verified slices after the focused workers finish.

The ten open destinations occur in the remaining pairs of
only three of the 17 starts. The other 14 have no remaining
candidate novel handoff through 130 cells and are excluded from
the three-bag return into the 4,490. The broader catalog now has
177 unresolved starts, 175 outside the 45. The slice with phase
six restricted to the 126 has 91 unresolved starts, 89 outside
the 45. These counts include other population tiers. The ten
destination verdicts and the global 130-cell scan remain open.

Evidence is indexed by `artifacts/phase-zero-expanded-130-prefix/all-order/delivery.json`,
SHA-256 `4a259fb2a982332c027ca74ec799f503a886a236112d805bff5cd704ab3221a8`.

## Exclude the last three cataloged 74-cell starts

After every first-bag history under a winning strategy, some
legal continuation through the second bag must reach a novel
130-cell destination with no clears. The full-height phase-two
cut forbids guaranteeing entry into the five known handoffs.
The new test therefore requires a reply to every draw in the
first bag and allows any draw in the second bag. It permits
every legal no-clear placement in both bags. Failure of this
relaxed test excludes the three-bag return.

The first pass checks all seven openings at each of the three
sources. An opening Z excludes the first source in 40 placement
probes in each direction. The deeper pass checks whether every
available draw has a destination-compatible reply before
descending through the first bag. An opening I then excludes
each of the other two sources. With draw order held fixed, both
placement orders exhaust the branches and reproduce the two
exclusions. The first case takes 3,281,130 and 3,247,322 probes.
The second takes 1,849,070 and 2,143,876 probes. Other capped
opening queries are unnecessary for these three exclusions.

The controls check a fixed O opening that can land, a floating
target that cannot land, the difference between an existential
and universal draw, and the work-cap result. No more than four
Game workers run at once. The deeper pass caps each at eight
million probes and 65,536 memo entries. Peak process RSS was
118.6 MiB. After the focused replays finish, the global prefix
scan resumes from 1,314 verified slices.

All cataloged starts through 74 cells are now excluded for a
three-bag return to the 4,490. The broader catalog has 174
remaining candidates, 172 outside the 45. Of the 174, 67 have
84 cells and 107 have 94 cells. Restricting phase six to the
126 leaves 88 candidates, 86 outside the 45.

Evidence is indexed by `artifacts/phase-zero-expanded-130-prefix/all-order/mixed/delivery.json`,
SHA-256 `828c7be0611ba19bf57c3fbdfbab8d9d745fc53f093de61f31ef9e1f11841b09`.

## Split the 84-cell routes by the first two bags' clear count

Two bags from an 84-cell start can add at most 56 cells.
After every first-bag history of a successful strategy, some
second-bag history must reach a novel handoff. The five known
handoffs have no guaranteed full-height predecessor. All
winning handoffs through 120 cells are known. A novel handoff
must therefore have 130 cells after one clear or 140 cells
after none. Every first-bag history must use at most one clear.

For the 130-cell branch, enumerate the deleted original row,
including a row above all the original cells. If an original
cell above a hole in that row survives, hard drop cannot fill
the hole before clearing it. After deleting an allowed row,
the surviving cells and holes through each compacted column
top must match the destination. Independent row and column
implementations agree on all 294 source-specific variants.
Direct and transposed bitmap comparisons agree across all
3,102,525 rows of the audited 130-cell upper carrier.

Excluding the four known 130-cell handoffs leaves 280,997
source-destination pairs, across 65,721 destinations and
25 sources. The other 42 sources must finish the first bag
without a clear on every history and must reach a 140-cell
handoff on some second-bag continuation. The host intersection
takes 61.24 seconds at 149.3 MiB peak process RSS. The first
57 available slices of the global Bend scan check 15,738 of
the 65,721 destinations and narrow the upper to 56,282 across
the same 25 sources.

For the 140-cell branch, the 67 sources' geometry allows
17,666 source-to-final pairs across 1,056 of the 4,490
final boards. This union seeds the pressure-168 suffix
inversion. Two compiled Bend enumerations agree on all 36
partitions for the single remaining I, S, Z and T masks.
The new high-pressure row counts are 36, 55, 58 and 145,
respectively. Exact original-column retention leaves 18, 24,
28 and 66 high rows compatible with at least one source.
The merged masks also include the independently audited
lower-pressure upper rows. The largest worker peaks at
69.1 MiB RSS. The global 130-cell replay resumes from 1,586
verified slices. Neither branch has a completed verdict.

Evidence is indexed by `artifacts/phase-four-84/delivery.json`,
SHA-256 `c547e552b2f8cea0058fa30d4ca4ecad03adf705a5058dd164a6dfc3b02b3ff0`.

## Recover the scoped 140-cell carrier and exclude 42 starts

At any state on the scoped route, the cell count plus four
times the remaining drops gives the occupancy budget. The
difference from 168 gives ten cells per line already cleared.
For each 84-cell origin, enumerate which original rows could
have been deleted within that count. A deleted row cannot
have a hole beneath a surviving original cell in that column.
Every surviving cell and hole through the compacted column
top must agree with the intermediate board. Row and column
implementations agree on the deletion variants. Direct and
bitmap comparisons agree on retained boards. The four merged
rank-one inputs shrink from 212,779 rows to 31,699.

Bend inversion and a row-based verifier agree on all 212
partitions across ranks two through four. The four-piece suffix
with O/S/Z/T has 1,334 rows after origin filtering. Ranks
five and six add 52 checked partitions. The exhausted
140-cell root must admit a reply to I into the checked
six-piece upper. All 122 partitions of that inversion pass,
but the combined root exceeds the 300,000-row in-memory cap.
A digest-bound disk merge independently audits all 122 and
recovers 422,626 distinct root boards in 1.53 seconds at
33.4 MiB peak RSS. The largest compiled inverse worker peaks
at 105.3 MiB, and the host origin filter peaks at 293.0 MiB.

Exact source-column retention and two implementations of the
two-bag footprint test leave 35,504 pairs across 21,650
140-cell destinations and 11 sources. Every one of those
11 sources also has a 130-cell upper candidate. The other
42 sources with no novel 130-cell destination now fail the
140-cell branch as well. Those 42 cannot guarantee the
three-bag return to the 4,490.

This leaves 25 starts at 84 cells and 107 at 94 cells.
In the broader catalog, 131 of the 132 remaining starts
are outside the original 45. Restricting phase six to the
126 leaves 65 starts, 64 outside the original 45. The global
130-cell replay resumes from 1,946 verified slices. The
remaining 140-cell destinations still require the all-order
final-bag and first-two-bag reachability checks.

Evidence is indexed by `artifacts/phase-four-84/handoff-delivery.json`,
SHA-256 `77507c01930d6fb170741038a2b605946337e8da1b7fa7091a9feb30863b477f`.

## Check the scoped final bag and exclude 13 more starts

The global 130-cell scan puts 197 unfinished slices relevant
to the 84-cell origins ahead of the remaining work. Across all
254 relevant slices it checks the six I/L/J prefixes for
65,721 destinations. The 27,521 survivors account for 118,597
source-destination pairs across all 25 sources. Coverage and
carrier identities are checked again from every relevant
receipt. The wider scan continues from 2,391 verified slices.

For each 130- and 140-cell destination, the final-bag search
requires a placement for each legal draw. It uses the checked
source-compatible suffix layers for pruning and exact
membership in the 1,056 destination union at exhaustion.
The search caps each root at 20,000 placements and each worker
at 65,536 memo entries. For the 130-cell branch, 27,010 of
27,521 destinations fail under both placement orders, leaving
511 open. That includes eleven one-direction losses whose
reverse order reaches the cap. For the 140-cell branch,
21,534 of 21,650 fail under both placement orders, leaving
116 open. All reproduced exclusions have an opening I.
Both positive controls replay 5,040 orders into the same
1,056-board union and reject invalid endpoint and draw data.
No new all-order final-bag policy was accepted. Peak worker
RSS is 146.4 MiB at 130 and 140.6 MiB at 140.

The remaining 140-cell upper has 155 source-destination pairs.
Two host reachability searches give 39 complete exclusions,
75 pairs with a concrete path, and 41 open at the cap.
An alternative reverse enumerator reproduces 37 exclusions.
Its other two checks reach the cap, and the exhaustive forward
runs establish those exclusions. Compiled Bend accepts all 106
emitted paths, including duplicates between the two directions.
Every path consumes two complete bags without clearing and
matches its destination. This leaves 79 possible 140-cell
destinations. The 511 possible 130-cell destinations still need
the first-two-bag reachability check.

Eight starts have a possible 130-cell route and eight have
a possible 140-cell route. Four occur in both groups, leaving
12 of the earlier 25. The broader catalog has 119 remaining
starts, 118 outside the original 45. Restricting phase six
to the 126 leaves 52 starts, 51 outside the original 45.

Evidence is indexed by `artifacts/phase-four-84/all-order-delivery.json`,
SHA-256 `a051dac90b898707b6f2335097379375118f89be13ec0c731bf5ab06ea26e07e`.

## Narrow the 84-cell tier to a single start

A deeper final-bag search checks the 511 and 79 open
destinations at 400,000 placement probes per root. Reversed
placement enumeration reproduces 357 exclusions at 130 cells
and 21 at 140. The 154 and 58 others remain possible in this
pass. No new final-bag policy is accepted.

For the first two bags, the mixed draw test requires a
reply for every draw in bag one and allows any legal draw
in bag two. An actual move can use at most one clear across
the prefix. The state is compared with the 140-cell targets
using exact column retention and with the 130-cell targets
using column retention after the one possible clear. Before
the clear, row and column methods independently check the
possible row deletions. Both methods reproduce nine source
exclusions across the initial and reply-first passes. The
controls check a legal O drop both with and without a clear,
a blocked clear, a universal draw failure and a capped query.

For the three remaining sources, each possible final-bag
opening receives its own 40,000-placement budget, so a
difficult earlier opening cannot cap later ones. This
excludes 61 of the 154 possible 130-cell destinations and
all 50 relevant 140-cell destinations. One source loses
its last route. Each of the final two sources now needs a
one-clear route to a 130-cell destination.

For one of those two sources, the opening Z defeats the
mixed test in 2,549,008 probes. Keeping draw order fixed,
reversing movement enumeration and using the row-based
geometry check reproduces the exclusion in 1,828,797 probes.
The other source remains open with 21 candidate destinations.
The global 130-cell scan resumes from 2,681 verified slices.

The broader catalog now has 108 candidates, 107 outside the
original 45. Restricting phase six to the 126 leaves 42, of
which 41 are outside the 45. The frozen 94-cell scope has 107
sources and 25,006 source-to-final pairs across 1,097 possible
final boards. A novel handoff from 94 cells must have 130,
140 or 150 cells after two, one or zero clears, respectively.

Evidence is indexed by `artifacts/phase-four-84/deep-delivery.json`,
SHA-256 `c4c3227cf14bcce6847a453db17abc6b0fab01935302542e414cc4c210eca4f5`.

## Narrow the last 84-cell route and start the 94-cell tiers

Separate final-bag opening checks run at 400,000 placement
probes per draw for each of the last 21 destinations. Both
placement orders exclude 16 destinations. Five remain for
the last 84-cell start. A separate two-bag reverse search
undoes the one clear by restoring the cleared row and
requiring the last placement to fill it. It checks the
hard-drop surface, all remaining pieces and exact live
parents. Both enumerations pass small clear and no-clear
controls, but all 21 destination queries hit resource limits.
The mixed draw check also reaches its cap in both orders
for all seven openings against the five survivors.

For 94-cell starts, a novel 130-cell handoff requires two
clears in the first two bags. A row and column enumeration
agrees on all 1,074 source-specific deletion variants.
The variants include fewer than two deleted original rows
because a clear may occur above the original stack. A direct
bucket check and a transposed bitmap agree across the full
3,102,525-row carrier. The screen leaves the 130-cell route
open for 39 of the 107 starts, with 337,377 pairs across
65,826 destinations. The other 68 need a 140- or 150-cell
handoff. The host screen takes 104.43 seconds with 149.0 MiB
peak process RSS.

All 254 relevant slices already have verified receipts.
Joining them reduces the 130-cell upper to 27,557 destinations
and 140,400 pairs, with the same 39 sources. The wider scan
resumes from 3,004 verified slices.

Bend inversion and a row-based verifier agree on 72 rank-one
partitions for the 140-cell budget of 168 and the 150-cell
budget of 178. At 168 the single remaining I, S, Z and T
masks have 36, 55, 58 and 145 high-pressure rows. At 178
all four high-pressure layers are empty. A route facing one
of those last pieces therefore needs a clear before that
last move. Lower-pressure paths remain possible. Combining
the verified bands and filtering by source geometry reduces
the rank-one inputs from 212,779 rows to 32,260. Higher ranks
and the all-order final-bag verdicts remain open.

Evidence is indexed by `artifacts/phase-four-94/delivery.json`,
SHA-256 `1c74acb1695bfd06dd37b3912dee0b73db5d5b1ca20730c5edbd095c26a1ecb6`.

## Check all three handoff tiers and exclude 90 starts at 94 cells

The scoped inverse uses the 1,097-board destination union.
At each rank it combines the audited lower-pressure carrier
with the pressure-168 and pressure-178 bands, then applies
the row-deletion and column-retention tests for the 94-cell
sources. The pressure-168 inversion only consumes children
at pressure 168 or below. The independent audit binds every
selected child slice, verification receipt and merged layer.
All 538 partitions at ranks two through six pass. The
I/L/J suffix layer at rank four is empty at pressure 178.
The corresponding draw prefix requires a clear by the third
drop of the final bag. The six-piece layer after I retains
34,324 rows across all pressure bands.

The phase-zero inversion checks 122 partitions at pressure
168 and 135 at pressure 178. A bounded-memory disk merge
recovers 422,626 distinct 140-cell boards and 649,681 distinct
150-cell boards. Exact one-clear source retention leaves
498,596 pairs over 220,832 possible 140-cell destinations
and 16 sources. At 150 cells, no-clear retention and both
footprint enumerations leave 6,499 pairs over 2,253
destinations and three sources. These are upper sets.

For the 130-cell route, the final-bag check tests all 27,557
surviving destinations against exact membership in the
1,097-board union at exhaustion. The cap is 20,000 placement
probes per root. A legal opening I excludes 27,046
destinations in both move orders. The 511 still open occur
in 1,159 pairs across ten sources. A known positive policy
replays all 5,040 bag orders, and the verifier refuses its
three corrupted versions. No new policy passes. The largest
compiled worker peaks at 152.8 MiB RSS.

The join across the three branches excludes 90 of the 107
94-cell starts. Seventeen still have possible routes. Along
with the remaining 84-cell start, the broader catalog now
has 18 candidates, all outside the original 45. Restricting
phase six to the 126 leaves 16 candidates, all outside the
original 45. The global 130-cell replay resumes from 3,220
verified slices.

Evidence is indexed by `artifacts/phase-four-94/scoped-three-tier-delivery.json`,
SHA-256 `b048ed95c38be01572f9aeea03b5312ff21a6e610bd00ea56dfaf203e71f4363`.

## Exclude the 150-cell branch and narrow the 94-cell tier to two starts

The opening check restricts the environment to I/L/J in the
first three draws. At each draw it requires a placement that
preserves a reply to every remaining legal ordering of the
trio. The four-piece destination layer is a verified upper
bound. The check uses separate enumeration orders and treats
capped branches as open. It excludes 162,961 of 220,832
140-cell candidates and 2,013 of 2,253 150-cell candidates.

Checking the rest of the bag against exact membership in the
1,097-board union rules out all 240 remaining 150-cell
candidates and 57,498 of the 57,871 remaining at 140. Both
move orders reproduce those exclusions at a 30,000-placement
budget per root. A known positive policy is independently
replayed across 5,040 orders and the checker rejects its
three corrupted versions. No new policy passes. Three more
sources lose their last route. Observed peak worker RSS is
221.0 MiB for the opening check and 153.0 MiB for the
final-bag check.

Restarting the budget at 40,000 placements for each possible
opening draw excludes 418 of the 511 open 130-cell handoffs
and 300 of the 373 open 140-cell handoffs. Both enumeration
orders reproduce the exclusions. This removes four more
sources and leaves ten to check for two-bag reachability.

For the first two bags, the mixed draw check requires a legal
reply for each first-bag draw and allows any second-bag draw.
It tracks both the one-clear 140-cell branch and the two-clear
130-cell branch on the same state. The independent row and
column geometry implementations project the live board
through the remaining clears. The controls exercise zero,
one and two clears, blocked clears, universal draw failure and
work caps. Both enumerations reproduce eight source
exclusions in 29 opening queries, capped at 250,000 placement
probes per query. The largest mixed worker peaks at 85.4 MiB.

Two 94-cell starts remain. Their combined upper contains 93
possible 130-cell destinations and 73 at 140 cells. Together
with the last 84-cell start, the broader catalog and the
126-predecessor phase-six restriction each leave three starts.
All three are outside the original 45. The global 130-cell
replay resumes from 3,486 verified slices.

Evidence is indexed by `artifacts/phase-four-94/higher-final-delivery.json`,
SHA-256 `d72d75554966007838f802a485e56709d6f9c442d3482865f047a33a34414b80`.

## Use the known-handoff counterstrategy to exclude two more starts

The checked phase-two obstruction supplies a fixed draw prefix
for every normalized board at the end of the first bag. Outside
the exact I/L preimage the prefix is I/L. Of its 22,646 boards,
12,895 have an L/I obstruction and 9,751 have a checked
three-piece obstruction. Every legal reply to the prescribed
prefix ends outside the exact winning region for the five
known handoffs. All prescribed prefixes consume I and L.

The preliminary search assumed that every suffix after the
prefix would stay outside the five handoffs. That inference
does not follow from being outside the winning region.
The result of that search is discarded.

The corrected search uses all 31 nonempty suffix masks
of O/S/Z/T/J and the exact terminal set of five. At a state
outside a suffix winning layer, there is a legal draw whose
every legal placement misses the next winning layer. The
replay checks every placement when selecting such a draw,
including moves that use more clears than the novel route
allows. It requires a legal policy response for each draw
with this property and stays outside the known winning
layers until exhaustion. A winning three-bag policy must
therefore find a novel handoff on every history allowed by
this restricted adversary. At the first-bag boundary the
checker verifies the live board, occupied-row normalization
and absence of full rows before looking up its counterprefix.
The suffix lookup also checks the occupancy budget and mask.

An initial Z rules out the last 84-cell source and one of
the two 94-cell sources. Compiled Bend reproduces both
exclusions in reversed placement and draw enumeration.
The 84-cell queries use 187,400 and 268,320 placement probes.
The 94-cell queries use 527,680 and 334,360. The first
attempt on the surviving source reaches the outer process
timeout. Its seven opening queries are retried separately
with a wrapper budget that covers both internal passes.

Exactly one cataloged 94-cell source remains open. Its
upper routes contain 93 possible 130-cell handoffs and 73
possible 140-cell handoffs. It is outside the original 45
and inside the restriction to the 126 phase-six
predecessors. The global scan retains 3,708 verified
slices at the latest restart.

Evidence is indexed by `artifacts/phase-four-94/known-trap-delivery.json`,
SHA-256 `8da45b1d6174d64ef217e77b60f02a56341b79b0487c8682af547a2fd08a5cd2`.

## Exclude the last cataloged start with a fixed I/L prefix

The seven opening queries for the last 94-cell start all
reach their work or time caps. The final-bag retry instead
uses separate budgets of 400,000 placement probes for each
first draw and 80,000 for a fixed two-draw prefix. Both
placement orders reproduce 82 exclusions at 130 cells and
61 at 140. Eleven and twelve novel destinations remain,
respectively.

Use those 23 possible handoffs together with the five
previously known handoffs as a terminal union for bag two.
Starting at 94 cells, its boundary budget is 150. Any
guaranteed three-bag return must accommodate I then L in
its second bag. The state after those two draws must be
able to finish with an online reply for every ordering of
O/S/Z/T/J into the 28-board union.

Inverse enumeration and the independent row verifier agree
on all 31 nonempty masks of those five pieces. The exact
five-draw layer has 52 states, 39 with 130 cells and 13
with 120. At that boundary the initial 94 cells have received
nine pieces, so the two populations require zero or one
clear, respectively. Both the independently enumerated
row-deletion orders and the column retention check exclude
all 52 states from the last source. This excludes the source
without enumerating the first-bag placements.

The 2,776 cataloged phase-four starts are now excluded for
the guaranteed three-bag return to the 4,490. A closed
family from empty must use a phase-four board outside this
catalog or a phase-eight board outside the checked family.
The global 130-cell scan resumes from 3,824 verified slices.

Evidence is indexed by `artifacts/phase-four-94/catalog-close-delivery.json`,
SHA-256 `a621f60a390430736029d0188412f99824215f69a8b898b133a76ce5e50581bd`.

The ordinary Bend gate passes. Full suites and the optional
kernel verdict were skipped. Higher phase-zero tiers, safe
closure and guaranteed entry from empty remain open.

## Test the full-bag check on the global 130-cell upper set

Take 512 fixed-prefix survivors from 16 checked slices across the
carrier and the ten open destinations from the earlier 74-cell route.
First require a placement after each of I, L and J in every possible
draw order, with the placement chosen before the next draw is known.
Use the verified O/S/Z/T upper layer at the end of the third draw.
Both enumeration orders retain all 522 boards. This adaptive prefix
adds no exclusions on the pilot.

Check those same boards against exact exhausted membership in the
4,490 phase-eight destinations. Allow every legal order after the
first draw. Restart the 40,000-placement budget for each possible
opening piece and count an exclusion only when both move orders
identify the same losing opening draw. An observed cap leaves the
board open. The full-bag check excludes all 522 boards: I defeats
507 and L defeats the other 15, including all ten previously open
destinations. These exclusions concern reaching this exact target
over one bag.

The initial control attempted to rediscover a previously checked
policy within a work cap and returned unknown. The corrected control
replays its saved witness with compiled Bend Game, checking every
draw edge and its terminal membership. The batch driver repacks that
witness from its seven opening responses, replays the result and
rejects a version with the response to I removed. Newly discovered
witnesses need separate compiled Bend certificate acceptance and
a replay of all 5,040 orders before admission.

A disjoint batch over four contiguous 4,096-row ranges of the
carrier checks the 7,747 boards retained by the fixed-prefix screen.
The full-bag check excludes every one in both move orders. Across
the two batches, 8,269 distinct destinations are now excluded and
no additional policy is accepted. The prefix replay resumed from
4,508 verified slices. The full-bag driver is queued behind it
and independently checks the coverage of its input slices.

The largest observed worker peaked at 541.7 MiB RSS. The full-bag
pilot took 1.32 seconds and the disjoint batch took 8.04 seconds
with up to four Game workers. The batch driver holds at most four
shards of up to 2,048 roots at once and retains receipts for
resumption. Aggregate RSS was unmeasured. The inputs and receipts
are indexed by
`artifacts/phase-zero-expanded-130-prefix/exact-pilot-delivery.json`,
SHA-256 `fd147b8bc0cd6eac9c696fadbb8223f6a05c03313d92edea8aef4a6ac94a0840`.

The ordinary `make -C proofs-bend check` gate passes. The full
Bend and Rust suites and optional kernel verdict were skipped.
Classifying the rest of the global carrier, safe closure and
guaranteed entry from empty remain open.

## Compare full-bag worker memory layouts

Two four-worker A–B–B–A comparisons use the same four full-bag
shards. Every trial agrees on all 7,052 root outcomes, exhausted
opening queries, recheck results and 20,133,096 placement probes.

The mapped index keeps the checked 40-byte board rows in their
original files and shares separately prebuilt hash slots. It
compares all ten words at lookup. The standalone audit finds
all 4,435,394 rows across 69 tables, tests an absent board per
row and rejects a removed occupied slot with a fresh checksum.
The first audit found that Bun 1.3.9 requires user write access
to open a private mapping; the retry grants that access to the
generated slot files. The lookup code performs no writes.

For each comparison, the time below is the median cohort time.
The two memory columns are the median of the largest per-command
peak in each cohort. The footprint measurement is from macOS
`/usr/bin/time -l`.

| Layout | Cohort time (s) | Peak RSS (MiB) | Peak footprint (MiB) |
| --- | ---: | ---: | ---: |
| Copied board and slot arrays | 4.27 | 552.6 | 566.8 |
| Mapped boards and prebuilt slots | 3.97 | 741.1 | 495.1 |
| Array-flattened memo key | 4.36 | 567.8 | 573.5 |
| Direct memo key with identical code units | 3.23 | 672.5 | 633.3 |

Mapped indexing lowers measured footprint and raises RSS. The
direct key improves time and raises both observed memory peaks.
The queued sweep retains its baseline worker. These comparisons
give per-command peaks rather than aggregate memory bounds.

The mapped and direct-key summaries are beneath
`artifacts/phase-zero-expanded-130-prefix/`, respectively at
`mapped-index/benchmark/summary.json` (SHA-256
`243571675613addb13d2e4be9bce0096b3a9633a73cbbea0e602256e9531d024`)
and `direct-key/benchmark/summary.json` (SHA-256
`14e3c88e85d9a43a838c35d50993363cdd19f3dd664bf4313ca5e3ec1841ab3b`).

## Complete the global 130-cell prefix replay

All 6,060 slices now cover the entire 3,102,525-board
upper carrier. A separate streaming audit checks each slice
against the original payload and reconstructs the ordered list
of survivors. The fixed-prefix workers exclude 1,799,080 starts
and leave 1,303,445 for full-bag checking.

| First counterprefix found | Excluded starts |
| --- | ---: |
| L, I, J | 899,557 |
| L, J, I | 568,804 |
| J, I, L | 330,135 |
| J, L, I | 584 |

The two enumeration orders use 72,479,706,073 discovery probes
and 15,397,609,120 recheck probes in compiled Bend Game. The
full-bag driver now consumes the survivors in four-worker
batches. Budget exhaustion stays open. A surviving fixed-prefix
check establishes only the necessary prefix conditions.

The controlling receipts under
`artifacts/phase-zero-expanded-130-prefix/screen-prefix/`
are `summary.json` (SHA-256
`202db38e5d2a7579d3941f413255104302f49f652d641aaf435c5b839ca5ccc1`)
and `complete-audit.json` (SHA-256
`3043cc8e0f73759f954b3c0e216a8f8b8c6be8815befdf5e337b99a0b8b5d4b4`).

## Retry the first capped global candidates

Freeze the 156 roots whose first global receipts exhaust
all seven 40,000-placement opening budgets. Rerun each with
a 200,000-placement budget per opening against the same
exact target and verified suffix tables. A losing opening
must be reproduced in the reverse move order.

Both move orders exclude 30 roots. The other 126 hit a cap
and remain open. The four-worker retry uses 198,440,606
placement probes and takes 24.66 seconds at 809.9 MiB
peak RSS per observed command. The original full-bag
receipts are preserved. Its running
totals use the original cap, and the rechecked exclusions
are recorded separately until final reconciliation.

The retry receipt at
`artifacts/phase-zero-expanded-130-prefix/cap-retry/summary.json`
has SHA-256
`f6ce2af0d59aa3a3e760ff5093cc2ec78c7de4ab21cfe5c54703144596c0cc5d`.

## Check the remaining capped starts with shared losses and longer prefixes

The 126 unresolved roots from the first retry receive up to
450,000 probes per opening draw. The two move orders use
separate fixed-capacity tables of fully exhausted losses.
A cache hit checks every column and the remaining bag.
Eviction only requires recomputation. Opening-specific root
results and capped states are never cached. The opening order
tries draws left open by the earlier run first.

The new retry excludes another 13 roots and leaves 113
open. It uses 299,871,036 Game probes and takes 31.27
seconds with four workers. The largest command peaks at
809.4 MiB RSS. The changed budget and draw ordering prevent
a cache-only speed comparison. A forced-collision control
checks exact board and mask matching plus eviction.

Next check prefixes consisting of I, L, J and one of
O, S, Z or T. The search can use all legal placements
within each fixed prefix and checks verified upper
membership at every available layer. It tests 10,832
prefixes across the 113 boards with up to 60,000 probes
per order. Both move orders exclude ordinal 29,051
with I, T, J, L. The other 112 remain open. This pass
takes 19.66 seconds at 400.7 MiB peak command RSS.

The receipts under `artifacts/phase-zero-expanded-130-prefix/`
are `cap-shared/summary.json` (SHA-256
`c644861322718cf80622b41ed23b3c196efef6d280ae168614fdb3c2e8d8d885`)
and `cap-four-prefix/summary.json` (SHA-256
`e77122f8ed395312682914ad9dc3cd5169cae86dc09e6e913f21bee106e00b72`).

## Reconcile the completed 130-cell full-bag sweep

All 1,303,445 fixed-prefix survivors receive a 40,000-placement
budget per opening draw. The audited sweep excludes 1,303,141
and leaves 304 open at that budget. The sweep uses 4,271,932,154
compiled Game probes across 961 work partitions, with up to
four workers and a 743.9 MiB peak per observed command.

A separate reconciliation reads the complete surviving ordinal
stream and binds it to the exact receipt requests. The four
previously verified 130-cell policies match four of the open
ordinals exactly. Each already handles all 5,040 possible orders
and lands in the same 4,490-board target. The three bounded
retries account for a further 44 exclusions.

| Full-bag result among the prefix survivors | Starts |
| --- | ---: |
| Excluded | 1,303,185 |
| Previously certified one-bag policies | 4 |
| Still open | 256 |

The completed run classifies every covered input as excluded,
certified, or open. The 256 open cases and the four known
policies are the remaining possible handoffs in this carrier.
The running reflected 120-cell inverse pass uses its separate
8,980-board target. A closed safe set and guaranteed entry from
empty remain open.

The receipts under
`artifacts/phase-zero-expanded-130-prefix/global-exact/`
are `summary.json` (SHA-256
`d5b4926d819869d130b662ec04fd30c4a55aa099fd94004939c70224b26c10c4`)
and `reconciled.json` (SHA-256
`3ea9be6194a257e283d1e55ffd2294120a7cdc024d5081e5c38b66dbebd687ea`).

## Prioritize the remaining full-bag searches

Recover the exact 256 unresolved starts from the reconciled sweep. Bind each
to its audited carrier ordinal and read its latest full-bag draw results
from the checked request receipts. The strongest previous attempt solved
three opening draws on 20 starts and two on 92 starts. The other 144 had
no successful opening in their latest attempt. A successful opening here
is a partial search result for that draw.

The deeper retry uses the same exact 4,490-board target and certified upper
tables, with up to 2,000,000 placement probes per opening draw and a
12-second wall limit per search. It starts with the 20 most promising
boards and tries unresolved draws first. It rechecks exclusions in the
reverse placement order, and each complete positive requires compiled Bend
acceptance plus replay of all 5,040 orders. The four-worker run is queued
behind the reflected 120-cell computation.

Input controls verified coverage of all 256 starts across 32 requests and
rejected an incorrect input digest. The preflight manifest is
`artifacts/phase-zero-expanded-130-prefix/deep-retry/preflight.json`
with SHA-256
`66be47c8e156f45612f4ff97de2d464e64e7b232c855ff7d63654262db774e69`.
The preflight exercised the request loader. The actual deeper searches
and any resulting new phase-zero handoffs remain pending.

## Certify five more phase-zero handoffs

The deeper retry finishes all 256 starts in 178.2 observed seconds with
four workers. Both move orders exclude 59 starts. Five new one-bag
policies pass compiled Bend acceptance, independent replay of all 5,040
orders each, and the removed-target, wrong-bag and missing-move controls.
The remaining 192 starts are open.

The five policies have 1,045 rows in total and reach 21 distinct boards
within the same 4,490-board phase-eight target. Including the earlier
search, the exact 130-cell census now contains 1,303,244 exclusions,
nine certified one-bag policies and 192 open starts. All five new
starts occupy distinct orbits outside the previous ten-state phase-two
target. A 20-state target is prepared, pending reflected-policy
acceptance and a new phase-two inverse pass. Safe closure and guaranteed
entry from empty remain open.

The retry summary under
`artifacts/phase-zero-expanded-130-prefix/deep-retry/summary.json` has
SHA-256 `1167642483a9868e95744d5a310621f6f9bb6e21685eac93e39b34581ff877e4`.
The pending target under
`artifacts/phase-two-deep-reflected/pending-target.json` has SHA-256
`f6d11021142b72f054811057c6b43189ce1af12294ecab1f593f675a6c18b1be`.

## Check the enlarged 20-state target from phase two

All five new reflected policies pass compiled Bend and independent
replay of every bag order. Reflected endpoint multiplicities match
the original five receipts exactly. The 20 physical states then
form the target for the full-capacity phase-two inverse calculation.

Both enumerators agree on all 31 suffix masks. Adding the ten
physical destinations increases the inverse sets at ranks one
through four by 859, 2,675, 1,386 and 104 rows respectively.
At rank five the exact 21-board I/L suffix layer is identical to
the ten-state run. The necessary I-then-L preimage is also identical,
with 22,669 normalized phase-two starts.

Both forward placement orders exclude all these starts. L then I
excludes 12,916 and legal three-piece prefixes exclude the other
9,753. The fresh scan uses 30,250,687 Game probes. No normalized
phase-two start guarantees a one-bag handoff into these 20 states.
Wider targets, other entry horizons and general survival remain open.

The first inverse launch stopped on the previous seed count in
the grid verifier. Both seed checks now bind the expanded count,
and the failed output is retained. The target growth audit
`artifacts/phase-two-deep-reflected/target-growth-audit.json` has
SHA-256 `e13d084f23ff529480f92e2431c73af8080094f8a0b4ddb6f6648da5e5efb879`.

## Prioritize the four single-draw gaps

Of the 192 open 130-cell starts, four solved six of the seven
opening draws in the audited deep retry. All four still need a
response to Z first. The ordinals are 23,660, 30,368, 1,483,092
and 1,483,093. The next retry spends up to eight million placements
and 40 seconds per opening, starting with Z. If Z succeeds, it
reconstructs all six other branches before submitting a complete
certificate to compiled Bend and all-order replay.

The four input checks pass and the corrupted request digest
is rejected. The four-worker retry ran at a drained checkpoint
of the 120-cell sweep. Its input plan at
`artifacts/phase-zero-expanded-130-prefix/z-first-retry/plan.json`
has SHA-256
`994d9d7d3b2cf36b5cbc56965fc2b0c3114be95e680b677a89a80c1d2d9bdd10`.

### Verify all four complete policies

The checkpoint paused new work and let each in-flight shard
finish. The priority retry tried three Z placements taken from
nearby verified boards first. The distance counted changed
cells between exact boards. All 40 actions remained eligible.

All four starts answered Z first within 3.58 to 4.02 million
placement probes, then reconstructed answers for every other
opening piece. Compiled Bend acceptance and independent Game
replay covered all 5,040 bag orders for each policy. The
removed-target, wrong-bag and missing-response controls reject
for all four. The policies have 697 rows and reach 11 distinct
boards in the 4,490-board target. The complete 130-cell prefix
survivor census now has 1,303,244 exclusions, 13 certified
handoffs and 188 unresolved starts.

The four-worker retry and certificate checks took 4.73 seconds
at up to 609.3 MiB RSS per observed command. Dispatch then
resumed the 120-cell sweep. The new roots and their reflections
would add eight physical boards outside the frozen 128-board
target. All four independent reflection checks passed at the
next drained checkpoint. Entry into a larger target remains open.

The audit at
`artifacts/phase-zero-expanded-130-prefix/z-first-retry/priority-audit.json`
has SHA-256
`a8f732d37eb6e3fea869952b99d436e5b4473c0508dbf23497a2e6c660179060`.

## Certify the nine starts with S-first and Z-first gaps

The deep retry had nine starts with answers to five opening
draws and unresolved branches for S and Z. Order their root
actions using the nearest nine verified boards. Try Z and S
before reconstructing the other branches. Every trial retains
the full legal action set and an eight-million-probe budget per
opening.

All nine produce complete policies. Compiled Bend accepts each
one, independent Game replay covers all 5,040 orders per start,
and all 27 acceptance controls reject. The new policies total
1,506 rows and reach 21 distinct boards in the 4,490-board
target. The 130-cell census now has 1,303,244 exclusions, 22
certified handoffs and 179 unresolved starts.

Four workers use 59,857,129 placement probes in 11.23 observed
seconds, including certificate acceptance. Peak RSS is 611.4 MiB
for one observed command. The audit at
`artifacts/phase-zero-expanded-130-prefix/sz-retry/audit.json`
has SHA-256
`29a9e448cfb7642c6ccbb42b914633a0aab38a666fde63b26fc0019fed31285b`.

## Check a pilot for the three unresolved opening pieces

The 130-cell receipts now contain 87 starts whose only unresolved
opening pieces are S, Z and T. Take the 12 closest starts to the
18 checked originals used as move-order examples. Each prioritizes
T, Z and S and has the same eight-million-probe budget per opening.
Four input shards pass preflight. The pilot runs after the 154-board
inverse recovery releases the four Game worker slots. Its plan at
`artifacts/phase-zero-expanded-130-prefix/szt-pilot/plan.json`
has SHA-256
`c4a6cdc6ac25223f49a6e0a86fe97128adc0126e75f6b722dbaf60bc41027b57`.

The pilot completes all 12 starts. Reuse the four-worker checkpoint
for the other 75 starts, with the same checked move-order examples
and per-opening limit. The extension certifies 69 and leaves six
unresolved. Compiled Bend accepts every complete policy, independent
Game replay covers all 5,040 bag orders per start, and the three
corruption controls for each certificate reject.

The 81 new policies have 14,491 rows and 139 distinct destinations.
The 130-cell fixed-prefix census now contains 1,303,244 exclusions,
103 certified handoffs and 98 unresolved starts. Five of the six
remaining pilot-and-extension cases cap on T first. The other solves
T and caps on Z.

The pilot and extension take 15.25 and 78.64 observed seconds,
respectively, including certificate acceptance. Their search uses
687,674,670 placement probes at up to 639.8 MiB RSS per observed
command. The audited digests under
`artifacts/phase-zero-expanded-130-prefix/` are
`ad847dafe435e4b39fa377be768dcc9ff65499aec08a15a3dd327b2d5f4edb77`
for `szt-pilot/audit.json` and
`3508d2dbbde6f64975bfcae9e810b1b27619c4d9751f2281d2ad6da2cd8f49d0`
for `szt-extension/audit.json`.

## Recheck the remaining novel starts at 130 cells

The previous receipts leave 98 starts open. Three already have
earlier independently checked policies whose exact destinations
lie in the same 4,490-board target. Decode the other 95 and
verify that none is in the 302-board phase-zero slice. Rank
their actual root actions using 99 already checked policies.
Each trial starts with the unresolved draws and uses up to
12 million placement probes per draw.

The four-worker pass finds 44 new handoffs, excludes 35 in
both move orders and leaves 16 unresolved. The 44 policies
pass compiled Bend acceptance, independent replay of all 5,040
bag orders per start and the three certificate controls. They
contain 12,489 rows and reach 195 distinct destinations. The
capped-cohort reconciliation gives 1,303,279 exclusions, 150
certified handoffs and 16 unresolved in the 1,303,445-start
carrier after the fixed-prefix screen.

The retry and acceptance take 165.22 observed seconds and use
1,209,070,671 discovery probes and 304,202,498 reordered probes.
RSS was unmeasured in this retry. The receipts in
`artifacts/phase-zero-expanded-130-prefix/remaining-130/` are
`audit.json` (SHA-256
`6d937b0f5e4c69b352afc000df23ed2bd0415b46cfc584c633148503879a9cee`)
and `reconciled.json` (SHA-256
`5ab1bc2f212baca934c4ac2f7a41cd4cf455b101ce59e76507268609f34a693e`).

## Retry the 16 capped starts with distinct actions

The reconciled 130-cell search leaves 16 capped starts. Their
latest searches all answered T first. Twelve then capped on Z
and four capped on S. The next pass starts with that unresolved
draw and orders the root actions using the nearest of 143
verified originals. It allows 24 million probes and 55 seconds
per opening draw.

The worker groups rotation labels only when their complete
compiled shape records and column agree. Each move order
retains one representative of every group. With ten columns,
the admitted action counts for O, I, S, Z, T, L and J are
10, 20, 20, 20, 40, 40 and 40. The worker preflight compares
the full group sets in both orders. Bend2 proves the
representative rotation's full outcome equals the original
for any board, bag and column. The underlying equality
argument applies to any pair of identical shapes.

The four-worker retry runs after the 168-cell shell check.
It verifies five complete policies and excludes 11 starts
in both move orders. Compiled Bend acceptance, independent
all-order replay and the certificate corruption controls
pass for each new policy. The retry takes 32.92 observed
seconds for 223,005,469 discovery and 115,293,460 reordered
probes. No comparative speedup is inferred because the
move order and work limits both changed.
The input plan at
`artifacts/phase-zero-expanded-130-prefix/distinct-action-tail/plan.json`
has SHA-256
`443021f247c8fedb676fca9329bead9562d7f9f1129acec6641413d09c7b9bfb`.

The distinct-action retry completes the audited 130-cell
fixed-prefix carrier with 1,303,290 exclusions, 155
certified handoffs and no unresolved starts. The five
new originals are outside the 390-board target. Compiled
Bend acceptance and independent Game replay now verify
their five reflections across 25,200 orders. The missing
leaf, wrong bag and missing response controls pass.
The mirror receipt at
`artifacts/phase-two-distinct-tail-reflected/mirror-acceptance.json`
has SHA-256
`2a253953cba7217f3482ffc12dfc7fb677d0b73fdece3adbc92cb26826352f05`.
The reconciliation at
`artifacts/phase-zero-expanded-130-prefix/distinct-action-tail/reconciled.json`
has SHA-256
`04cc5f258b33bd9fa632d711184537b669dec121e111f53c2f9c00cb0147094e`.

## Freeze the 140-cell phase-zero inverse shell

The 168-cell phase-eight exclusion keeps the same 4,490
exact destinations for the route into the 126 phase-six
boards. Freeze those destinations at budget 168 for a
140-cell phase-zero start. The new shell reuses the 18
checked combined lower layers and checks the same 19
required masks for I then either L/J order. It reads
selected child ranges in place and can merge a root that
exceeds the in-memory row cap on disk.

The 140-cell inverse and root audit are queued after the
390-board recovery. This is inverse coverage preparation.
Forward strategy classification remains open. The preflight
at `artifacts/phase-zero-expanded-140-prefix/preflight.json`
has SHA-256
`36b100bfb44dd04ce056bcbcabdc4e5b49b288f23b9c67c3cbca68bcaf910790`.

### Audit the 140-cell child layers

The audit completes 982 inverse partitions across 17 layers.
The two five-draw high tiers contain 396,519 and 392,850
rows. Each combined lower-plus-high layer exceeds the
600,000-row lookup cap. Both six- and seven-draw layers
therefore lack usable children. The root carrier and all
forward classifications remain open. The checked tier bytes
can be reused with partitioned membership at the next stage.
The audit at
`artifacts/phase-zero-expanded-140-prefix/shell-upper/audit.json`
has SHA-256 `bad81ca1c5da343cca772da7fdbe2fccaf42846d025a094e9412dff66cb35c6b`.

### Prepare split membership for the 140-cell tail

The two checked child unions contain 610,379 and 611,572
rows. Keep the lower and high tiers in their bound files.
The producer builds the existing compact index from the
two files, with a maximum observed index backing of
23,677,908 bytes. The independent inverse checker queries
the two original packed indexes separately. Both lookup
paths accept sampled rows from both tiers and reject the
empty board. The backing count covers index arrays only.

Enumerate the selected child in ranges of at most 512
rows. Each range binds its exact bytes, the full alternate
draw input and the independently checked output. Merge
only checked partitions on disk. For the first-I root,
stream ranges from both the recovered six-draw tier and
the old lower-pressure tier. Preserve accepted ranges
across retries and split capped ranges. The two tail
layers and the forward screen remain open.

The frozen preflight at
`artifacts/phase-zero-expanded-140-prefix/split-upper-tail/plan.json`
has SHA-256 `31833d8b054947a47755a0325a855705788eae7b0113fa07a8cc37126eabf7a5`.
