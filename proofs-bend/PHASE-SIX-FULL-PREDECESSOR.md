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
The expanded target's predecessors through 158 cells are checked below.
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

## Verify four additional phase-eight starts

At 108 cells, the one-bag budget is 136 and admits 116 phase-six
destinations. The reverse pass checks the new occupancy layer in
120 partitions and reuses the lower checked upper layers. Of 425
possible starts after inverting I, the two-draw screen excludes
405. Forward search excludes 15 more and finds four new winners
alongside the one known winner at this tier. This classifies the
108-cell tier completely.

The four new policies each have 127 rows and pass compiled Bend
acceptance and separate Game replay of all 5,040 bag orders. Each
reaches one of two newly checked 106-cell phase-six boards. In the
following bag both endpoints have a checked handoff to the same
74-cell phase-four board. Its two checked continuations give four
guaranteed bags from each new phase-eight start.

The augmented catalog adds 86 programs and starts in total.
Independent rank checking streams 39,788,462 endpoint edges and
prunes the catalog to 605, 522, 381, 56 and zero boards. The closure
result applies to the 31,834 stored options. These four additions
change the phase-eight predecessor family, so the full-height
[321-board obstruction](PHASE-ZERO-HIGH-RETURN.md) remains scoped to
that earlier family.

## Compact action payloads

The 86 accepted tables each have exactly one row per nonempty bag
mask. For the 82 phase-six policies the selected action is constant
for each piece. For the four phase-eight policies the five O, I,
S, Z and T actions are constant and each L and J action depends
only on whether the other remains in the bag. Checking every table
row therefore gives a 610-byte action payload for the entire
cohort. This size excludes the start and destination addresses
and receipt metadata. Independent replay uses just the packed
actions and the exact start and end boards. All 433,440 orders
pass, and all 86 action mutations are rejected. The accepted
tables remain available.

The 108-cell reverse pass takes 209.02 seconds with peak RSS of
124.4 MiB per observed command. A sample during that pass observed
474 MiB summed RSS over the four workers. The catalog check takes
56.58 seconds with 33.3 MiB peak RSS per observed command. The 108-cell
delivery is indexed by `artifacts/phase-eight-shell-108/delivery.json`
at revision `c933f68d`, SHA-256
`c4c0bd72ba6eff2ca1e6ec23ff2036dd393bfb149a1f52c24356994119f58c05`.

## Verify 108 more phase-eight starts at 118 cells

At budget 146 all 126 phase-six targets are eligible. The next
occupancy layer checks 146 partitions, yielding 2,793 possible
starts after inverting I. The two-draw screen excludes 2,546.
Forward search excludes 134 and verifies 108 additional starts
alongside five known starts. Every new witness passes compiled
Bend and an independent replay of all 5,040 bag orders. The
118-cell tier has 113 winning starts in total and no unresolved
candidates.

All 112 new phase-eight policies from these two tiers reach one
of 28 checked phase-six boards. The next bag reaches the same
74-cell phase-four board from every one of the 28. This gives a
concrete renewal candidate. A three-bag policy from that fixed
board into the 112 would close a cycle through all five occupancy
phases. Guaranteed entry from empty would remain a separate check.

The four 108-cell additions alone cannot close this cycle. From
74 cells, two bags can leave at most 130 at phase zero. At budget
158, the independent inverse audit checks the 63 suffix masks
for those four targets and finds the six-piece layer after I
empty. The next section checks the wider 112-board union.

The full catalog now has 31,942 options. Independent rank
checking streams 39,788,596 endpoint edges and prunes to 713,
630, 489, 56 and zero. The 118-cell reverse pass takes 313.20
seconds at 143.5 MiB peak RSS per observed command. The maximum
observed command RSS in its forward pass is 229.8 MiB. The compact
replay, 118-cell results, latest closure check and four-target
return obstruction are indexed by
`artifacts/phase-eight-shell-118/delivery.json` at revision
`a4da848e`, SHA-256
`6bfa8c7e6792ccf5c09b4b4993f98185d726130cfd750d38ae6ab1fc9c885e52`.

## Exclude the 112-board cycle through the 74-cell board

Freeze the 112 new phase-eight destinations. Two bags from the
74-cell board leave at most 130 phase-zero cells, and the third
bag has an occupancy budget of 158. The conservative reverse
pass verifies 35 masks. The upper layer after I has 219 boards,
and its independently checked first-I preimage contains 3,399
phase-zero candidates. Any phase-zero board able to force the
third bag into these 112 must belong to that preimage.

A legal hard drop adds cells without removing old cells except
when it clears a full row. Each such clear deletes one row and
shifts all higher rows down equally across the ten columns, by
the Bend law `collapse_board_exact`. Thus the surviving original
rows remain in order at the bottom of any descendant, and the
corresponding rows still contain the original cells. A candidate
with area `a` after two bags allows at most `(130-a)/10` original
rows to be deleted. Some clears may instead delete rows added
above the source.

The row filter excludes every first-I preimage from the anchor.
Its dynamic program and an exhaustive enumeration of deleted
row subsets agree on all 176 candidates at 110 cells, 781 at
120 and 2,442 at 130. This excludes a guaranteed three-bag return
from the 74-cell board to the 112 under arbitrary legal placements.
An independent application of the row filter directly to the
third-bag endpoints leaves eight compatible destinations, so
the direct endpoint filter alone would not suffice.

The first exact reverse pass took 147.91 seconds at 155.0 MiB
peak RSS per observed command. Its first audit assumed one
destination per policy. The corrected audit checks every
destination against its accepted return to the same anchor.
The upper pass took 53.10 seconds at 136.0 MiB. A forward run
over all shortlisted phase-zero boards timed out. Its result
is unnecessary for the anchored exclusion, which uses the full
preimage. Evidence is indexed by
`artifacts/phase-zero-to-112-anchor/delivery.json`, SHA-256
`efe646d0b00fb21c5f4abe3418122f24aba98050668f142b8ca4f6e8e1419adc`.

## Exclude both anchors for the mixed 433-board target

Mix all 321 original phase-eight boards with the 112 additions.
Their checked two-bag continuations reach one of two fixed
phase-four boards. The policies for 417 starts reach the
74-cell anchor, and those for 16 reach the 54-cell anchor.

From the 74-cell board, at most 81 of these destinations satisfy
old-row inclusion after three bags. From the 54-cell board only
12 do. Apply the same necessary condition at every reverse-search
layer. At a board with `r` pieces remaining, the cell count plus
`4*r` starts at most at the anchor's cell count plus 84. The
difference in units of ten is the number of lines cleared so
far. Every state actually reached from the anchor passes the
filter with that deletion budget. By backward induction, the
filtered layers therefore retain every winning state reachable
from the anchor, even though the filter also allows some boards
that cannot be reached.

The column enumerator uses a bitset dynamic program for allowed
deletion counts. The independent row-grid checker enumerates
old-row subsets and tests the surviving prefix. Both complete
all 63 suffix masks at each anchor with zero unresolved layers.
For the 74-cell anchor the exact five-piece layer after I then L
is empty. For the 54-cell anchor the exact five-piece layer after
I then O is empty. Both fixed prefixes exclude a guaranteed
three-bag handoff from their respective anchors into the whole
mixed target. A separate audit also excludes all 433 horizontal
reflections as possible three-bag endpoints from either original
anchor. This uses row inclusion directly and needs no game
reflection assumption.

Thus the checked two-bag continuations from the 433 cannot serve
as the first two bags of a closed five-bag policy returning to
that family, even with arbitrary legal placements for the next
three bags. Other continuations, other families and guaranteed
safe entry from empty remain open.

Four workers run in each inverse pass. The 74- and 54-cell passes
take 130.27 and 4.49 seconds at 167.4 and 72.6 MiB peak RSS per
observed command, respectively. The first 74-cell launch stopped
when a local variable shadowed the checker's work counter. The
corrected run completed both independent enumerations. The local
evidence index is
`artifacts/phase-zero-anchor-433/delivery.json` at revision
`dca3d785`, SHA-256
`ca35efd20da6de11d3f572db408a3a027ba0b54ab38d2fe33ed71eeb434319e9`.

## Verify 573 more phase-eight starts at 128 cells

The 156-cell budget already admits every phase-six destination.
The reverse search checks 184 partitions in the new occupancy
layer and inverts the first I to obtain 10,126 possible starts.
Two-draw screens exclude 9,062. Forward searching the other
1,064 excludes 392 and verifies 573 new policies alongside 99
existing ones. The complete 128-cell tier has 672 winners and
zero unresolved starts. Every new witness passes compiled Bend
and complete replay of all 5,040 orders.

All 573 additions use checked phase-six boards that reach the
74-cell anchor in the next bag. The combined 1,006 phase-eight
policies therefore send 990 starts to the 74-cell board in two
bags and 16 to the 54-cell board. Independently streamed catalog
pruning checks 39,789,477 endpoint edges and leaves 1,286, 1,203,
1,062, 56 and zero boards from 32,515 options.

## Test both anchors against the expanded target

Old-row inclusion leaves 111 possible endpoints from the 74-cell
anchor and 18 from the 54-cell anchor. Independent inverse passes
check all 31 suffix masks for the prior adversarial prefixes.
The 54-cell anchor still has an empty layer after I then O.

The 74-cell anchor has 32 possible suffix boards after I then L.
Two independently checked inversions give 2,049 possible phase-zero
starts. L then I excludes 866 and further three-draw prefixes
exclude 1,170. A separate replay of all assigned obstructions
leaves exactly 13 candidates. The forward solver classifies nine
as losing for the target and four as winning. The four emitted
policies pass compiled Bend and all 5,040 orders each.

All four winners have 130 occupied cells. From the 74-cell anchor,
two bags reach that area only with zero clears and must pass a
phase-two board at 102 cells. At the corresponding 130-cell
budget, both inverse enumerators verify every suffix mask after
I and find an empty layer after I then O. Thus no preceding
phase-two board reachable from the anchor can guarantee a
handoff into the four. This excludes a three-bag return into the
full 1,006-board target from the 74-cell anchor.

An additional direct forward attempt from the 74-cell anchor
into the larger 13-board upper set reached its eight-million-call
cap. The four-board handoff exclusion supplies the result above.

The 128-cell reverse pass took 352.18 seconds at 157.6 MiB peak
RSS per observed command. Its forward pass peaked at 333.0 MiB
per observed command. Four workers ran at most concurrently.
The two anchor prefix passes took 83.51 and 3.38 seconds, and
the phase-two bridge check took 2.03 seconds. The local evidence
index is `artifacts/phase-eight-shell-128/delivery.json` at
revision `57f28017`, SHA-256
`0fedd75cad76dbd43e52f355012f71e05f404a84722cb5af9b21e6f3daba1601`.

## Verify 1,890 more phase-eight starts at 138 cells

The next occupancy layer checks 196 partitions at budget 166.
The independently checked first-I preimage contains 26,474
possible starts. The two-draw screen excludes 23,520.
Forward search resolves all 2,954 remaining starts, excluding
848 and finding 1,890 new policies alongside 216 known ones.
Every new policy passes compiled Bend and independent replay
of all 5,040 bag orders. This gives 2,106 winners at 138 cells
and 2,896 checked phase-eight starts through that tier.

All new starts use checked two-bag routes to the 74-cell anchor.
The updated catalog contains 34,405 options. The independent
checker streams 39,792,643 endpoint edges and retains 3,176,
3,093, 2,952, 56 and zero boards in successive rounds. This
classifies the stored options. The anchor handoffs into the
full 2,896-board target are checked below.

The forward pass writes each new witness immediately. Later
acceptance reads that witness directly and binds its digest to
the compiled Bend replay receipt. This keeps completed graphs
out of the forward worker's pending results. The largest observed
forward command peaks at 437.6 MiB for this larger tier. No
paired memory reduction measurement is claimed. The reverse
pass took 276.43 seconds at 172.2 MiB peak RSS, with at most
four Game workers running concurrently and aggregate RSS
unmeasured. The evidence is indexed by
`artifacts/phase-eight-shell-138/delivery.json`, SHA-256
`ab3ac3634911f1741e2d2cccdee4c3b53402b92be7c715e474b6e8132bde6525`.

## Recheck both anchors against all 2,896 destinations

Old-row inclusion leaves 236 compatible destinations from the
74-cell anchor. The 54-cell anchor still has the same 18
compatible destinations and an empty exact suffix layer after
I then O.

The first 74-cell pass checks 23 masks and hits a work cap on
one rank-two layer. Partitioning recovers the missing layers
in 68 independently checked partitions. At budget 158 the
complete five-piece layer after I then L contains 48 boards.
Two checked inversions give 3,760 possible phase-zero starts.
The L-then-I screen excludes 1,541 and three-draw prefixes
exclude another 2,199. An independent replay checks those
obstructions. Forward search then excludes 16 of the last
20 and emits four policies, each accepted by compiled Bend
and replayed over all 5,040 bag orders.

Their four exact starts are identical to the 128-cell result.
The earlier proof uses that entire four-board destination set
and excludes a guaranteed handoff from any reachable phase-two
board through 102 cells. It therefore also excludes the return
from the 74-cell anchor into this expanded family. Together
the two results rule out a five-bag cycle using the stored
two-bag continuations into these anchors.

The per-anchor first passes take 75.08 and 3.34 seconds, and
the partitioned recovery takes 49.59 seconds. Four Game
workers run at most concurrently. Evidence is indexed by
`artifacts/phase-zero-anchor-74-with-138/delivery.json`,
SHA-256
`817ca9991e70c17d18e08d0a0a13bf8fc50396e4c9af1091eb6a983d5875d235`.

## Verify 1,594 phase-eight starts at 148 cells

At budget 176 the reverse search checks 197 partitions in
the new occupancy layer. The independently verified preimage
under I contains 46,003 boards. A two-draw screen excludes
43,876. Exact forward search excludes 533 of the other 2,127
and verifies 1,594 policies. All 5,040 bag orders pass compiled
Bend checking and independent Game replay at every winning
start. No starts remain unresolved.

The complete phase-eight predecessor set for the frozen
126 phase-six boards now contains 4,490 boards through
148 cells. All new checked policies lead to the 74-cell
anchor in two bags. The 54-cell anchor has at most 138
cells after three bags, so the previous handoff obstruction
still covers its whole return target.

The augmented catalog checks 35,999 stored options and
prunes to 4,770, 4,687, 4,546, 56 and zero boards. This
classifies the stored options across all five bag-boundary
phases. The next section checks the 74-cell handoff into the
expanded target with arbitrary legal placements.

The reverse pass takes 102.39 seconds at 164.7 MiB peak RSS
per observed command. The largest observed forward command
peaks at 489.4 MiB. At most four Game workers run concurrently
and aggregate RSS is unmeasured. The local evidence index is
`artifacts/phase-eight-shell-148/delivery.json`, SHA-256
`59315640310bb893532ff9aa39b3e0bcbcc9a37ac14824506ba25a810a86b62d`.

## Exclude renewal through either anchor at its full return bound

The 74-cell anchor has 554 row-compatible destinations in the
4,490-board family. The raw inverse hits a cap on a rank-two
layer. Recover all 31 masks for the suffix after I then L
with 98 independently checked partitions. Its exact five-piece
layer contains 69 boards. Two inversions give 4,381 possible
phase-zero starts. The L-then-I and three-draw screens exclude
1,723 and 2,610 boards respectively, with independent replay
checking every assigned obstruction. Forward search classifies
44 of the last 48 as losses and emits four winning policies.
Their exact starts still equal the previous four. The prior
empty phase-two suffix into that set at the 102-cell bound
therefore excludes the return from this anchor.

At 158 cells the reverse pass checks 197 partitions. Its
first-I preimage contains 24,128 possible starts, all excluded
by verified two-draw screens. The 4,490-board family is now
the exact predecessor set of the 126 phase-six boards through
158 occupied cells. Three bags add at most 84 cells, so the
54- and 74-cell anchors cannot exceed 138 and 158 respectively.
The exclusion therefore covers every phase-eight destination
either anchor could reach in three bags that can guarantee
its next bag into the 126.

The 158-cell pass takes 22.23 seconds at 146.8 MiB peak RSS per
observed command. Its evidence and the 148-cell anchor replay
are indexed by `artifacts/phase-eight-shell-158/delivery.json`,
SHA-256
`bdfd8771252a620c30cc80eb43ad32ec376638b4011721ce4696b68f804ea2b9`.

## Exclude closure with phase four in the original 45-board set

A policy that avoids both anchors must send its phase-six
states into the other 43 phase-four boards. At budget 174,
the two inverse enumerators verify all 15 nonempty submasks
of O, S, Z and T and find 400 winning boards for that suffix.
For each of the 126 phase-six starts, a counterstrategy draws
only I, J and L until that prefix is exhausted. It can choose
their order based on the preceding placements. Every legal
placement sequence under this counterstrategy loses or misses
the exact suffix layer.

An independent streamed checker replays all 126 refutation
graphs, covering 1,922,016 rows and 2,626,520 placement attempts.
Each of four shards rejects three controls that remove a legal
move, admit a terminal board in the suffix layer, or challenge
with a piece outside the prefix.

In any nonempty bag-closed family with even occupied-cell count,
successive bags visit every even phase. If its phase-four
slice lies in the 45, its phase-six slice lies in the exact
126-board predecessor set. Its phase-eight slice must then
lie in the predecessor of those 126. Neither anchor can be in
such a family, since each would need a guaranteed three-bag
return to that phase-eight slice. Removing both anchors leaves
the 43, which no board in the full phase-six slice can reach
with a guaranteed bag. This contradiction allows arbitrary
legal placements at all five phases.

Thus any strategy that plays forever from empty needs to visit
a phase-four board outside the original 45 on some legal draw
history. Guaranteed entry to another closed family and infinite
play remain open.

The 15-layer reverse pass takes 17.52 seconds at 90.3 MiB peak RSS
per observed command. The largest replay worker peaks at
154.9 MiB. The four-worker evidence is indexed by
`artifacts/phase-six-to-other-43/delivery.json`, SHA-256
`aac77e36d380bdcb41ba120c22329bc05f6089168161e441856b7426f3da13da`.

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
excludes the same four phase-zero starts as a full-height
phase-two target and checks the first range for alternative
phase-zero returns into the 4,490-board family.

## Measure two bounded lookup layouts

A packed column index fits ten twenty-bit columns in 25
bytes per board. On 315 checked tables with 725,630 rows,
the comparison tests every stored board and times 2,488,420
sampled membership probes per trial. Both layouts match an
independent exact membership check. Median backing storage
including hash slots falls from 37,486,048 to 26,601,598
bytes. Median post-collection process RSS rises from 216.8
to 225.6 MiB, while median probe time is 179.2 and 175.2
milliseconds respectively.

A separate four-worker A–B–B–A run replaces string-keyed
search memoization with a 65,536-entry typed table. Its
6,422,528 backing bytes store exact eleven-word states,
verdicts and generation stamps. A 192-root sample matches
all 149 winning witnesses and 43 refutations byte for byte
across the four trials, with 14,937,576 placement calls
each. Median wall time moves from 5.159 to 5.041 seconds
and median maximum command RSS from 302.7 to 314.4 MiB.
The launcher initially stopped on a malformed string literal.
The corrected run completed all four trials.

The forward search retains its existing layouts because
neither candidate reduced observed process RSS. Evidence
is indexed by `artifacts/phase-eight-memo/delivery.json`,
SHA-256
`2fc5ae73874fcb6dc50f2fee02203ced892d9eb655589338aad71b771588e857`.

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

## Extend the phase-eight search to 168 cells

A phase-zero start with 140 occupied cells can end its
next bag with 168. The earlier predecessor census covers
the same 126 phase-six destinations through 158 cells and
leaves this higher tier open. Freeze the 168-cell shell at
budget 196 for a four-worker check.

The seed preflight binds all 126 packed destinations and
the 63 audited lower-shell records. The lower run has 62
combined layers. The T/L/J mask has an empty high layer
and lacks a combined lower layer, so the new inverse
pass omits that unavailable constraint conservatively.
It can still exclude a state using a required draw whose
checked upper set is empty.

The next pass enumerates and independently verifies the
new shell, then checks the first-I carrier. The two-draw
screen replays each exclusion with reordered placements.
Any survivors proceed to bounded full-bag search and
independent acceptance. The 168-cell job runs after the
first 390-board phase-two test.

Both enumerators agree across 197 high-shell partitions.
The first-I carrier has 3,683 possible boards. Both move
orders exclude every candidate using a legal two-draw
prefix ending in I. The passes make 376,846 and 376,800
placement probes respectively. No additional phase-eight
start at 168 cells can guarantee a next-bag handoff into
the 126-state target.

The 4,490 checked phase-eight boards therefore remain the
complete predecessor set through 168 occupied cells for
those destinations. A 140-cell phase-zero start that takes
this phase-six route must enter the same family in its
next bag. Other phase-six targets and larger pressures
remain open. The audited result at
`artifacts/phase-eight-shell-168/search-audit.json` has
SHA-256 `83810a7e9dd3f8532b920b9d3d86ee62a2e059e938afe27865d2cdbc64f9bbbe`.

The preflight under `artifacts/phase-eight-shell-168/preflight.json`
has SHA-256
`2c38b533e01e9a13f60524f8bd9bbfd396d57295b330ae1eb0b096bcabcfefe5`.
