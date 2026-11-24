# Proof status and next obligations

## Exact target

For the canonical Rust 20x10 hard-drop engine, construct an online strategy
which, starting empty, never loses for **every** ordering of every seven-piece
bag. For each state in its invariant set and **every** permitted current piece,
choose a legal rotation/column **before any future draw is known**, such that
the complete successor (board plus bag state) remains in the set. Prove initial
membership, or guaranteed finite safe entry for every permitted draw sequence.

A finite online lookup format and certificate checker are supplied, with
conditional closure and finite-prefix safety theorems. No nonempty accepting
closed-set witness, initial membership certificate or achieved survival milestone
is supplied.

## Current claims

[PHASE-TWO-READMISSION.md](PHASE-TWO-READMISSION.md) checks
two complete phase-zero exits and lifts six phase-two
starts through two pruning rounds. The 12,739-option menu
has empty closure after three rounds. Universal entry and
infinite play remain open.

[PHASE-FOUR-PRUNING.md](PHASE-FOUR-PRUNING.md) excludes
guaranteed entry into the seven second-round boards at
any positive bag boundary. It also excludes closure for
every nonempty subset of the 49 first-round boards, even
with arbitrary legal placements. The full-capacity
singleton handoff further shows that a reachable closed
family needs phase-two and phase-four boards outside the
current catalog. Finding them and guaranteeing entry
remain open.

[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md) checks
both orientations of the menu and rules out closure
within its 69 first-round survivors even with arbitrary
legal placements. A reachable closed family needs
phase-two and phase-four boards beyond the 18 and 20
respective boards in those slices. Two adjacent phase
checks also exclude guaranteed positive-time return
from empty into the nine phase-zero targets.

[COMPACT-PHASE-ZERO-EXPANSION.md](COMPACT-PHASE-ZERO-EXPANSION.md)
widens the positive-time return exclusion to 15 phase-zero
boards. It verifies two new I-first suffixes, with no new
I-first starts in the audited fourth-bag frontier.

[REACHED-PHASE-TWO-EXPANSION.md](REACHED-PHASE-TWO-EXPANSION.md)
widens the phase-two entry exclusion to 22 boards. Five
full fourth-bag policies add checked fifth-bag continuation
on selected first draws. Guaranteed entry and closure
remain open.

[REACHED-PHASE-TWO-SIXTH.md](REACHED-PHASE-TWO-SIXTH.md) checks
585 new sixth-bag starts. The two reached phase-two boards
survive the first pruning round, and the same seven survive
the second. The expanded catalog has empty closure.

[REACHED-PHASE-ZERO-SEVENTH.md](REACHED-PHASE-ZERO-SEVENTH.md)
checks 371 new seventh-bag policies. One phase-zero board
joins the first-round survivors. The phase-six I-first
obstruction excludes closure within that 52-board set
even with arbitrary placements.

[SEVENTH-PHASE-ZERO-RETURN.md](SEVENTH-PHASE-ZERO-RETURN.md)
extends the positive-time return exclusion to 17 phase-zero
boards, including the reached seventh-bag board and its mirror.

[REFLECTED-PHASE-ZERO-SEVENTH.md](REFLECTED-PHASE-ZERO-SEVENTH.md)
checks seventh-bag continuation for the mirrored phase-zero
board. The 53 first-round survivors still contain no closed
family even with arbitrary legal moves.

[FIVE-PHASE-AVOIDANCE.md](FIVE-PHASE-AVOIDANCE.md) rules out
guaranteed positive-time entry from empty to an 81-board
target containing all 53 current first-round survivors.
Three alternative first-bag histories have checked suffixes
on a designated second-bag first draw. A safe family and
guaranteed entry remain open.

[ALTERNATE-O-OPENING.md](ALTERNATE-O-OPENING.md) checks all
two-bag order pairs and a new Z-first route through bag four.
The revised O branch has lower third-bag coverage on the
same comparison set. The expanded menu still has empty
closure and its 54 survivors lie within the avoided 81.

[PHASE-SIX-EXPANSION.md](PHASE-SIX-EXPANSION.md) widens the
positive-time avoidance target to 85 boards. A two-order
opening repair improves checked third-bag coverage and
extends a designated route through bag four. The expanded
catalog still has empty closure.

[ONE-CLEAR-OPENING.md](ONE-CLEAR-OPENING.md) classifies the
102 one-clear candidates and checks an alternate route through
bag four. The updated menu has empty closure and all 55
first-round survivors are within the avoided 85.

[ONE-CLEAR-FIFTH.md](ONE-CLEAR-FIFTH.md) checks a fifth bag
after all 509 fourth-bag outcomes at one reached start. The
expanded avoidance target has 87 boards and includes all
56 first-round survivors. Safe closure remains open.

[REFLECTED-ONE-CLEAR-FIFTH.md](REFLECTED-ONE-CLEAR-FIFTH.md)
checks all 509 mirrored destinations and admits 464 new
fifth-bag programs. All 57 first-round survivors are
inside the 87-board avoidance target.

[ONE-CLEAR-SIXTH.md](ONE-CLEAR-SIXTH.md) checks all fifth- and
sixth-bag orders after 2,983,680 reached four-bag prefixes.
The expanded catalog still has empty closure. The selected
phase-two root is outside the previous avoidance target.

[ONE-CLEAR-SIXTH-INGRESS.md](ONE-CLEAR-SIXTH-INGRESS.md)
extends the avoidance target to 89 boards and includes all
58 first-round survivors. Two checked O-first replacements
improve the audited opening. The direct continuation covers
every fifth- and sixth-bag order on its selected branch.
Closure and guaranteed entry remain open.

[PHASE-FOUR-ESCAPE.md](PHASE-FOUR-ESCAPE.md) checks all fourth-
and fifth-bag orders after 781,315 reached three-bag prefixes.
The new phase-four board survives one catalog round. The
widened 91-board avoidance target includes all 59 survivors.
The expanded catalog still has empty closure.

[PHASE-ZERO-ESCAPE.md](PHASE-ZERO-ESCAPE.md) widens avoidance
to 95 boards. O-first blocks all 348 reached phase-two boards
from forcing the widened phase-zero target. A weighted tally
confirms finite sixth-bag continuation on a subset of the
verified fifth-bag prefixes. Safe closure and guaranteed entry
remain open.

[PHASE-TWO-ESCAPE.md](PHASE-TWO-ESCAPE.md) checks all fifth-
and sixth-bag orders after 11,719,725 reached four-bag prefixes.
The wider 97-board avoidance target contains all 60 first-round
survivors. The expanded catalog still has empty closure. The
audit identifies two phase-zero boards whose promotion would
advance six phase-two starts to the second pruning round.

[PHASE-ZERO-PROMOTION.md](PHASE-ZERO-PROMOTION.md) verifies all
1,244 continuation obligations for the two folded policies.
Six new phase-two starts survive the second round. The third
round removes all starts, and the existing 97-board avoidance
target still contains every first-round survivor.

[PHASE-EIGHT-ESCAPE.md](PHASE-EIGHT-ESCAPE.md) checks every
seventh- and eighth-bag order after 7,596,705,916,800 reached
six-bag prefixes on two selected branches. Both phase-eight
starts survive one pruning round and the expanded catalog has
empty closure. The 101-board avoidance target contains all 64
first-round survivors.

[PHASE-SIX-ESCAPE.md](PHASE-SIX-ESCAPE.md) verifies 828 new
continuations and records 170 unresolved leaves in two repaired
eighth-bag policies. The pruning ranks retain the same 64 and
thirteen starts before empty closure. The phase-six ingress
obstruction extends avoidance to 105 boards.

[WIDE-BOUNDARY.md](WIDE-BOUNDARY.md) verifies ninth-bag
policies for all 170 unresolved starts from the two repaired
frontiers. Four reached tall boards have checked height-eight
returns. The mixed-width closure checker retains 66 and thirteen
starts before empty closure. Guaranteed entry and safe closure
remain open.

[POLICY-UNION.md](POLICY-UNION.md) verifies 83 new continuations
and completes the sixth-to-seventh-bag handoff for one reached
phase-zero start. The new first-round survivor lies outside
the previous 105-board avoidance target. The new inverse audit
finds the same twelve phase-two winners and extends avoidance
to all 106 boards in the widened target. The expanded catalog
still has empty closure. Entry into a safe set remains open.

[AVOIDANCE-ESCAPE.md](AVOIDANCE-ESCAPE.md) verifies 276 new
continuations and a complete eighth bag on one branch from empty.
Both repaired starts lie outside the former 106-board avoidance target.
The full-height I-first audit expands avoidance to 108 boards, covering
all 69 first-round survivors. The catalog still prunes to empty. Safe
closure and universal entry remain open.

[PHASE-SIX-BOTTLENECK.md](PHASE-SIX-BOTTLENECK.md) verifies 197
new ninth-bag continuations. The reached phase-six start survives the
first pruning round. Exact inverse enumeration extends the phase-six
avoidance slice to 13 boards and the full target to 109 boards. I-first
blocks a phase-eight handoff into all seven current two-bag phase-six
starts. Safe closure and universal entry remain open.

[SHARED-PHASE-SIX.md](SHARED-PHASE-SIX.md) checks 417 ninth-bag
continuations and adds two reached phase-six survivors outside the 109-board
avoidance target. The expanded catalog has empty closure. Guaranteed
entry remains open.

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) checks exact
whole-bag ingress to the widened phase-six slice. The two winners have
three checked bags each. They have no incoming option in the prior catalog
and cannot be reached in one bag from the audited fifth-bag frontier.
The combined inverse checks extend avoidance to 113 boards. The reached
frontier screen excludes entry from the audited tenth-bag boards. Two
zero-clear paths from the audited ninth-bag frontier reach the winners
after bag eleven on particular histories from empty. The catalog still
has empty closure. Guaranteed entry for arbitrary draws remains open.

[REACHED-PHASE-FOUR-ADVANCE.md](REACHED-PHASE-FOUR-ADVANCE.md) verifies
248 new continuations and two reached two-bag phase-four starts. Both
winners have four-bag coverage on 50,400 of their two-bag prefixes. The
inverse check extends avoidance to 115 boards. From the two reached
phase-six parents, I among the first two draws blocks a guaranteed
return to the wider phase-four slice. Safe closure remains open.

[I-FIRST-PHASE-FOUR.md](I-FIRST-PHASE-FOUR.md) verifies 663 more
continuations and adds two two-bag phase-four targets. Each reached winner
has four-bag coverage after 178,920 two-bag prefixes with I opening the
second bag. The 28-board phase-four inverse check extends avoidance to
117 boards. Neither reached phase-six parent can guarantee entry into
that slice after I and another opening piece. The catalog has empty closure.

[COMPACT-IO.md](COMPACT-IO.md) checks all 9,496 pending phase-two
continuations with four batched workers. The selected reached parent
now guarantees two bags after every one of the 120 I-then-O orders.
The whole graft reaches phase-four boards with two further checked bags
on 1,190 of 5,040 orders. The 31,327-policy catalog prunes to 98, 15 and
zero boards. Guaranteed entry from empty and a nonempty closed policy
remain open.

[RANK-FOUR-FRONTIER.md](RANK-FOUR-FRONTIER.md) rules out closure
within the previous 98 survivors under arbitrary legal placements.
It verifies 44 phase-six starts outside that set with three checked
bags, and rules out a one-bag bridge to their 96-cell slice from
the two reached phase-eight winners. No closed policy survives
the revised catalog of 31,371 options.

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
resolves all 82 remaining phase-six candidates as wins. Exactly
126 phase-six boards force a full bag into the 45 phase-four
targets. The fixed I obstruction rules out a guaranteed handoff
to the expanded family from every phase-eight board through 88
cells. The verified upper-layer and two-draw checks extend this
exclusion through 98 cells. The complete 108- and 118-cell tiers
add 112 phase-eight starts with four checked bags. All 112 can
force a return to the same 74-cell phase-four board in two bags.
An exact first-I upper preimage and old-row inclusion rule out the
three-bag return from that board into the 112. The expanded catalog
has empty closure across its 31,942 stored options, and the direct
full-height predecessor search hit its caps.

The mixed 433-board family also fails renewal through either of
its two checked phase-four anchors. Exact reverse layers with
old-row inclusion give a fixed adversarial prefix at each anchor.
Adding reflections of the 433 gives no reachable three-bag
destinations from either original anchor.
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

The finished 128-cell tier adds 573 phase-eight policies.
The 54-cell anchor still fails the expanded 1,006-board target
after I then O. The 74-cell anchor has four qualifying phase-zero
starts, and its phase-two handoff into all four fails at the
complete 102-cell bound. Closure across 32,515 stored options
is empty. [PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

The 138-cell tier adds 1,890 policies and raises the checked
phase-eight family to 2,896 boards. Every new stored policy leads
through phase six to the 74-cell anchor. Closure across 34,405
stored options is empty. The 54-cell prefix still obstructs
the wider family. The 74-cell anchor's exact four phase-zero
starts also remain unchanged, so the checked 102-cell
phase-two obstruction still applies. Other strategies and
guaranteed safe entry from empty remain open.
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

The 148-cell tier adds 1,594 verified policies. The complete
phase-eight predecessor set through this tier has 4,490 starts.
Closure across 35,999 stored options is empty. The 54-cell
anchor's obstruction remains complete by cell conservation.
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

The 158-cell tier yields no new qualifying phase-eight boards,
completing the two anchors' full return range. The other 43
phase-four boards are unreachable by a guaranteed bag from
every one of their enclosing target's 126 phase-six predecessors.
Thus no even-state bag-closed family can keep its phase-four
slice within the original 45, with arbitrary placements allowed.
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
excludes a guaranteed one-bag handoff into the four 130-cell
return starts from every normalized phase-two board. It also
rules out phase-zero starts through 110 cells for the expanded
4,490-board phase-eight target. A closure restricted to that
phase-eight family and the cataloged phase-four boards needs
at least one of 455 phase-four boards outside the original 45,
after checking retained rows and same-column hard-drop
obstructions and excluding starts through 54 cells. The
120-cell phase-zero tier is the next open handoff. It is
required by any return from a 64-cell phase-four start. If
the phase-six slice is also restricted to the 126 known
predecessors, only 258 cataloged phase-four targets remain
geometrically eligible, including 242 outside the original
45. Exact next-bag reachability of this reduced target
remains open. A disk merge independently binds five
oversized rank-two carriers for the 120-cell search to
their verified partitions. The O/S/Z suffix after the
third bag's I/T/L/J prefix excludes 23 more 64-cell
starts, including 19 outside the original 45. The zero-clear
checkerboard count then excludes two more, both outside
the 45. The O/S/Z/T suffix after I/L/J excludes eight
more by row retention and four more by zero-clear parity.
Unfolding the cleared rows and placing the three late
tetromino footprints excludes three more starts. This
leaves 37 starts at 64 cells. The 120-cell upper carrier
then excludes 36 by no-clear retention. The last cannot
guarantee two bags into its eleven possible destinations.
This excludes all cataloged starts through 64 cells for
this return and leaves 392 outside the 45 in the broader
catalog. Restricting the phase-six slice to the 126 gives
191 total targets, including 188 outside the 45. The
global 120-cell tier has one handoff with 5,040 checked bag
orders after the three-draw replay excludes 71 more boards.
The five known phase-zero handoffs have no guaranteed
one-bag predecessor in the full-height phase-two domain.
Any closure through this expanded phase-eight target
needs a different phase-zero handoff. A 74-cell
phase-four start must finish the first bag without a clear
on every legal history and permit a second-bag continuation
to a novel 130-cell start without clearing. The verified
three-piece suffixes exclude 58 of the 221 candidates at
74 cells. An O/S/Z/T suffix screen and clear-aware
footprint check exclude 65 more, leaving 98. Intersecting
the recovered carrier with these starts and checking the
two-bag footprint excludes 81 more, leaving 17 at 74 cells.
Two-direction reachability excludes another 321 source-destination
pairs. Compiled Bend replays concrete two-bag paths for 1,464 pairs.
The scoped all-order final-bag search excludes 2,306 of their
2,316 possible destinations. Only three of the 17 sources still have
possible novel handoffs, with ten destinations open at the work cap.
The two-bag mixed draw test excludes all three remaining sources.
This excludes cataloged starts through 74 cells for the three-bag
return to the 4,490 target boards. The scoped 140-cell reverse
upper and the two-bag footprint check exclude the 42 starts
whose 130-cell branch was already excluded. The final-bag
search and the 140-cell reachability screen exclude 13 more.
Deeper final-bag checks and the two-bag mixed draw test
exclude 11 of those 12 starts. At 94 cells, the scoped
final-bag checks and reverse upper sets exclude 105 of 107
starts. The 150-cell branch is excluded for this scope.
A second-bag counterstrategy built from the exact five-handoff
winning layers excludes the last 84-cell start and one of
the two remaining 94-cell starts. The last start's fixed I/L
prefix has an exact 52-state suffix layer for the union of
known and possible novel handoffs. Source geometry excludes
all 52. The guaranteed three-bag return to the 4,490 is
excluded on the entire 2,776-board catalog. A full-bag
pilot and a disjoint batch now exclude 8,269 distinct
130-cell fixed-prefix survivors from entry to the 4,490,
including the ten previously open destinations from the
74-cell route. The three-draw adaptive pilot alone retained
all 522 of its test boards. The completed global prefix replay
covers all 3,102,525 boards in the upper carrier and excludes
1,799,080. The four-worker full-bag sweep covers all
1,303,445 surviving starts. Its final reconciliation excludes
1,303,185 of them, identifies four previously certified
policies, and leaves 256 open. The bounded retries account
for 44 of those exclusions. A closed policy in a broader
family and guaranteed entry from empty remain open.

The latest [reflected-catalog check](SYMMETRIC-CATALOG.md)
adds both orientations of all 35,999 stored options. The result
has the same surviving reflection classes at each pruning round
and an empty fixed point. A separate exact inverse check permits
arbitrary placements and either orientation of the 4,490
phase-eight targets. It excludes a guaranteed one-bag ingress
from every normalized phase-zero start through 100 cells.
At 100 cells, 902 starts can handle both I/O opening orders
and the remaining five-piece suffix. The full-bag handoff
fails on I first for every one of those starts. The reflected
110-cell check joins lower- and higher-pressure six-piece layers
and excludes all 17,256 candidates in both move orders.
A reflection pack stores 884,551 representatives of 1,769,102
checked seed and suffix states. The exact packed lookup passes
a complete membership audit and matches four controlled
forward-search trials over 1,024 roots. At 120 cells, the
reflection-aware first inverse rank uses 13 partitions where
the physical run uses 25 and reproduces all five masks.
Higher ranks and the 120-cell handoff remain open. Five
mirrored handoff policies pass compiled
Bend acceptance and all-order replay. An independent full-height
phase-two check excludes a guaranteed one-bag ingress to the
ten original and mirrored handoffs together. It checks all
22,669 fixed-prefix candidates and leaves zero open in that
target scope.

[COMPACT-ACTIONS.md](COMPACT-ACTIONS.md) validates all 86 compact
plans directly in compiled Bend using the full-state endpoint.
The folded check verifies every available-piece edge and also
accepts 495 more compressed phase-eight policies. A general
Bend theorem about the compact checkers remains open.

[PHASE-EIGHT-FOUR-BAG.md](PHASE-EIGHT-FOUR-BAG.md) checks exactly
321 full-height online predecessors of the 44 phase-six starts.
Each guarantees four bags. The revised catalog prunes to
463, 380, 321 and zero. A return to the new phase-eight group
needs a phase-zero board with at least 80 occupied cells, while
the best stored four-bag chain guarantees only 20. Guaranteed
entry from empty and unrestricted closure remain open.

[PHASE-ZERO-RENEWAL.md](PHASE-ZERO-RENEWAL.md) excludes renewal to
the 321 phase-eight boards through the 45 phase-four boards under
arbitrary legal placements. The complete 130-cell upper check
has no overlap with the stored four-bag endpoints. A wider
phase-four target has 183 cataloged candidates requiring
additional checks. The unrestricted phase-zero search remains
unresolved.

[PHASE-FOUR-WIDE-RENEWAL.md](PHASE-FOUR-WIDE-RENEWAL.md) checks a
fixed I, J, L prefix that rules out the 183 remaining cataloged
phase-four targets from each of the 44 phase-six starts. Combined
with the renewal bound, this excludes a closed family restricted
to the 321 phase-eight starts, the 44 phase-six starts and the
cataloged phase-four boards. The unrestricted goal remains open.

[PHASE-ZERO-FIVE-BAG.md](PHASE-ZERO-FIVE-BAG.md) classifies the
complete phase-zero range through 130 cells and verifies 12
five-bag starts. Exact phase-two checks rule out a guaranteed
handoff into them from every board through 122 cells. Renewal
from phase four through these 130-cell starts therefore
requires a phase-four board larger than 94 cells.

[PHASE-ZERO-RETURN-TIERS.md](PHASE-ZERO-RETURN-TIERS.md) rules out
entry to the 12 original five-bag boards from any normalized
phase-two start. It classifies the 140-cell tier and verifies 44
more five-bag starts. The mixed 56-board target cannot be reached
with a guaranteed handoff from phase-two boards through 122 cells.

[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md) rules out all
phase-zero starts above 140 cells. It excludes a guaranteed handoff
into the complete union of 56 predecessors from every phase-two
board at full height. This rules out guaranteed entry from empty
at any bag horizon into the current 321 phase-eight boards and
closure with a phase-eight slice contained in that family. The
unrestricted survival goal remains open.

[BAG-CLOSURE-RANKS.md](BAG-CLOSURE-RANKS.md) independently
checks the latest policy menu's pruning ranks using a disk
index and a streaming catalog. The input still requires
checked Game receipts for the option endpoints.

[I-FIRST-FIFTH.md](I-FIRST-FIFTH.md) verifies every fourth-
and fifth-bag order after 310,380 reached I-first prefixes.
The enlarged 18-board target still has a full-capacity
I-first obstruction, and the 11,421-option menu has empty
closure. Universal entry and infinite play remain open.

[WIDER-I-RESPONSE.md](WIDER-I-RESPONSE.md) widens the
I-first response and verifies every third- and fourth-bag
order after 5,345 two-bag prefixes. The 10,705-option menu
has empty closure after three rounds. Guaranteed entry
and safe closure remain open.

[THIRTY-THREE-TARGET.md](THIRTY-THREE-TARGET.md) excludes
guaranteed entry to the 33 first-round boards from empty
at any positive bag boundary. It also rules out every
nonempty subset as a closed family at bag boundaries.
Larger safe targets remain open.

[PHASE-ZERO-EXITS.md](PHASE-ZERO-EXITS.md) verifies a complete
seventh-bag handoff at one reached phase-zero board and
partial coverage at another. The 10,440-option menu has
empty closure after three rounds. Guaranteed entry and
infinite play remain open.

[SIXTH-BAG-HANDOFF.md](SIXTH-BAG-HANDOFF.md) checks every
order of bags four through six after 54,782 three-bag
prefixes. The 9,805-option menu retains one start after
two rounds and has empty closure after the third. Universal
entry and infinite play remain open.

[UPSTREAM-EIGHT.md](UPSTREAM-EIGHT.md) widens the phase-four
target to 17 checked starts. Five are reached on the same
third-bag frontier, giving 4,217,935,680,000 five-bag orders.
A full-capacity I-first upper bound excludes guaranteed
entry into the 17 boards at any bag horizon. A shared
opening policy also verifies conditional S- and Z-first
routes through bag five. Larger targets and safe closure
remain open.

[REACHED-I-FIRST.md](REACHED-I-FIRST.md) finds eight exact
phase-four winners for the 36-board phase-two target
within budget 52, covering up to 24 occupied cells. The two
reached winners use 19 target
boards and cover every fourth- and fifth-bag order after
115,013 three-bag prefixes, giving 2,921,514,220,800 checked
five-bag orders. Universal entry and safe renewal remain open.

[MIRRORED-PHASE-TWO.md](MIRRORED-PHASE-TWO.md) checks twelve
phase-two returns to four phase-zero boards. Widening to
twenty-two cells leaves the same exact predecessor set. An I
first draw rules out a one-bag entry to the twelve boards from
the entire audited third-bag frontier. The reached Z-first
branch still gives conditional entry. Safe closure remains open.

[SIX-PHASE-TWO-RETURNS.md](SIX-PHASE-TWO-RETURNS.md) verifies all
six possible phase-two starts and their common two-board target.
It excludes full one-bag entry from the audited phase-four
domain and verifies one reached S-first continuation. Safe
closure and universal entry remain open.

[LOW-BOUNDARY-RETURN.md](LOW-BOUNDARY-RETURN.md) excludes every
nonempty closed subset of the recorded 1,339-board height-two
family. The phase-two upper layer has six boards, all above
the family height bound. Larger exact targets, other low
targets and longer renewals remain open.

[NINE-BOARD-RETURN.md](NINE-BOARD-RETURN.md) checks 635 exact
mask layers. No policy forces a one-bag return to the nine
starts retained during closure pruning. Larger safe sets and
longer renewals remain open.

[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) supplies checked
two-bag continuations from one reached phase-four and one reached
phase-six start. The expanded 8,077-option menu retains 14
starts after one pruning round and has empty closure. Exact
inverse enumeration at full board capacity gives an I-first
obstruction at every phase. Repeating it rules out guaranteed
entry to the 14 boards at any positive bag boundary from
empty and guaranteed return to them at any horizon. Larger
families and infinite play remain open.

[SHARED-THIRD.md](SHARED-THIRD.md) verifies complete second-
and third-bag continuation after 751 first-bag orders.
Two additional handoffs and a coverage-preserving tail search
raise checked third-bag coverage to 6,026,812 pairs. The linked
report records the exact frontier digest and validation scope.
Universal third-bag coverage, safe entry and closure remain open.

[COMPACT-OPENING.md](COMPACT-OPENING.md) checks a 644-board first
boundary from actual init, preserves all two-bag orders and
checks third-bag continuations for 3,253,310 prefixes. Universal
third-bag coverage and safe closure remain open.

[COMPLETE-THIRD.md](COMPLETE-THIRD.md) checks a full third-bag
continuation for every second-bag order at one reached first-bag
boundary. The revised policy has checked third-bag continuations
for 2,916,995 ordered pairs. The expanded menu has no closed
subset. Universal third-bag coverage and safe entry remain open.

[COMPACT-PHASE-ZERO.md](COMPACT-PHASE-ZERO.md) verifies every
fifth- and sixth-bag order from one reached fourth-bag root.
The covered prefix and complete handoff account for
33,253,598,209,305,600 six-bag orders from empty. The expanded
4,372-option menu has empty closure. The new sixth-to-seventh-bag
handoff has checked continuations at all 351 leaves. Exact replay
and 25 new eighth-bag programs extend finite coverage. The final
4,734-option menu has empty closure. Universal coverage remains open.

[PHASE-ZERO-TARGET.md](PHASE-ZERO-TARGET.md) verifies that neither
two- nor twelve-cell starts can guarantee one-bag return to the 53
checked phase-zero boards. The 62 new full fifth-bag programs
increase finite coverage. Safe closure and guaranteed entry remain open.

[EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md) checks the complete empty
return layers. None of the six-piece or seven-piece states can force
an empty finish. The bag phase cycle requires a reachable closed
family to contain a nonempty phase-zero board with at least ten
occupied cells. Height-one families are excluded.

[FIVE-PHASE-RETURN.md](FIVE-PHASE-RETURN.md) verifies 2,500,013,243,586
covered five-bag orders ending at exhausted empty. The selected 3,763
program options have empty closure. Universal entry into a safe
family remains open.

[WEIGHTED-FOURTH.md](WEIGHTED-FOURTH.md) verifies fourth-bag continuation
for 920,328,548 of the 11,709,815,040 covered three-bag orders. Universal
third-bag continuation, safe closure and guaranteed entry remain open.

[WEIGHTED-THIRD.md](WEIGHTED-THIRD.md) preserves all 25,401,600 ordered
pairs and checks full third-bag continuation for 2,323,376 of them.
Full third-bag coverage, safe closure and guaranteed safe entry remain open.

[BRIDGED-RENEWAL.md](BRIDGED-RENEWAL.md) keeps all 25,401,600 ordered
pairs from actual init, reaches 487,861 second-bag boards, and checks
third-bag continuation for 752,028 ordered pairs. Safe closure and
universal safe entry remain open.

[EARLY-RENEWAL.md](EARLY-RENEWAL.md) verifies conditional third-move
repairs on the actual first-bag frontier. The two fresh first-draw
cohorts give no complete response, and safe closure remains open.

[FOURTH-MOVE-RENEWAL.md](FOURTH-MOVE-RENEWAL.md) admits 49 complete
four-piece continuations into K′ and improves 59 recorded policies.
Whole-bag return and safe closure remain open.

[FIFTH-MOVE-RENEWAL.md](FIFTH-MOVE-RENEWAL.md) checks 225 three-piece
continuations into K′ and 10,085 exact three-draw obstructions. Every
recorded phase-eight opening has an adversarial prefix even with arbitrary
last-three responses. Earlier choices and safe closure remain open.

[REFLECTED-RENEWAL.md](REFLECTED-RENEWAL.md) widens K to 2,026 starts,
each with a finite broad-family continuation. Compiled Bend verifies
71 newly supported two-piece tails. Direct counter replay still covers
all 11,970 frozen phase-eight openings into the widened target. Its
frozen option portfolio has empty closure, and earlier alternatives
and universal safe entry remain open.

[PHASE-EIGHT-RANK-TWO.md](PHASE-EIGHT-RANK-TWO.md) adds 459,209 verified
two-piece programs into K. Direct Game replay checks counterstrategies
for all seven openings of every one of 1,710 frozen phase-eight programs
with their first five moves fixed. Earlier changes and safe closure
remain open.

[RENEWAL-SUFFIX.md](RENEWAL-SUFFIX.md) verifies 531,370 singleton
programs into the 1,922-board candidate K. Forty suffix repairs improve
order coverage and the exhausted empty root returns to K for all 5,040
orders. The checked options have empty closure and the 21 fresh
phase-eight response searches remain UNKNOWN.

[TERMINAL-FRONTIER-FOLD.md](TERMINAL-FRONTIER-FOLD.md) preserves all
25,401,600 ordered pairs from actual init and reduces the exact frontier
to 487,963 boards. There are 109 checked third-bag roots, representing
562,829 ordered pairs. Full third-bag coverage and safe closure remain
open.

[HYBRID-TWO-BAG-ENTRY.md](HYBRID-TWO-BAG-ENTRY.md) preserves all
25,401,600 ordered bag pairs from actual init while reducing the exact
two-bag frontier to 574,209 boards. It includes a freshly checked local
repair and 84 exact matches to checked third-bag programs. Closure of
the endpoint family remains open.

[RANK-TWO-SEARCH.md](RANK-TWO-SEARCH.md) adds 358,722 independently
admitted two-piece programs in the first-bag cell domain. From actual init,
I, T, L and J each have a checked online response into R for all 720
remaining orders. O, S and Z are unresolved. R closure and entry into a safe
family remain open.

[INVERSE-PROGRAMS.md](INVERSE-PROGRAMS.md) checks all 1,179,937 rank-one
programs from complete finite R carrier jobs through the existing exact
admission. Independently audited union adds 1,016,865 full-state facts.
Seven ordinary Bend proofs cover literal one-move returns. The expanded bank
reproduces the existing T-first response for all 720 continuations into R.
The other first draws remain UNKNOWN within the performed searches. A
64-seed O/I rank-two pilot adds 63 independently admitted parent facts in
a separate source. Continuing closure and universal actual-init entry remain open.

[INVERSE-TRAVERSAL.md](INVERSE-TRAVERSAL.md) connects the complete pure carrier
to bounded streamed host jobs. Independent scalar restoration and separate
canonical Game replay check full finite ranges and durable exports, including
four actual parallel partitions and malformed/capped/corrupted controls.
The ordinary corpus remains 198 law declarations. This is computational host/
backend evidence, with the universal decoder/traversal theorem still open.
Program admission is a separate step documented above.
Full default checks and the focused final target pass, retaining all 198
declarations, 192 mutants, 58 negatives and sixteen prior tooling groups, plus
39 new traversal controls. The old blank-diagnostic gate failure is retained
separately from its correct focused rejection and fresh successful full rerun.
All pure proof sources and Game remain unchanged; final source/evidence audit
binds the delivered bytes.

[INVERSE-STATE.md](INVERSE-STATE.md) supplies complete pure full-state candidate
coverage and an exact admission/draw/play gate. The two prior bags include
zero-refill; buckets retain at most sixteen states. The new soundness/completeness
and coverage laws use actual Game, exact ten-column/full-bag equality and valid
parents. The factored carrier has at most 30,720 candidate occurrences per fixed
child/piece, with no flat allocation. Host traversal/import/replay correspondence,
nonempty safe closure and universal actual-init entry remain open. Game and old
proof bodies are unchanged. The final default suite passes: 198 law declarations across 132 pure files, 192
mutants (34 Game / 158 specification), 55 fresh positive entries, 58 negative
controls, sixteen tooling-control groups and all existing finite integrations.
The independent source/review/evidence audit preserves every old claim, proof
body and mutation row.

[INVERSE-GRID.md](INVERSE-GRID.md) establishes complete geometric board
candidate coverage, combining actual action and live-shift catalog membership,
a static-mask bridge, per-bucket bounds and exact parent membership after a
specified successful play from a live normalized parent. Generation takes no
unknown parent input. The carrier is factored into 40 actions / 24 shifts / at most 16 boards;
false positives need actual Game admission/replay. INVERSE-STATE subsequently
supplies pure bag/draw coverage and the replay gate; host traversal correspondence
remains open. Existing restricted-producer UNKNOWNs
are unchanged. The final default suite and independent audit pass: 192 law
declarations, 181 mutants, 54 fresh positive entries, 53 negatives, sixteen
tooling-control groups and all finite integrations. Exact scope/evidence is in
that guide. No nonempty safe closed family or universal actual-init entry is
supplied.


[SUBMASKS.md](SUBMASKS.md) closes finite clear-mask coverage for fixed placement
metadata. Five universal ordinary laws establish sound/complete general submask
membership, exact output count, actual normalized-merge mask inclusion and the
unconditional sixteen-entry bound for the game-facing list. Arbitrary dense
supports can still make the internal general helper exponential. Game, old laws
and shared proof bodies are unchanged. The final default gate and independent
audit pass: 186 declarations, 171 mutants, 53 positive entries, 48 negatives,
sixteen tooling-control groups and all finite integrations. Exact evidence is
in that guide.
INVERSE-GRID subsequently supplies shift/action/geometric candidate coverage.
Host predecessor correspondence, safe closure and universal empty-board entry
remain open.


[PARENT-RESTORE.md](PARENT-RESTORE.md) establishes conditional exact board
recovery after disjoint overlay, live canonical merge, live normalized actual
clearing and a specified actual successful play. Retained original mask/sprite
metadata is still required; neither bag inversion nor metadata enumeration is
proved. Four general laws and one literal are added without changing Game or
old theorem premises. Final default gate and independent source/statement audit
pass: 180 law declarations, 161 mutants, 51 positive entries, 44 negatives,
sixteen tooling-control groups and all finite integrations. Exact scope and
evidence bindings are in that guide.
Complete inverse enumeration, nonempty safe closure and universal actual-init
entry remain open.

[ROW-SUPPORT.md](ROW-SUPPORT.md) closes the actual-sprite row-support lemma:
new merged full rows on normalized inputs must touch the landed sprite, both
as a mask and an independent row observation; the actual clear count is bounded
by distinct sprite rows. The generic overlay frame needs no premise. This is
four additional universal ordinary Bend laws and one literal example, with
raw 32-bit/overflow coverage and unchanged Game. Host insertion, geometric/action
coverage, complete inverse enumeration, safe closure and universal initial entry
remain open. The full default suite and independent audit pass: 175 law
declarations, 151 mutants, 50 positives, 39 negatives and sixteen tooling-control
groups, with all existing finite integrations. Exact scope/evidence is in
ROW-SUPPORT.

[PROOF-CONSTRUCTORS.md](PROOF-CONSTRUCTORS.md) is the third requested
maintenance increment. Two reviewed Base-congruence lemmas replace 110 repeated
prefixes in twenty proof modules, preserving all original statements, operands
and evidence. Source text shrinks by 2,747 bytes; gzip grows by 252 bytes and
checking time has no established improvement. Seven typed canaries, three
false-equation controls and three focused contract mutants pass/reject as
expected. The full final gate and independent source/expansion audit pass:
170 declarations, 143 mutants, 49 positive baselines, 36 negatives, sixteen
tooling controls and all finite integrations. All 54 latest literal Program
claims and four semantic controls are freshly rechecked against the new library
in 34 proof entries; their prior bytes and conditional scope are unchanged. The corpus has 135 public / 33 example / two helper laws, and the
suite has 143 mutants / 49 positive entries. After this final maintenance
increment, resume inverse-completeness work; safe closure and universal initial
entry remain open.

[PROOF-IMPORTS.md](PROOF-IMPORTS.md) is requested maintenance turn two.
Twelve unused example imports move to a separately checked aggregator; all
laws, hypotheses and proof bodies remain unchanged. The shared ordinary/kernel
entry list covers the complete 116-file pure corpus and all 135 public / 33
example laws. Eight entry/semantic controls and eight snapshot controls pass;
the final full gate passes: 48 positive baselines, 140 mutants, 36 negatives,
sixteen tooling-control groups and existing finite integrations. An independent
source/body/claim-union audit passes and binds the exact delivered sources and
retained evidence. A–B–B–A observations reduce main-entry wall
and CPU costs; the extra example entry is checked once per complete gate.
No new game or survival fact follows. Remaining inverse-completeness, safe
closure and universal initial-entry obligations stay open.

[PROOF-TOOLING.md](PROOF-TOOLING.md) is maintenance turn one of the user's
requested two–three-turn proof/tooling refinement interval. It preserves every
Bend source and all 140 mutants while sharing only exact, freshly checked
unmodified baselines within a run. Eight guard/control groups and the full
final default gate pass: 135 general / 33 example laws, 48 fresh positives, all
140 mutants, 36 negatives and existing finite integrations. The linked document binds sources, receipts and the audit,
and records unrun kernel/external/native/root gates. The complete source
snapshot and mutation data agree with the prior suite, and exact failure locations are now enforced.
No new Tetris or survival claim follows. The next maintenance turn targets
repeated proof structure before resuming inverse-completeness work.

[ROW-RESTORE.md](ROW-RESTORE.md) adds three universal ordinary Bend laws:
reconstruct a filtered raw column when all selected bits are occupied;
reconstruct all ten board columns when selected rows are full; and reconstruct
actual correctly initialized clearing when fuel covers the full-row count.
Holes and overflow are included, with no packed/live/reachable premise. Blind
review and exact binding, independent finite coordinates, typed canaries and
seven targeted mutations pass. Final `make test` passes: 135 general / 33
example laws, 34 Game / 106 specification-certificate mutations, 36 negatives
and existing finite integrations. The linked document records exact source/
audit identities and unrun optional kernel/external/native/root gates. This is
reconstruction with a retained mask, not arbitrary-child invertibility or
inverse enumeration completeness. Host sparse-insertion correspondence, mask/
action/window completeness, safe closure and universal initial entry stay open.
Game, search banks, targets and checkpoint are unchanged.

[MIXED-WINDOW-JOINS.md](MIXED-WINDOW-JOINS.md) completes the remaining nine
retained mixed masks through 190 audited windows and 144 audited bucket joins.
All 54 new conditional roots pass actual origin/line binding and full actual/
SQL/canonical acceptance. All 54 also have ordinary Bend literal Program
witnesses, checked in 34 entries with unchanged ten-CPU/sixty-wall limits after
blind review and exact source binding. Their targets are explicit local leaf
families; R inclusion is a separate finite SQL check. Eight starts are globally
gapped and excluded from actual-init histories; conditional facts are preserved.
The bank reaches 2,431,638 facts / 1,819 sources. The complete 287-query boundary
sweep still finds only the known J response. All retained 21-mask construction
is complete, while inverse completeness, all-seven safe closure and universal
initial entry remain open. Public model/proofs, old targets and checkpoint are
unchanged. The linked document records all controls, identities and unrun gates.

[REFLECTION-TARGET.md](REFLECTION-TARGET.md) tests a separate 1,333-board
candidate R containing C and its reflections. All 84 reflected rank-one/two
sources pass fresh complete actual/SQL/canonical acceptance; exact source unions
add 359,448 facts while preserving prior entries. A twelve-mask retained-offer
census identifies fifty new mixed parents; their 106 physical rows pass fresh
acceptance and add exactly fifty more facts. `MIXED-WINDOW-JOINS.md` subsequently
completes the nine higher-input masks. No general reflection or inverse-
completeness theorem is assumed;
old target-specific negatives do not transfer. The linked document records
both complete 287-query boundary cohorts and their passing final audit. Each
finishes without cutoffs and finds only the existing independently accepted J
response. All-piece safe closure and guaranteed initial entry remain open.
Game, ordinary proofs,
the old C target and the selected checkpoint are unchanged.

[HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md) establishes four more ordinary Bend
laws: exact successful pre-clear merge height; both endpoint height bounds over
actual successful histories; and parent/temporary bounds from both capped
endpoints. History laws require a valid packed start and actual connected
records. The temporary remaining count includes the current drop. A literal example checks
fourteen arithmetic values for a seven-drop height-four-to-eight configuration.
The comparison-based minimum has a checked equality to the reference `Nat.min`.
Clean blind review, exact binding, typed canaries and the final audit pass.
Final `make test` passes: 132 general / 32 example laws, 34 core / 99
specification-certificate mutations, 32 negatives and existing finite
integrations. Exact source identities are recorded in the linked document.
Applying these necessary envelopes in a fresh producer with complete inverse/
action/join coverage remains open. No history or strategy
existence, all-seven continuation, safe closure or universal initial entry is
established. Game, banks, targets and selected checkpoints remain unchanged.

[HEIGHT-TRANSITIONS.md](HEIGHT-TRANSITIONS.md) adds six ordinary Bend laws:
occupied-row OR height equals the search's maximum column height; prefix-word
height equals physical count; an actual full-row collapse from a packed board
lowers height by one; actual correctly initialized clear balances after-height
plus reported lines against before-height for every fuel; fitting canonical
merge lies between old-height and old-height+4; and successful play from a live
packed board has clearing-adjusted successor height in that interval. The clear
law includes incomplete fuel and raw overflow, without claiming normalization.
Blind review, exact statement binding, finite compiled controls and typed prefix/
overflow/partial-clear/four-clear canaries pass. Two ambiguous mutation selectors
are scoped uniquely, and all selectors are preflighted before proofs. Both failed
logs are retained; statements, proof terms and limits are unchanged. Final
`make test` passes: 128 general / 31 example laws, 34 core / 93 specification-
certificate mutations, 30 negatives and existing finite integrations. The linked
document records exact identities and optional kernel/external/native/root gates.
`HEIGHT-ENVELOPES.md` subsequently establishes history accumulation and the
necessary finite-horizon formulas. Complete inverse/move coverage, safe closure
and universal initial entry remain open. Runtime code, all targets/banks and
checkpoints are unchanged.

[OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md) establishes collective occupied-row
coverage through canonical hard drop, actual successful play, and every finite
actual successful draw/play history from init. The merge/play public laws use
live collectively packed inputs; horizontal fit is required for merge, and
successful play is an explicit premise for the successor claim. Individual
column holes and temporary pre-clear overflow are allowed. Clean blind review,
exact statement binding, a typed actual-S history canary, and finite raw-board
falsification pass. A right-clipped Z is a concrete counterexample if horizontal
fit is omitted. `HEIGHT-TRANSITIONS.md` now supplies local height-change proofs;
`HEIGHT-ENVELOPES.md` supplies history accumulation/envelopes; inverse
completeness, move availability, safe closure and universal initial entry remain
open. All runtime sources, target/bank and checkpoint data are unchanged. Final `make test` passes:
122 general / 31 example laws, 34 core / 88 specification-certificate mutations,
27 negatives and all existing finite integrations. Source identities and the
unrun optional kernel/external/native/root gates are in the linked document.
A normalized packed height-twenty raw board with nine full columns and one empty
column has no successful O response across the full forty-action catalog:
compiled replay and 41 ordinary literal assertions pass. This refutes closure of
the whole packed carrier, not survival from init or a suitable smaller family;
actual-init reachability of this example is not asserted.

[OCCUPIED-ROWS.md](OCCUPIED-ROWS.md) adds four ordinary Bend laws: exact all-ten-
column occupied-row observation, commutation with row collapse, and preservation
of collective prefix-one row coverage by collapse and the actual clear loop.
Raw overflow and every Nat row are covered; preservation has an explicit
collective-coverage premise and permits individual column holes. Clean blind
review, exact statement binding, 696 literal instances and five boundary cases
pass. This earlier clearing increment left placement/history preservation open;
`OCCUPIED-HISTORY.md` now discharges them. No narrower search-height cap,
inverse-completeness claim, safe closure or entry witness is established. Game and all existing certificate/index identities are unchanged.
A read-only census finds 325,418 of the 2,072,086 known conditional states lack
collective coverage; none is removed. Full default validation is recorded in
the linked increment document. Final `make test` passes: 119 general / 31 example
laws, 34 core / 85 specification-certificate mutations and 26 negatives, plus
all existing finite integration checks. Optional kernel/external/native/root
and correspondence gates remain unrun/open as documented.

[TALL-TWO-PIECE.md](TALL-TWO-PIECE.md) avoids seven taller two-piece offer-cap
cutoffs with 56 independently bounded full-parent buckets. All finish within
their limits; exact routing/source/group/root audits preserve 1,835,008 earlier offers.
The complete retained two-piece family has 376,539 known positive roots. All
84 tables / 943 full ranges pass fresh checks, adding 179,502 eligible facts
for a 2,072,086-state index. All 41 T24 terminal boards are queried for every
current piece: 287 completed fixed-cut searches find only the previous J12
response. None has all-seven continuation coverage. Resource/edge/routing/filter
controls and fresh complete J acceptance pass; two host-audit draft errors are
corrected with failures retained. This is finite data/compiled acceptance,
not inverse completeness, an unrestricted C-return obstruction, initial entry
or certified safe closure. Public code is unchanged and broader gates are
reused/skipped as documented. The next work must address that remaining gap.

[BOUNDARY-RESPONSE-REPAIR.md](BOUNDARY-RESPONSE-REPAIR.md) tests all missing
current pieces at the concrete T24/J boundary with several suffix cuts,
full-current-bag search and fixed first placements. Six responses remain
UNKNOWN; only the same J12 program is accepted. A separately checked height-
twelve last-move bank adds 10,871 eligible facts, including valid temporary
height-nine clears omitted by height-eight discovery. The exact merged bank
has 1,892,584 states; zero negative overlap and all 35 source range receipts
pass. Full member-filter coverage and semantic/SQL fallback controls pass.
The 70 query/control runs do not prove inverse completeness, any unrestricted
negative, all-seven boundary coverage, safe closure or initial entry. Public
code is unchanged; broader gates are reused/skipped as documented.

[PHASE-SIX-CONTINUATION.md](PHASE-SIX-CONTINUATION.md) adds two literal ordinary
Bend claims for one exhausted T24 terminal board. Its actual next draw J with
R90/column 2 reaches the exact mask-63 successor with zero lines; a nonempty
six-response online program covers all 720 residual orders and reaches one
literal exhausted sixteen-cell board. Clean blind statement review, complete
concrete-boundary origin/replay/SQL/compiled checks and exact literal binding
pass. This is a conditional one-current-piece continuation, not all-seven
boundary coverage or safe closure. The independent phase-six source union adds
380,098 eligible facts to the merged index, now 1,881,713 states; all 141 tables
and 1,151 complete range receipts pass. Twenty-seven offer-capped commands and
the missing mask-125/rank-seven case stay UNKNOWN. Native/kernel/external/root
gates are not rerun. Final `make test` passes: 115 general / 31 example laws,
34 core / 81 specification-certificate mutations and 26 negative controls.
The target-bag mutation fails in its shared leaf helper, as documented; it is
not an isolated law-section rejection. This is ordinary checking, not a kernel
verdict or a formal Rust/host/decoder/backend correspondence theorem.

[FRONTIER-HINT-INDEX.md](FRONTIER-HINT-INDEX.md) integrates all 514 accepted
frontier sources with the preserved 967-source general bank: 1,501,615 exact
eligible states. Independently rebuilt raw and receipt indexes agree on every
state/source/row; the frontier census matches in both directions and negative
overlap is zero. A rebound wrong-reference index is rejected. Capped actual-game
entry queries reproduce T24, with fresh full actual-init/all-order/SQL/compiled
acceptance and both leaf controls. Six other initial pieces remain UNKNOWN;
all 350 phase-compatible boundary queries at two suffix cuts are UNKNOWN.
All 371 queries finish without exhausting work/row/wall caps; fixed-cut misses remain
UNKNOWN for unrestricted return. Work/row and transient source-FD controls pass.
The artifact storage derivative respects eight source FDs; the public helper's
transient-open ordering remains unchanged and is not used by these queries.
Vendor identities still match the local pinned bend-over SQLite package; native
runtime code is unchanged. Default/kernel/backend/root gates are not repeated
for this data/documentation increment. Entry, closure and infinite play remain
open; full program counts are not survival certificates.

[BUCKETED-PREDECESSORS.md](BUCKETED-PREDECESSORS.md) completes the frozen mask-112
child scan with sixteen bounded bucket/window commands and eight bounded joins.
All 103,350 complete groups pass full acceptance in 104 shards. Routing/window/
source/request/join audits preserve every old capped offer; exact unions and
negative disjointness pass. Propagation adds another 8,703 states, for 93,576
new states and a 1,409,068-state represented frontier. All 116 new positive
source tables / 912,424 physical rows pass complete checks and seven controls.
Actual-first coverage remains T24/T27. The entire large frontier has endpoint
cell phase eight; a following full bag ends at phase six, so this family alone
cannot certify the next one-bag continuation. Integrate with the general hint
index and prioritize actual entry plus boundary continuation/closure, keeping
current canonical Game and all resource caps. No safe set is certified.

[BALANCED-PREDECESSORS.md](BALANCED-PREDECESSORS.md) fixes a producer scheduling
bias: the old mask-112 scan hits its offer cap before producing any T offers.
Balanced old/new-child pilots and dependency-directed propagation pass complete
all-row replay/SQL/per-root exact acceptance and controls, adding 30,301 distinct
conditional states for a 1,315,492-state represented frontier. All fourteen
higher-rank commands are uncapped; exact child-source and retained-group counts
are independently checked. The fresh 280-call actual-first-drop census still
matches only T24/T27. Seven selected four-drop prefixes are guidance pending
separate projected origin-bound acceptance. Complete remaining offer ranges,
additional initial responses and safe closure remain open. Game, C, selected
checkpoint and the separate general bank are unchanged.

[TAIL-PREDECESSORS.md](TAIL-PREDECESSORS.md) checks all 179,734 complete retained
rank-two/three groups in 180 separately bounded shards. Full fresh actual/SQL/
per-root exact acceptance and both full controls pass for all 504,742 physical
rows; independent coverage/source/union/negative-disjointness checks pass.
Exactly 179,634 distinct states are added for a 1,285,191-state frontier, including
old carried dependencies. The separate general bank is unchanged. Row-cap
UNKNOWN and forged-database rejection controls pass. Propagation to higher ranks,
new actual initial-piece responses and safe closure are still required.

[MERGED-HEIGHT.md](MERGED-HEIGHT.md) rejects a temporary-height expansion as a
coverage improvement for the frozen mask frontier: all 114 positive tables,
five empty outputs and full raw offer relations are unchanged. A real Game
control exercises the broader geometry separately. A bound-data inventory finds
179,734 complete capped rank-two/three groups still unmaterialized; these are
not accepted by that experiment. The subsequent tail recovery above accepts
them in bounded shards. Model, C target, selected checkpoint and all proof code
are unchanged.

[T24-RETURN.md](T24-RETURN.md) adds two literal ordinary Bend laws: an actual
T/R180/column-four zero-line history from init, and existence of one nonempty
checked online tree of depth at most six into 41 exact C states. All 720 legal
residual orders are covered, with full actual/SQL/exact acceptance and origin,
leaf and available-response controls. This is a finite T-first theorem, not
safe closure, a second bag or coverage of the other six initial pieces.
[FIRST-BAG-FRONTIER.md](FIRST-BAG-FRONTIER.md) accounts for 1,104,934 computed
conditional roots in the restricted mask frontier; its census includes every
old T27 row and zero overlap with the frozen C-negative bank. Only T24/T27
match actual first drops. Caps, empty outputs and missing-mask skips remain
UNKNOWN. The general 122,838-fact/967-source bank is separate. C and the selected
boundary checkpoint are unchanged. The final default suite passes with
115 general/29 example laws, 34 core/78
specification mutations and 26 negatives; optional kernel/backend/external/root
checks remain unrun.

[CLEARING-PREDECESSORS.md](CLEARING-PREDECESSORS.md) verifies two bounded
clearing sources, of 6,081 and 50,162 rows, and the J source, giving an exact
old-first union of 122,701 facts in 966 sources with zero negative-bank overlap.
Every new source row passes actual/per-root canonical exact/SQL/index checks
with both full controls. Empty-seeded generation hits no cap under height-eight/
28-cell restrictions; phase-zero-seeded generation hits the rank-three offer
cap and retains only complete lower-rank programs. No inverse completeness or
new root reachability follows. Its 212 new rank-four phase-four states remove
the old hint bank's phase-count exclusion; no closed policy follows. All 35
phase-two C roots remain UNKNOWN for all seven pieces at cuts four and three,
with no caps or provisional positives. The initial cut-two regression accepts
identical T27 bytes and six uncapped UNKNOWNs; an extra full public exact replay
checks all T rows. C and the selected boundary checkpoint remain unchanged.
The full default suite passes with the literal J proofs. Native/kernel/external/
GPU/root Cargo/merge gates are not run; Game/generic proofs/native/vendor/
adapter sources and pins stay fixed.
[PARTIAL-OFFER-HARVEST.md](PARTIAL-OFFER-HARVEST.md) subsequently checks all 172
complete three-piece groups retained by the cap, adding 137 distinct facts for
122,838 facts in 967 sources with zero negative overlap. The repeated 245-query
phase-two cohort stays entirely UNKNOWN. These new rank-three states have the
wrong cell phase for the empty-board first-bag rank-three cut. Later
directions are reachable-prefix guidance, phase-eight first-bag targets with
necessary cell bounds, and complete boundary continuations. Safe closure, full
initial entry and infinite play remain open.

[J-RETURN.md](J-RETURN.md) establishes two literal example laws: the actual
four-drop J4/O1/I10/S7 history from init, and exact eight-row ReturnDag acceptance
for all six remaining Z/T/L orders into three literal exhausted boards. Separate
blind reviews precede the proofs. Independent origin/all-order/SQL/exact-canonical
checks, both full leaf controls, rebound forged-prefix rejection and literal/
binary/leaf/prefix equality pass. This accepts the previously raw J rank-three
component; it adds one distinct conditional root and does not settle the source
initial J UNKNOWN. Ordinary proof checking covers the literal witness without
a host binary decoder; it supplies no kernel verdict, safe target continuation,
arbitrary initial entry or Rust correspondence. Default coverage now includes
115 public plus 27 example laws, 34 core/75 spec mutations and 26 negatives.
Three new J controls replace one redundant older-row mutation; the existing
`dag-skip-older` protection remains. Game/generic proofs/native/vendor/adapter
sources and pins are unchanged. Full initial entry and safe closure remain open.

[PREDECESSOR-BANK.md](PREDECESSOR-BANK.md) checks all 63,003 conditional roots
of a new no-clear backward source, adding 60,588 distinct facts to the old bank
for 69,847 total in 963 sources. Complete actual replay, per-root compiled Bend
acceptance, both full leaf controls, independent SQL inclusion and raw-byte index
reconstruction pass. `Laws.return_graph_all_rows` supplies a finite checked
ReturnTree separately for every row of any accepted typed graph; empty input
asserts no root. Blind review, its focused mutation rejection, the full default
115-law suite and optional bank semantic controls pass. This is ordinary Bend
checking plus finite compiled acceptance, with no new kernel verdict. The
backward producer has no completeness theorem; new root admission is not actual
init reachability. Old/new source kinds are checked separately before exact
union; the old index deliberately excluded rank seven, and all 730 underlying
rank-seven roots are independently found ineligible for C. No initial response
is added by cut-four/three/two regressions: identical T27 plus six uncapped
UNKNOWNs. Its raw J rank-three row is subsequently accepted in `J-RETURN.md`.
Fixed seven-placement rank-four hint closure fails the old bank's host phase
audit; the expanded clearing bank above removes that particular counting
obstruction. Neither result is a Tetris impossibility or closure theorem.
The same C, selected checkpoint, Game, native/vendor/adapter sources and pins
remain fixed. The raw component and first row-clearing sources are subsequently
checked above; initial entry, safe-family closure, inverse completeness, formal
host/backend correspondence, hard aggregate memory and infinite play remain
open. Native/kernel/external/GPU/root Cargo/merge gates are not run this stage.

[NEGATIVE-REUSE.md](NEGATIVE-REUSE.md) preserves the same three accepted L7 C5
policies and all full controls in a fixed 63-query ABBA comparison. The filtered
negative lookup saves 1,891,208 calls but is 1.27% slower on cohort means with
higher observed peak RSS; it is rejected for this workload. The public whole-root
batch planner instead skips the already checked same-origin L7/J0 root. The other
62 baseline jobs reproduce statuses/work/spools/certificates, avoiding exactly
1,879,208 calls without changing the transition loop. Its timing is unpaired,
not a promoted speedup. Fresh prefix checks bind 14 request and two global-parent
occurrences to 11 existing negative states; no new whole-opening exclusion or
positive policy follows. The extended obstruction gate passes, banks/target/Game/
checkpoint stay fixed, and formal soundness, safe closure and initial entry remain
open. The default suite is not repeated for this isolated planner-only change.

[RETURN-OBSTRUCTION.md](RETURN-OBSTRUCTION.md) establishes two finite compiled-
Game/host current-bag C-return obstructions after actual L7/Z18/T24 and L7/J0
prefixes. A separate verifier checks every one of forty responses to an available
adversarial draw at every node, exact older successors and all terminal SQL
nonmembership obligations. Postorder soundness is reviewed, not a new Bend/kernel
theorem. Delivered 2,764-/46,980-row certificates reproduce prototype bytes;
semantic target/response/state/rank/prefix/guard/resource controls pass. A complete
negative index has 49,744 states and zero overlap with 9,085 positive facts. These
negatives apply only to the same C and current-bag horizon; earlier UNKNOWN
attempts remain preserved and later horizons/other placements remain open. No
whole initial-piece exclusion, certified safe set, full entry or infinite-play
claim follows. Game, public proofs, target, positive bank and checkpoint are
unchanged; formal soundness/backend and hard total-memory guarantees remain open.
The optional obstruction gate and complete default `make test` suite pass; no
new kernel verdict is obtained.

[BOUNDED-SUFFIX-REUSE.md](BOUNDED-SUFFIX-REUSE.md) adds untrusted disk storage
for rank-adjusted positive suffix reuse, with offset-specific identities and
one shared cap covering copied, unused and partial rows. Abstract cap/reference/
identity/FD controls pass. An existing actual-prefix C2 policy, lifted to budget
nine, passes fresh complete Game/SQL/canonical bounded checks and both leaf
controls; it still plays only two moves. Too-short, one-call, one-row, forged-
origin and exact-checker substitution controls pass. Four native and four
bank-assisted two-bag opening searches stay UNKNOWN; L7's 52 rows are all copied
existing policies. No new source, entry or checkpoint is accepted. The bank has
zero rank-seven facts, an inventory gap rather than an impossibility theorem.
The old exact-store gate and full default suite pass. Ordinary proofs, Game,
native/adapter sources, pins, C and checkpoints are unchanged; native/kernel/
external/GPU/root Cargo/merge gates are not rerun. Universal lifting correctness,
formal host/backend bridges, hard memory, certified closure and infinite play
remain open.

[OBSTRUCTION-FOREST.md](OBSTRUCTION-FOREST.md) checks a complete finite
first-bag C-return obstruction after actual I3: O is the next adversarial draw,
then S except after O5, where Z is chosen. Ten branch nodes and 153 independently
replayed components cover all forty responses with exact rank-decreasing states.
The stored components have 3,097,865 row occurrences / 656,747,380 bytes; complete
replay uses 123,915,956 Game calls including branch/origin checks. Every component
retains existing caps, with a new one-GiB combined certificate input bound.
Two verifier workers overlap the default suite within the four-worker total.
The full forest, fifteen semantic rejection controls, existing flat-obstruction
gate and full default suite pass. Original UNKNOWNs and the failed first
decomposition remain retained; this new certificate settles only the finite
I3 opening claim. Other initial I placements, later horizons and safe-family
closure remain open. C, banks, Game, public laws and selected checkpoint are
unchanged. Host rank induction is reviewed, with formal Bend/kernel checker
soundness, correspondence and hard total-memory guarantees still open. Native,
kernel/external/GPU/root Cargo/merge gates are not rerun.

[C-I3-RESPONSES.md](C-I3-RESPONSES.md) checks complete 120-order policies after
I3/S1, I3/T27 and I3/Z6, three recovered C4, fourteen C3 and one C2 subgame.
All have actual-init prefix binding, full row/order/SQL/canonical acceptance
and both full leaf controls. C3/C2 forged-prefix controls reject. The checked
bank reaches 962 tables / 9,259 facts over 3,963,087 selected edges, with no
overlap with the 49,744 checked negatives. Both 145-parent batches retain
78 UNKNOWNs and 64 skips; a separate sixteen-million-call retry of ten caps
adds no C5 policy. All original UNKNOWNs remain. The fresh initial regression
reproduces identical T certificate bytes and six UNKNOWNs. Game, C, pins and
the selected boundary checkpoint are unchanged. No new public law or literal/
kernel proof is delivered; full initial entry, C closure, correspondence and
hard memory bounds remain open. Default/native/kernel/root merge gates were
not repeated for this isolated experiment; the separate native SQLite gate
passes as recorded in `SQLITE.md`.

[C-L-RESPONSES.md](C-L-RESPONSES.md) checks seven new C4 policies, three complete
120-order C5 continuations after L7/I0, L7/S5 and L7/T24, and seven recovered
six-order C3 components with actual four-drop prefixes. Full actual/SQL/canonical
controls and rebound forged-prefix controls pass. Their source C5 UNKNOWNs remain
unchanged; a whole-parent retry retains three equal certificates, 60 UNKNOWNs and
nine work caps. The checked bank reaches 941 sources / 9,085 facts over 3,962,219
selected edges. The initial regression retains the identical T certificate and
six UNKNOWNs. C, Game and selected boundary checkpoint are unchanged. The new
C5 graphs contain 116 states outside fixed U4, possibly overlapping other later
extensions; old exclusions do not transfer unchecked. Full L/all-seven entry,
safe closure, formal kernel/backend and hard total-memory guarantees remain open.
The final complete bank check records 195.52 MiB peak RSS; no speed or memory
improvement is promoted.

[C-I-RESPONSES.md](C-I-RESPONSES.md) checks ten additional C4 continuations
and two full C5 policies after actual I6/S4 and I6/T23 prefixes, covering all 120
remaining orders each with prefix/SQL/canonical and both full leaf controls.
A rebound forged prefix rejects. The new bank has 924 sources / 8,941 facts and
passes complete independent selected-policy eligibility/index checking over
3,961,215 edges. Fresh known/resource controls and all seven initial cases retain
the identical accepted T response and six UNKNOWNs; no complete I or all-seven
root is installed. The C5 graphs contain 56 states outside fixed U4, with possible
overlap in other extensions; prior exclusions do not transfer unchecked. C,
Game and selected boundary checkpoint are unchanged. Safe closure, full initial
entry, formal backend/kernel and hard total-memory guarantees remain open.

The requested bend-over SQLite package remains locally vendored at revision
`907817337700fd1b85c8afbede625b6fe1ed001a`, with its original notices and recorded
compatibility patches. [SQLITE.md](SQLITE.md) records a fresh passing native gate:
18 file identities, 168 fixture and 568 finite C-target queries, transaction and
error controls. The target is unchanged. Foreign effects stay outside proof
closures; this does not prove SQLite soundness, a speedup or bounded total RSS.

[C-FIRST-T.md](C-FIRST-T.md) establishes the finite first-T response into the
unchanged C candidate: actual init draws T, move 27 is committed, and all 720
remaining orders pass complete actual row/order replay, exact C inclusion,
canonical compiled Bend acceptance and both full leaf controls. A forged legal
first move and removal of an available policy branch reject. The certificate has
419 rows / 65 C endpoints; a fresh search reproduces identical bytes. The final
912-table/8,810-fact bank passes complete checking over 3,960,406 selected edges.
All six other initial pieces remain UNKNOWN, so no seven-choice initial root
or boundary checkpoint is installed. The 201 certificate states outside fixed
U4 may overlap later extensions; old exclusions do not transfer. Game, public
proofs, target and the 730-program checkpoint remain unchanged. Full initial
entry, C closure, formal backend/kernel and hard-memory gates remain unresolved;
infinite play is not established.

[C-PARENT-FIVE.md](C-PARENT-FIVE.md) accepts two next-draw and five further
four-piece responses, each with full 24-order/SQL/canonical controls, then checks
two complete five-piece continuations after actual T/O prefixes. Each passes
all 120 future orders, exact C inclusion, full canonical controls and actual
prefix binding; a rebound forged-prefix control rejects. Explicit composition
dependencies and final provenance are rechecked. The final 901-table/8,746-fact
bank passes complete checking over 3,959,214 selected edges. All seven restricted
initial responses remain UNKNOWN after 68,478 calls; no full root or boundary
checkpoint is promoted. New states do not inherit previous corpus exclusions.
Game, public proofs, target and the 730-program checkpoint remain unchanged.
Safe closure, universal entry and formal backend/hard-memory obligations remain
open.

[C-FEEDBACK.md](C-FEEDBACK.md) retains 1,761 distinct concrete missing-prefix
requests in 111 parent/draw groups under bounded SQL capture. Equal baseline
search/counter/spool controls, complete retained capture/group checks and a
rebound forged-parent control pass. At most two candidates per group yield eight
complete four-piece continuations with all 24 future orders, C SQL inclusion,
canonical acceptance and both full controls. Of 215 selected requests, 209 run,
201 stay UNKNOWN and six are skipped after acceptance. A separate 892-table /
8,677-fact bank passes complete checking over 3,958,653 selected edges. New
prefix attempts stay UNKNOWN; exactly the eight accepted groups shift to other
draws at their same parents, producing 136 new requests. Accepted tables contain
110 states outside fixed U4, possibly overlapping prior extensions; no old
exclusion transfers. Target, Game, public proofs and the 730-program checkpoint
remain unchanged. Safe closure, universal entry and backend/hard-memory remain
open.

[C-MASK58.md](C-MASK58.md) supplies complete independent checking of all 12,784
O/S/J three-drop endpoints and a restricted bridge exclusion against the old
8,537-fact bank, with semantic missing-successor/false-miss controls. A 64-state
sample then yields two fully accepted four-piece I/Z/T/L continuations, with all
24 future orders and both full canonical controls; the other 62 remain UNKNOWN.
A separate 884-table/8,565-fact bank passes complete eligibility/index checking
over 3,958,341 selected edges and now has all 35 four-piece masks. The old bridge
exclusion does not transfer to it. Restricted initial-prefix attempts stay
UNKNOWN after 68,057 calls; no full initial root is accepted. Twenty-seven
accepted states lie outside fixed U4, possibly overlapping later extensions, so
prior corpus exclusions do not transfer. Game, public proofs, target and the
730-program checkpoint remain unchanged. Safe closure, universal entry and the
formal backend/hard-memory obligations remain open.

[C-PREFIX.md](C-PREFIX.md) completes all 197 reachable-prefix requests: 99
four-piece continuations pass actual-init prefix binding, all 24 future orders,
exact C membership, canonical compiled Bend acceptance and both full controls.
Eighty-eight roots are new hints, including 44 missing-mask requests. The other
98 remain UNKNOWN; none hit the cap. A separate 882-table/8,537-fact bank passes
complete independent eligibility/index checking over 3,958,257 selected edges.
Only mask 58 lacks four-piece hints. Fresh seven-choice initial-response attempts
stay UNKNOWN after 28 million calls. Accepted tables contain 417 states outside
fixed U4, possibly overlapping other extensions; old exclusions do not transfer.
No boundary checkpoint, target, Game or proof changes are made. Safe closure,
universal entry and formal backend/hard-memory guarantees remain unresolved.

[C-FIRST.md](C-FIRST.md) adds 21 fixed-first-placement attempts, all UNKNOWN at
four million calls each. A known four-piece suffix passes fresh actual/SQL/
canonical acceptance and both full controls; it is a partial-bag control, not
new complete entry. Separate complete mask-layer checking excludes guaranteed
entry into the frozen rank-four hint cut at that fixed horizon, with no broader
game-loss claim. Complete three-drop prefix replay gives 197 actually reachable
requests across all 35 masks, including 108 with missing rank-four bank masks.
These requests guide the next suffix expansion; safe closure and universal entry
remain open. Game, laws, target, old bank and checkpoint are unchanged.

[C-SUFFIX.md](C-SUFFIX.md) records the preceding target-specific finite checks:
783 immutable source tables, 3,953,840 independently replayed selected edges,
16,004 eligible physical suffix rows and 7,840 distinct full-state hints. No
complete source root returns into the stricter 730-board C candidate. The new
complete index check and valid/missing-fact controls pass; C-specific membership
filter member/guard/corruption/forced-hit controls and equal-spool comparison
pass. Seven full-budget empty-boundary attempts finish 112 million Game calls, all
UNKNOWN with zero complete responses; seven smaller attempts also stay UNKNOWN.
The first raw-SQL attempts hit their wall caps and retain partial evidence.
These results do not certify safe closure or entry.
Original sources, checkpoint and capped attempts remain unchanged.

[ALTERNATE-RESPONSES.md](ALTERNATE-RESPONSES.md) contains the latest separate
checkpoint: **730 READY / 984,694 NEEDS**, two more complete 5,040-order returns,
2,102 endpoint edges and zero new worklist states, with empty selected closure.
Seven no-terminal-memo retries stay UNKNOWN at sixteen million calls; alternate
first placements then settle three choices with complete 720-order/first-action/
SQL/canonical acceptance and both full controls. Only freshly rechecked complete
roots pass Boundary/strict/census checks and are installed. Prior checkpoints,
programs, edges, attempts and initial entry remain. The accepted extension has
5,950 intermediate states beyond U4 union B; no old exclusion transfers to it.

[READY-TARGET.md](READY-TARGET.md) freezes all 730 supported bag-zero roots as a
stricter uncertified target. Complete source equality, B inclusion and key export
checks pass, as does a fresh finite native Bend SQLite adapter check. No return
into this target or closure is established. Its exhausted empty board is included;
actual init with bag 127 is not, so an entry/refill bridge remains open. New target
means fresh caches and target-specific suffix acceptance. Infinite play, formal
backend correspondence and hard memory remain unproved.

[S-RESPONSES.md](S-RESPONSES.md) records the preceding separate checkpoint:
**728 READY / 984,696 NEEDS**, two new fully checked 5,040-order returns and
2,197 endpoint edges, with zero new worklist states and empty selected closure.
Five S components and 29 subsequent per-piece components receive full fresh actual/SQL/
canonical/first-action acceptance and both full controls; only complete roots
are installed. The earlier six later-piece attempts and sixth S query retain
UNKNOWN status; three later-piece choices are subsequently settled above.
A source run reaches 3.06 GiB despite nominal data/GC caps. Two bounded controls
measure 142/120 MiB on that same sixteen-million-call case; the GC-only variant
matches counters/spool, and the no-terminal-memo variant reproduces two complete
known certificates with fresh acceptance. No hard memory or universal speedup
claim follows. The new accepted tables add 4,868 intermediate states beyond the
last excluded U4 union B; prior exclusions do not transfer to that extension.
Safe closure, guaranteed entry and formal backend/hard-memory gaps remain open.

[ENTRY-CLOSURE.md](ENTRY-CLOSURE.md) supplies fresh complete alternative coverage
for all fifteen recent accepted tables added to the old corpus: 1,662,252 states,
146,128,560 actual Game calls and 3,094,595 distinct alternatives. Independent
complete replay and a separate raw-import/available-piece/earlier-rank audit
exclude every nonempty closed subset of this exact corpus. Full first-response
replay of all 986,580 B candidates and exact six-piece projection checking also
exclude every nonempty closed subset of its 2,648,106-state union with B. Only
726 boundaries pass, exactly its existing bag-zero roots. These are finite
compiled-Game/host exclusions, not unrestricted loss, new literal/kernel proof
terms or infinite-play certificates. Its 726-program source checkpoint remains
unchanged; the later program extensions above require fresh coverage before
any exclusion can transfer. Full safe closure, guaranteed entry, backend and
hard memory remain open.

[ENTRY-RESPONSES.md](ENTRY-RESPONSES.md) records the earlier entry-board checkpoint:
**726 READY / 984,698 NEEDS**, with one more complete seven-piece return and
960 new endpoint edges, zero new states and empty selected closure. Every one
of its 5,040 orders passes full actual/SQL/canonical acceptance and both full
controls plus Boundary/strict/census checks. Actual first actions are separately
checked. All prior state metadata, programs, edges, attempts and initial entry
remain; earlier capped attempts stay UNKNOWN. The accepted table adds 1,838
intermediate states beyond the formerly excluded U3 union B. Those states,
alongside the other freshly accepted components, receive the complete new checks
above. Future extensions still need fresh coverage. Safe closure, guaranteed
entry, backend and hard-memory proofs remain open.

[SUFFIX-BANK.md](SUFFIX-BANK.md) records the preceding separate checkpoint:
**725 READY / 984,699 NEEDS**, seven new complete online seven-piece returns,
9,105 new endpoint edges and zero new worklist states. Each root passes full
5,040-order actual replay, exact SQL inclusion, canonical compiled Bend leaf-Atlas
acceptance and both rejection controls, plus Boundary/strict/census checks.
An original rejected suffix and its separate checked terminal repair are retained.
All 725 selected programs still have unresolved exits. Their new tables supply
8,432 intermediate states outside the formerly excluded union. The fresh
expanded-corpus check below remains negative. Fresh complete first-response
replay and exact six-piece projection checking now also exclude every nonempty
closed subset of its 2,645,799-state union with all external boundary candidates;
see [BOUNDARY-INTERFACE.md](BOUNDARY-INTERFACE.md). This finite family must grow.

[DISK-SUFFIX.md](DISK-SUFFIX.md) enforces a combined generated/imported disk-row
cap and passes abstract reference/rank/cap controls plus actual known-root full
checks. Fixed requests reproduce exact Game-call counts and certificate bytes.
Disk-only RSS can still be high; collection checkpoints improve tested peaks
but establish no hard memory or universal throughput guarantee. Seven refined
retries remain UNKNOWN. A full fresh 1,659,944-state expansion/replay checks
145,941,840 moves and 3,090,175 alternatives. Separate raw-import/rank witnesses
exclude every nonempty closed subset of that exact corpus, including actual init
at ID 719. This is compiled-Game/host evidence, not unrestricted loss, a new
literal/kernel theorem or a survival certificate. The 725-program checkpoint,
initial entry, Game and public proofs remain unchanged.

[ENTRY-PREFIX.md](ENTRY-PREFIX.md) independently checks a complete three-placement
prefix of one unresolved initial-entry board: 1,026,261 states, 1,677,270 edges
and 3,087,960 actual Game calls. Its untrusted frontier fold yields no full root.
Six selected partial-bag projections pass full fresh actual/SQL/canonical checks
and both full controls: recovered O/S/Z responses each cover all 720 remaining
orders, plus two rank-four and one rank-five program. Actual first placements
and forged-move/bag controls also pass. The original capped query stays UNKNOWN;
no root is installed. Further current-piece responses, a complete rechecked
root and safe closure remain open. New component states require fresh corpus
coverage before prior finite exclusions can apply.

[POOLED-CLOSURE.md](POOLED-CLOSURE.md) independently checks 118,600,280 Game
move evaluations over 1,540,429 exact states and all 2,947,362 within-corpus
alternatives. A separate earlier-rank audit verifies that **no nonempty closed
subset exists inside this particular corpus**, even with different selected
moves. This is finite compiled-Game/host evidence, not loss in unrestricted
Tetris or a new literal/kernel theorem. The main checkpoint is unchanged.
A fresh candidate adds all first responses from READY roots: 1,651,505 states,
145,258,520 complete move evaluations and 3,072,802 alternatives. Its independent
coverage/import/rank checks also exclude every nonempty closed subset. These
families need further states; actual safe closure and guaranteed entry from
empty remain unresolved.

[BOUNDARY-INTERFACE.md](BOUNDARY-INTERFACE.md) independently replays 39,440,203
first-response moves/witnesses across all 986,580 frozen boundary candidates.
Exactly 718 pass, equal to the current corpus's exhausted-bag interface.
Full SQL-export/partition checks compose this with its previous rank witness:
the 2,637,367-state union also contains no nonempty closed subset. This reuses
the independently checked old exclusion and supplies no new literal/kernel
proof term. Intermediate states beyond that union are necessary. Restricted
two-/three-placement suffix probes and initial raw-SQL full-bank searches add no
accepted root. Later revised search and independent acceptance produce the seven
continuations above; earlier failures remain UNKNOWN in unrestricted Game.

The earlier native checkpoint in [NATIVE-PREFILTER.md](NATIVE-PREFILTER.md) has **718
READY / 984,706 NEEDS**, zero new states and empty selected closure. The native
filter passes all 986,580 members, differential/full-word/false-positive controls
and fixed-work/identical-row comparisons. One new full 5,040-order return into
977 existing states passes fresh actual/SQL/canonical checks and controls plus
standard exact/strict/census checks. Four other phase queries remain UNKNOWN.
The fixed-work speedup is 20.33x; universal speed, hard memory and infinite play
remain unproved.

[SQLITE-BOUNDED.md](SQLITE-BOUNDED.md) adds native early SQL returns with positive
root progress and no zero-move memoized wins. Eight fixture graphs and four
captured intermediate subgames pass full actual/SQL/canonical compiled Bend
acceptance and controls. A checked composition of existing programs covers all
25,401,600 ordered bag pairs in 3,976 rows, with seven-/fourteen-step durations
and 968 exact leaves. It starts from an existing nonempty state and adds no new
root. Five actual fourteen-step searches remain UNKNOWN. Its 718-program source
checkpoint and empty selected closure are unchanged; safe-family closure and guaranteed
entry from empty remain open. New runtime controls supply no universal producer,
decoder, compiler/kernel or hard-memory theorem.

The experimental native SQL DAG runner in [SQLITE-DAG.md](SQLITE-DAG.md) has six
fully replayed/SQL-included/compiled-leaf-Atlas-accepted fixture graphs and full
rejection controls. Its first actual empty-board/full-bag query remains UNKNOWN
after two million native work units, with 595,960 Game calls. A captured initial
O response separately passes all 720 remaining orders / 331 exact leaves, full
actual/SQL/canonical checks and controls. At that raw stage no full-root program
was installed; its baseline checkpoint/closure stay unchanged. Producer/runtime/
file/backend soundness and controlled comparisons with JS remain unresolved.

The SQLite integration in [SQLITE.md](SQLITE.md) is native runtime evidence only:
736 finite prepared membership queries and typed-value/transaction examples pass
on the pinned compiler. Foreign effects and system SQLite stay outside proof
closures; upstream bundled `PROOF.bend` fails the current foreign-dependency gate.
Pure/effect separation, JS/Wasm compatibility, backend soundness and package-
backend throughput comparisons remain unresolved. The older search backend is unchanged.

The latest all-phase checkpoint is described in [ALL-PHASES.md](ALL-PHASES.md):
717 READY / 984,707 NEEDS, zero new states, and empty selected closure. Three
new full-root returns pass complete 5,040-order actual/SQL/canonical compiled
Bend checks and both rejection controls, plus Boundary/strict/census checks.
Seventeen capped queries remain UNKNOWN. The 129 imported subgames are freshly
accepted. [RESPONSE-RECOVERY.md](RESPONSE-RECOVERY.md) subsequently accepts the
seven captured rank-six responses with complete 720-order checks and controls;
all five new full-root retries remain UNKNOWN. The checkpoint stays unchanged.
This advances finite subgame coverage without certifying any safe family.

| Claim | Status and evidence |
|---|---|
| High-incoming phase-six return and fixed-size membership acceleration | 25 selected subgames and three captured responses pass fresh complete actual/SQL/canonical compiled Bend checks and controls. One new full 5,040-order return reaches 1,120 existing endpoints and supports 132 older parents; separate worklist is 714 READY / 984,710 NEEDS with zero new states and empty selected closure. A 2 MiB prefilter reconstructs independently and preserves exact SQL hits; identical-certificate ABBA is 7.53x faster on its fixed workload. Initial capped UNKNOWNs stay intact; no hard-memory or universal speedup theorem. `PHASE-SIX.md` |
| Captured current-piece responses and three full seven-choice returns | Eighteen six-piece captures pass complete actual/SQL/canonical compiled Bend checks and controls; each covers 720 remaining orders. Per-board banks stay below 8,192 imported rows. Three fresh full-root programs pass all 5,040 orders and full rejection/Boundary/strict/census checks. Separate checkpoint: 713 READY / 984,711 NEEDS, 4,420 new edges, zero new states. Earlier UNKNOWN attempts remain intact; 52 other raw candidates remain unaccepted and selected closure is empty. `CURRENT-PIECE.md` |
| Selected component bank within unchanged limits and a further continuation | 6,952 rows / 6,841 facts, every added row covered by 21 fresh canonical compiled Bend projections with complete replay/SQL inclusion and full rejection controls. One revisited root gains a 5,040-order / 1,289-endpoint program; separate worklist becomes 710 READY / 984,714 NEEDS, with zero new states. Twenty searches remain UNKNOWN; selected closure is empty. Seventy earlier raw rank-six candidates remain unaccepted. `BANK-FOLD.md` |
| Exact external-memory candidate and a fresh pending-root continuation | Frozen 986,580-state SQL target, complete membership/inclusion controls and one new 5,040-order program with 1,427 existing endpoints. Complete compiled leaf-Atlas acceptance and independent full-word SQL inclusion pass; isolated worklist becomes 700 READY / 984,724 NEEDS, with zero new states. Nine other pending queries stay UNKNOWN; selected closure remains empty. `EXTERNAL-TARGET.md` |
| Regional exact positive reuse and nine further continuations | All 3,924 imported rows / 3,813 facts reconstructed and freshly replayed. Nine pending roots pass complete canonical compiled leaf-Atlas acceptance and both full rejection controls, independent all-order replay/SQL inclusion, standard Boundary/strict-target/census checks. Separate checkpoint: 709 READY / 984,715 NEEDS, 13,537 new edges, zero new states. Twenty-one pending queries remain UNKNOWN; selected closure is empty. Membership cache passes finite checks but is rejected on fixed-workload ABBA timing. `PHASE-REUSE.md` |
| Guaranteed first-bag entry from empty into the exact 699-state continuation target | Refuted by complete host counterstrategy replay against compiled Bend Game: all nine O placements, followed by I and checked adaptive remaining draws. The seven middle positions add 119 accepted components / 1,640,438,320 actual move cases. No game-loss, later-entry or infinite-play impossibility claim; `FIRST-BAG-OBSTRUCTION.md` |
| First-bag entry into the union of 1,638 initial continuation starts and 699 later roots | Fresh compiled Bend acceptance for the exact 1,855-state union and two rejecting controls. All 2,337 source records represent 1,855 distinct table/root policies, each with an endpoint outside the union. Largest closed subset under these choices is zero; different programs/targets remain open. `ENTRY-ROOT-UNION.md` |
| Empty/exhausted seven-piece continuation into the exact 1,855-root union | Explicit append-only refill-root certificate passes complete compiled Bend graph/Atlas acceptance and independent all-row/all-order/disk checks: 5,040 orders / 1,638 endpoints. Adding this option gives closure elimination 1,855 to 1 to 0; no safe family. Sixteen native probes remain UNKNOWN. `UNION-RETURNS.md` |
| Exact checked positive-subgame reuse for the 1,855-state target | 5,617 distinct state/rank facts from accepted source tables; two native partial components and 52 captured projections pass full compiled Atlas acceptance and both full rejection controls. Complete coverage/relocation and every bank row/fact are independently checked. Two phase-zero waves add no full-root return; no bank/backend theorem or safe family. `POSITIVE-BANK.md` |
| Dimensions are 20x10 and declared piece count is seven | Ordinary Bend checker: `Laws.standard_dimensions`, `Laws.standard_piece_count` |
| Empty board is not lost | Ordinary Bend checker: `Laws.empty_not_lost` |
| All seven piece constructors are available in a fresh bag | Ordinary Bend checker: `Laws.full_contains`, by complete case analysis |
| An exhausted bag offers every next piece after refill | Ordinary Bend checker: `Laws.exhausted_refills`, by complete case analysis |
| Every piece/rotation occupies exactly four cells | Ordinary Bend checker: `Laws.shape_cells`, all seven pieces and four rotations |
| Column population through stable compaction | Ordinary Bend checker proves `Laws.filter_column_count`. Retained count plus the population of the column intersected with the row mask equals the original count for every column and mask. |
| Canonical checkerboard populations and translation | Ordinary Bend checker: `Laws.shape_checkerboard_counts` checks both colors for every packed orientation. `Laws.checkerboard_translation` proves the coordinate parity change for arbitrary natural offsets. History-level color accounting remains open. |
| Stored bottom offsets agree with occupied nibbles | Ordinary Bend checker: `Laws.shape_offsets`, all piece/rotation cases |
| Width is 1..4 and exactly the columns below width are occupied | Ordinary Bend checker: `Laws.shape_width` |
| Writing back the window just read preserves the complete board | Ordinary Bend checker: `Laws.window_round_trip`, every `Nat` column and arbitrary ten `U32` columns; writes at indices >=10 are identity |
| All O rotations produce the same complete placement outcome | Ordinary Bend checker: `Laws.o_rotation`, arbitrary board, remaining mask and column |
| Every placement extending past the right wall is rejected | Ordinary Bend checker: `Laws.right_wall`, all pieces/rotations and every offset beyond the first invalid column |
| Every packed shape matches the independent coordinate catalog | Ordinary Bend checker: `Laws.shape_geometry`, all 28 piece/rotation cases; J labels explicitly mapped |
| Full board-and-bag reflection preserves actual online transitions | Ordinary Bend checker: `Laws.reflection_draw`, `reflection_play` and the state, piece, initial-state and spatial laws. `reflection_policy_reply` lifts a successful response selected on the mirrored turn to an actual move. `reflection_policy_orbit_step` transports representative-orbit membership. The representative closure checker is proved sound for physical steps and arbitrary finite legal prefixes, including from `Game.init()` given its orbit membership. A concrete accepting safe set and guaranteed entry remain open. |
| Full-row detection agrees with all ten occupied cells | Ordinary Bend checker: `Laws.full_rows_exact`, arbitrary boards and every `Nat` index; structural word-bit induction |
| Single-row collapse matches structural deletion in every physical column | Ordinary Bend checker: `Laws.collapse_column_exact`, `Laws.collapse_board_exact`, arbitrary words/boards and indices, including identity beyond row 31 |
| A column deletion loses exactly its selected bit; a full row loses ten cells | Ordinary Bend checker: `Laws.collapse_column_count`, `Laws.collapse_full_row_count`; physical structural count, full-row premise only for the ten-cell theorem |
| The actual trailing-zero scan equals the lowest occupied row, selects a set bit when nonzero, and skips no lower bit | Ordinary Bend checker: `Laws.clear_row_index`, `Laws.clear_row_selected`, `Laws.clear_rows_below`; arbitrary U32 masks, zero maps to 32 |
| Updating board and cached full-row mask by the same deletion preserves their agreement | Ordinary Bend checker: `Laws.clear_mask_synchronized`, arbitrary boards and indices; no full-row or reachability premise |
| With sufficient fuel, actual clearing exactly stably filters full rows, leaves none, counts them and conserves all other cells | Ordinary Bend checker: `Laws.clear_exact`, arbitrary raw boards/fuel with explicit physical-count <= fuel premise |
| Actual merge preserves all cells outside its common shifted spawn band | Ordinary Bend checker: `Laws.merge_changes_only_band`, arbitrary boards/raw shapes/indices; a frame theorem; later laws establish the band count, nonoverlap and four-cell addition |
| Merge into a board with no full rows creates at most four full rows, so the actual four-step clear is exact | Ordinary Bend checker: `Laws.merge_line_budget`, `Laws.placement_clearing_exact`; arbitrary raw shapes/indices, with no-prior-full-row premise |
| Optimized column height equals the highest occupied row plus one, or zero for empty | Ordinary Bend checker: `Laws.height_exact`, arbitrary U32 columns including overflow; 33 highest-bit cases with arbitrary lower bits |
| Every column of a non-losing board has height <=20 | Ordinary Bend checker: `Laws.live_column_heights`; `Limits.window_of_live` derives corresponding bounds for all window indices, including padding |
| Actual window placement is old cells OR the common-shift sprite; shifts are bounded by the empty-window value and are >=8 on live boards | Ordinary Bend checker: `Laws.placement_uses_common_shift`, `Laws.landing_shift_upper`, `Laws.live_landing_shift_bounds`; raw shapes covered; canonical cell addition/nonoverlap and discrete path/contact follow from later laws |
| Every canonical piece/rotation keeps all four sprite cells after the actual vertical shift | Ordinary Bend checker: `Laws.translated_piece_cells`, arbitrary input windows including overflow; sprite-only count; legal horizontal fit and live-board disjointness are established separately |
| Accepted draws preserve the board/current piece and consume exactly the requested bit | Ordinary Bend checker: `Laws.draw_effect`, `Laws.accept_present`, `Laws.other_piece_preserved`; arbitrary boards/masks, with nonempty/present premises for acceptance |
| Absent pieces are rejected from nonempty bags; exhausted draws equal fresh draws | Ordinary Bend checker: `Laws.reject_absent`, `Laws.draw_refills` |
| No-full-row clear is identity; successful play reports at most four lines | Ordinary Bend checker: `Laws.clear_no_full` (premise on `Game.full_rows`), `Laws.play_line_bound`; exact row-removal/count correctness is established by subsequent clearing laws |
| Every opening piece/rotation has a safe column-zero drop, four cells, zero lines and six bag members | Ordinary Bend checker: `Laws.opening_drop`, explicit state witnesses; one turn only |
| Loss is exactly any occupied bit in rows 20..31, and play classifies after clearing | Ordinary Bend checker: `Laws.loss_matches_ceiling`, `Laws.clear_before_loss`; pipeline shares the game's merge/full-row/clear primitives |
| Reject false/open/unsafe claims, insufficient fuel, repeated pieces, forged histories and false closure | Eighteen negative controls in `make test`; inputs and diagnostics retained in `artifacts/` |
| Reject broken geometry, bag updates, clearing and loss behavior as well as existing geometric defects | Thirty-four isolated core mutations and 50 certificate/spec mutations, each with a passing pre-mutation control, rejected by relevant proof contracts in `make test`; details in `RULES.md` |
| Any accepted fresh-bag trace and every successful new-game history split exactly in order into complete epochs and a final prefix | Ordinary Bend checker: `Laws.continuous_bag_partition`, `Laws.game_history_bag_partition`; complete segments inherit seven draws and exactly-once accounting; effective endpoint zero maps to 127 without a draw |
| Accepting a finite online return tree gives admitted states, successful actual transitions and targets at reached leaves | Ordinary Bend checker: `Laws.return_tree_sound`; target closure and a concrete all-order continuing witness are not premises or conclusions |
| All 5,040 first-bag orders have a shared-prefix strategy ending exhausted at height <=3 | Computational acceptance by streamed host replay and compiled pure Bend return checker; 1,638 distinct endpoints, whose safety/closure remains unproved; not a literal certificate theorem |
| Every nonempty return program checks identically from exhausted/full masks on the same board | Ordinary Bend checker: `Laws.return_tree_refills`; no acceptance premise/conclusion, and Finish roots intentionally excluded |
| All 25,401,600 first-two-bag order pairs have a composed online strategy ending exhausted at height <=6 | Computational composition audit and compiled Bend acceptance of all selected finite programs; covers every one of the 1,638 first-bag endpoints, but supplies no safe continuation from the larger ending family |
| Exact two-bag candidate frontier has 801,149 complete states | On-disk full-word census of 8,255,520 audited physical leaf records; 44,314,624-byte SQLite table, no closure claim |
| Accepted typed postorder graphs yield a nonempty accepted online return tree with bounded structural depth from the exact requested root | Ordinary Bend checker: `Laws.return_graph_sound`; two literal partial-bag examples, plus three large compiled-Bend graph acceptances. Decoder/host/backend correspondence and native search correctness remain unproved; no closed safe family. See `GRAPH-RETURN.md` |
| Bounded-duration typed return graphs | Four ordinary Bend laws establish nonempty finite-tree soundness at an upper depth bound, exact-to-bounded acceptance inclusion, empty rejection and terminal admission. Two literal early-return partial-bag examples and 7,786 compiled controls pass. Native/serial/parallel/compiled replay passes finite controls including mixed seven/fourteen placements. No graph-linked unfolding/completeness/closure or native/file-mode theorem; `BOUNDED-RETURN.md` |
| Parallel rechecking of complete ranked graph files | Host workers check disjoint row ranges; coordinator requires complete coverage, matching digests and requested root. Serial/parallel positive and binary rejection controls pass. Typed reference-graph soundness is proved; fast host orchestration correspondence is not |
| Every first-bag order has a checked online strategy ending hole-free at height <=4 | Isolated fork plus independent actual-transition/solid-leaf audit: 1,416 endpoints. Compiled Bend accepts the graph directly with SolidBoundary. Solid-target interpretation is proved; all-endpoint continuation and closure remain unproved; `SOLID-BOUNDARY.md` |
| Every ordered pair of bags from actual init has a checked online entry ending exhausted, solid and height at most six | New first-bag policy reaches 1,133 exact starts: 955 original and 178 separately replayed/compiled-Bend-accepted reflected continuations. Every first-bag leaf has a program; path coverage is 25,401,600 pairs. The initial graph also passes compiled Bend Atlas acceptance against exactly those starts. Computational certificate evidence only; later-family closure and literal/kernel/decoder/backend gates remain open; `SOLID-ENTRY.md` |
| Surface-family closure synthesis | 112 sampled later-state continuations pass actual/compiled-Bend replay. D=2 has a checked alternative first-bag entry. A preserved 65-query pilot and phase-fair continuation total 321 queries / 281 checked finite programs; current coverage is 215 READY / 76,098 outstanding states across all five phases. Independent edge/digest/exclusion and actual UNKNOWN controls pass. No closed safe set or synthesis-correctness theorem; `SURFACE-CLOSURE.md` |
| Fresh H=18/D=2 shorter-first and positive-reuse candidate | Six probes / eleven attempts give one checked initial return and five depth-fourteen UNKNOWNs, with no exclusions. Fresh actual/compiled replay of 215 reachable bank positives plus the new initial program gives 216 READY / 76,378 open states. Independent source/endpoint/exact-edge audit passes all 129,430 edges and all five phases; not a closed safe set. Prior H=6 checkpoint remains unchanged; `SURFACE-CLOSURE.md` |
| Phase-fair H=18 continuation on actual reachable obligations | 64 selected roots / 93 attempts give 35 freshly replayed/compiled-Bend-accepted seven-placement programs and 29 fourteen-placement UNKNOWNs. Continued checkpoint: 251 READY / 85,328 NEEDS / 29 UNKNOWN, zero exclusions. Independent audit covers all 85,608 states / 148,172 exact edges and preserves the prior checkpoint. Not safe-family closure; `SURFACE-CLOSURE.md` |
| Bag-boundary bridge components from an actual UNKNOWN root | A checked SolidBoundary18 first leg has 648 non-F endpoints; all are queried once, yielding 228 freshly replayed/compiled-Bend-accepted one-bag components to F and 420 uncertified producer negatives. Two F/bridge-union first-leg queries give producer LOSE, so no composed return is claimed. A checked broader intermediate program supplies 406 hole candidates within the necessary potential bound. Main worklist unchanged; `SURFACE-CLOSURE.md` |
| Endpoint-potential cap budget | Three ordinary Bend laws establish no pruning of valid successful histories within depth/end-cap, exact physical strict comparison, and zero-cap compatibility. A real I placement attains start/end potentials 6/2. Default gates: 103 laws / 23 examples / 84 mutations / eighteen negative controls; no strategy or closure consequence. Private cap-three union applicability/producer remains outside the proof; `RETURN-BUDGET.md` |
| Exact later frontier of the checked two-bag solid entry | 226,027 complete exhausted/normalized solid height-six states; 1,363,335 weighted terminal records account for all 25,401,600 ordered pairs. Exact 44-byte SQLite keys, bounded chunks/page cache, source/table/digest checks, phase-six validation and seven field/format controls pass. This is a computational census, not continuation or closure; `SOLID-ENTRY.md` |
| 1,344 of the 1,416 solid first-bag endpoints have all-order solid height-six continuations | After `28b3c9f9`, proved-cutoff search adds 727 actual-replayed and compiled-Bend-accepted programs. Exact starts/digests are bound by corpus-v8. 72 remain unresolved despite producer-only LOSE reports. Covers 4,738 first-bag orders / 23,879,520 conditional two-bag pairs under the fixed entry policy, not whole-frontier continuation or closure; `POTENTIAL.md` |
| Bounded current-piece sharding and positive-task reuse | Ignored coordinator: 61 new rank-six child programs and ten composed/reflected root programs pass actual replay and compiled Bend checks; five composed-root defects reject on both paths. A complete exact bank of 4,183 rank-six tasks supplies hints only. The solid-target pruning bound is now established; recursive fairness and assembler/decoder/backend proofs remain open; `FAIR-RETURN.md` |
| Solid-target missing-cell potential | Six ordinary Bend laws establish arithmetic/structural overhang, occupied-row commutation, exact physical deficit count in all ten columns, full-row/actual-clear invariance and solid-implies-zero. Four further laws establish actual successful-placement/history bounds, exact strict cutoff and no pruning of successful solid histories within depth. NativeDag uses the proved physical-count cutoff only for solid targets; paired measurements and positive replay pass. Base SWAR correspondence remains open. Nonoverlap/four-cell addition alone are insufficient; `POTENTIAL.md` |
| Exact sharing of the 590 continuation programs | Ignored disk-backed prototype reduces 1,839,441 rows to 929,853; all rewritten actual transitions/target leaves and 590 exact roots pass streamed host replay. Original programs pass compiled Bend individually; merged graph has host acceptance only. Merger/decoder/backend theorems remain open |
| Fast hole-free column test exactly matches a structural floor-prefix predicate; SolidBoundary means all ten prefixes plus exhausted mask/height bound | Ordinary Bend checker: `solid_column_exact`, `solid_boundary_exact`; every raw U32/board/mask and natural height, including wrap/overflow. Actual valid-state admission remains separate |
| Packed game behavior on tested cases | Finite JS-backend comparison against an independent cell oracle: 896 bag cases, 32,599 placements, 10,000 trace steps |
| Native and JS behavior on benchmark trace | Empirical checksum and top-out-count comparison in `make bench` |
| Kernel recheck | Unrun: upstream requires Lean 4.34.0 or prebuilt `BENDTT`; neither available at setup |
| Additional skill lawcheck/broad mutation/statechart tools | Unrun: extra tools are not installed; targeted local mutations do not replace these checks |
| Native exhaustive/differential game coverage and GPU behavior | Unresolved; benchmark trace agreement is narrower than the JS oracle suite |

The checked source is this directory plus the compiler pinned in `toolchain.env`.
Successful commands do not certify any module, predicate or transition absent
from the stated laws. Coordinate catalog correspondence, bag step behavior and
ceiling loss now have explicit proofs, as does exact clearing with sufficient
fuel, and the four-step budget for normalized inputs. Canonical final-sprite
nonoverlap, legal four-cell addition, successful board/bag subset preservation,
whole-play/history conservation, parity and cycle counting are established.
Named-piece no-repeat and complete-bag exactly-once accounting are established;
continuous epoch concatenation, exact game-to-bag projection and automatic complete/partial partition are proved. The
pipeline theorem shares spatial primitives with the executable, so it is not
complete independent engine verification. See `RULES.md` for exact quantifiers,
proof dependencies and limitations.

## Canonical source correspondence

Source inspected: clean Tetris Atlas `main`,
`d3c22f6d6ae6425f4952063235b57966c46a1208`.

| Rust source | Bend representation | Remaining obligation |
|---|---|---|
| `crates/tetris-game/src/config.rs`, `StandardTetris` | Fixed 20x10 dimensions, seven constructors | Formal configuration correspondence |
| `tetris.rs`, `TetrisPiece` and `tetris_piece_data` | Same O/I/S/Z/T/L/J order; geometry-named constants in `Game.shape` | Coordinate model correspondence, metadata and O symmetry proved. Formal bridge to Rust source, including its J labels, remains open |
| `TetrisPieceBagState::{contains,remove,fill}` | Seven-bit membership mask, consumption at `draw`, refill when exhausted | Exact accepted/absent/refilled step behavior proved for arbitrary masks. Whole-sequence bag accounting is proved in Bend; formal Rust phase correspondence remains open |
| `TetrisBoard::{apply_piece_placement,clear_and_collapse_rows,is_lost}` | Column hard drop, bounded clear then overflow test | Ceiling, sequencing and exact Bend clearing after normalized-input merges proved. Final nonoverlap and whole-play/history conservation are proved; next-step contact is now established in Bend; the formal Rust bridge remains open |
| `TetrisGame::{draw_piece,apply_placement}` | Environment chooses the draw; policy receives `Turn`; `TopOut` stops play | Relate the pre-draw `State`/post-draw `Turn` phases to Rust's current-piece/RNG state |

The environment may choose any remaining piece, encompassing every bag ordering;
there is no probabilistic argument. There is no hold or future-piece field.
The core's internal constructors/helpers are not a validator for arbitrary
external data. Initial board/bag validity and successful board/bag subset preservation are now
established. Named-piece complete-bag accounting, exact continuous projection and
automatic complete/partial partition are proved. Formal Rust correspondence remains open. The finite checker validates every listed node.

## Next useful work

1. Integrate the established discrete descent path and local next-step contact
   with the full formal Rust correspondence. Canonical support, legal four-cell
   addition and exact clearing/conservation are established in Bend.
2. Prove correspondence to the canonical Rust engine and extend native backend
   differential coverage beyond the benchmark traces.
3. Find a closed continuation for the 801,149-state two-bag candidate family
   or refine entry/family together; share repeated return obligations in a
   ranked DAG before unfolding another bag. See `NATIVE-RETURN.md`. Finite
   first-bag-to-second-bag continuations are now accepted, but closure is not. Expand beyond the rejected 70-state five-bag return seed using the exact
   existential controllable predecessor (see `FIVE-BAG.md`). Fixed-policy predecessor exactness, finite certificate checking and conditional
   closure/prefix safety are established, without a nonempty accepting witness.
4. Supply a concrete closed-set witness and checked init membership or safe entry
   (M3). A conditional theorem assuming that witness is not the witness.

The requested sequential implementation is recorded in `PROGRESS.md`.
The Bend results now establish exact complete clearing and four-step adequacy,
canonical legal four-cell addition, discrete descent clearance and next-step
contact, successful step/history conservation, parity, five-bag return counting,
and actual successful-history board/bag validity. The cell count is structural;
no unproved general equivalence with Base's SWAR popcount is assumed.

Bag steps consume precisely the requested piece once, preserve the other bits,
and refill only at exhaustion. Successful placement preserves the entire mask.
Every successful new-game history projects to an exact continuous accepted draw
trace and automatically partitions into complete full-to-empty epochs and a
final prefix. Existing epoch laws give length seven and every named piece once
for full segments, with no repeats in prefixes. Ordered partition coverage
permits no lost/reordered draw. Its final mask is the effective pre-draw mask:
zero becomes 127 without another draw. The partition certificate alone is not
a converse trace validator, because those two endpoints normalize identically;
the exact actual-endpoint trace remains a premise. Neither existence of a
partition nor validity of a supplied successful history guarantees extension.

Whole-state equality, selected-policy predecessor exactness, existential
controllable predecessor exactness, all-40-action coverage and finite closed
certificate soundness are established. One fixed table protects all finite
legal prefixes conditionally on acceptance and membership; unavailable prefixes
terminate the Boolean runner as illegal inputs. No nonempty all-order accepting
certificate or initial membership witness is supplied.

Two actual 35-piece/14-line empty-board returns are checked for fixed canonical
and reverse orders. One visible-turn table executes arbitrary repetitions of
either fixed stream, with exact 35n-piece/14n-line progress. The chosen mode stays
fixed; arbitrary order switching/permutations are not covered. Their 70-state
seed is formally rejected by existential predecessor at init. M2/M3 remain open.

All 115 public laws/imports plus twenty-seven example laws, 34 core mutations,
75 certificate/spec mutations, twenty-six rejection controls and the unchanged
JS oracle pass. The runtime remains byte-identical to `167ef832`; the previously
unrun optional gates remain unrun. No Rust code/manifests changed and this
increment is not a merge, so root Cargo/performance gates were not rerun.

The active low-memory/parallel return objective is still open. `return_tree_sound`
now certifies the pure finite-tree checker generically. Parallel search has a
computationally accepted first-bag entry result for all 5,040 orders, ending at
height <=3 with exhausted bags. The 1,638 resulting boards have no closed-policy
or safe-return certificate. Exact two-row first-bag and five-bag empty-return
probes exhausted their declared budgets and remain UNKNOWN. Five new spec
mutations, an online-choice trap, zero-memo complete-bag replay, parallel worker
integration, bounded output/work controls and pure Bend runtime cross-checks
passed. `PARALLEL-RETURN.md` records source identities, commands, memory bounds,
coverage and the distinction from literal theorem/kernel acceptance.

## Validation boundary

Local ordinary proof checking, negative controls and the JS oracle suite passed
on Bend 2.0.40 / Bun 1.3.9. Native timing/checksum results are in ignored
`artifacts/bend-bench/`. The initial extended baseline on Apple M1 Pro,
macOS 26.6.2, Apple clang 21.0.0, single CPU thread/GPU off, measured five runs
of 10,000,000 attempts at 0.263070, 0.258995, 0.257651, 0.261028 and 0.256709
seconds; median throughput was 38.61 million attempts/second. Each matched the
JS workload result `1480284194 562830` (checksum and top-outs). This fixed-cycle,
columns-0..6 workload resets after top-out and establishes only an initial
throughput baseline. The retained JSON includes exact source SHA-256 identities.
Fresh pinned bootstrap and repeat bootstrap, shell/Python syntax checks and the
complete Git diff whitespace check also passed.

The refinement on `perf/bend-kernel` adds six geometric/transition laws while
retaining all starter laws and the ten-word board. `PERFORMANCE.md` records the
new paired measurements and rejected representations. During that experiment,
the original worktree was unchanged. The performance experiment is empirical; its eleven accepted laws
describe its original proof coverage.

The rule-proof extension on `feat/bend-rule-proofs`, based at `167ef832`, adds
eleven laws, for 22 total. The game core is byte-identical, SHA-256
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
Fresh pinned bootstrap, all 22 laws/imports, three original rejection controls,
eleven isolated mutations and the unchanged JS oracle suite pass. Mutation
development exposed a generic helper normalization failure ahead of the intended
absent-piece check; the harness now
copies the full closure, checks each original entry first and uses a concrete
absent-piece control. Rejected attempts remain in ignored artifacts. Python
syntax and Git whitespace checks pass. No performance rerun was performed for
this proof-only change. `RULES.md` describes the exact new claims and open gaps.

At the isolated experiment/proof stage no Rust files/manifests changed and no
merge was performed; root Cargo gates were not run at that stage. Remote CI,
the kernel recheck and the extra skill tools remain unrun. No survival milestone
is claimed.

## Integration into the primary Bend worktree

Kernel commit `167ef832` and rule-proof commit `4b7b0f6e` are consolidated into
`feat/tetris-proofs-bend` in `tetris-proofs-bend`, with the same game digest above.
The separate rule-proof worktree is retired; its branch history is retained.
Its ignored evidence and integration logs are preserved under the primary
worktree's `artifacts/integrated-rule-proofs-4b7b0f6e/`. The kernel experiment
worktree and its timing evidence remain intact. Initial commit `0dd1be04` remains
the benchmark baseline. No proof, runtime, toolchain or validation policy changed
during consolidation; the scoped `AGENTS.md` remains applicable without edits.

Pre-merge default workspace gates passed on the integrated Rust sources:
`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace --no-fail-fast` (including doctests), and
`RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps`.
Clippy and rustdoc emitted permitted long-running constant-evaluation progress
warnings for existing codec graphs; both exited successfully. No Rust source or
manifest changed. Rust/Bend performance benchmarks were not rerun for this
consolidation; the prior measurements remain the performance evidence. The
optional BendTT, external skill-tool and remote-CI gates remain unrun.

The consolidated Bend validation remains `make test`: 22 laws/imports, three
negative controls, eleven mutations and the existing 896 bag cases, 32,599
placements and 10,000 trace steps. No new mathematical claim is introduced.

The native return extension is described in `NATIVE-RETURN.md`. It reuses the
unchanged actual Game.bend, bounded explicit search frames and CPU processes.
Native source checking and integration controls passed; generic checker/refill
proofs remain the formal bridge, while search correctness, file decoders and
compiler-backend correspondence are not formally proved. All selected programs
have independent streamed and compiled Bend acceptance evidence. The composed
entry covers every first-two-bag order pair, with no missing first-bag endpoint,
and yields a larger candidate frontier rather than a safe-set certificate.
The native producer's measured 1.7 MiB RSS and census builder's 36.4 MiB RSS are
component measurements. Whole-pipeline memory and broader native exhaustive
coverage are not asserted. Optional kernel/external/GPU/remote and root merge
checks remain as previously recorded; Game.bend and the toolchain are unchanged.


The ranked graph lane retains a bounded exact-state/depth cache, streams
postorder successful nodes, and verifies successors using 104-byte disk records.
Both former hardest seven-piece starts have accepted graphs with fewer producer
ticks; a direct fourteen-piece / 512m-tick attempt remains UNKNOWN. Graphs can be
larger than decision trees. New integration controls cover cache capacities,
compiled Bend acceptance of a one-bag expansion, fourteen graph/ABI rejection
cases, and work/output exhaustion. `artifacts/dag-return/` retains identities,
positive/failed evidence and component resource logs. Graph-soundness/decoder
formalization and safe-set closure remain open; no new public law or survival
milestone is asserted. Game.bend, pins and prior optional/unrelated gates are
unchanged. All ordinary/native gates are rerun for this increment.


Parallel graph rechecking now uses up to sixteen small-heap CPU workers with
bounded row buffers and disk child lookups. Only complete, digest-bound local
coverage plus the requested root can yield acceptance. Native integration checks
serial/parallel equality, binary defects on both paths, count bounds/capping and
incomplete-coverage rejection. Whole-process RSS still includes runtime heaps;
`NATIVE-RETURN.md` records the synthetic 556,100-row time/memory tradeoff and the
retained failed worker-shutdown attempt. No new survival horizon, closed set,
formal graph/decoder theorem, GPU or root merge validation is asserted. The full
ordinary/native suites pass; kernel source and previously skipped gates are
unchanged. Next: formalize local graph composition and refine a genuinely closed
five-phase target family, rather than treating synthetic replay work as a witness.


Typed graph soundness is now an ordinary Bend theorem, with nonempty progress
and an explicit structural depth bound. `GRAPH-RETURN.md` records exact
quantifiers, separate blind reviews, two literal partial-bag examples, nine new
proof mutations, two new negative controls and three full-bag computational
checks. At that graph checkpoint the totals were 84 public laws / nineteen examples /
34 core and 29 spec mutations / twelve negative controls. The optional adapter materializes
one graph and validates typed scalar bounds; the default parallel verifier keeps
bounded buffers. No literal large-certificate theorem, file/fast-host/backend
proof, certified safe family, additional survival horizon or infinite-play
milestone is asserted. Game.bend and the toolchain remain unchanged; root Cargo,
performance merge, optional kernel/external/GPU/remote gates remain unrun.


The isolated hole-free boundary experiment accepts first-bag entry and five
sampled macrosteps (four from actual endpoints, one arbitrary valid profile).
All thirty-two initial continuation screens exhausted 8m ticks; larger/relaxed
retries accepted those five and leave others UNKNOWN. Height-three entry remains
UNKNOWN at 512m. At that isolated checkpoint the stronger target was not yet in ReturnTarget;
the typed interpretation and production/replay integration are now established below. `SOLID-BOUNDARY.md` distinguishes
solve-only results, replay/audit evidence and the unresolved full continuation/
closure obligation. Tracked game/proof/runtime sources and validation counts
are unchanged from `231c07d2`; no new survival milestone is claimed.


The solid-target increment establishes two more ordinary Bend laws, for 86 public
laws / nineteen examples / 34 core and 33 spec mutations / twelve negative
controls. `SOLID-BOUNDARY.md` states exact raw domains, numerical wrap behavior,
separate valid-state checks and 66,112 independent finite word cases. Explicit
solid native production/replay and seven compiled Bend SolidBoundary graphs
pass, including target-header mismatch rejection. File/fast-host/backend proofs
and safe-family closure remain unresolved. A completed four-worker 1,416-endpoint bounded
screen (590 solve-only WIN / 826 UNKNOWN) is recorded separately under `artifacts/solid-boundary-probe/`; solve-only
results must not count as independently accepted programs. No Game.bend, pin or
Rust changes; optional kernel/external/GPU/remote and unrelated merge/performance
gates remain unrun.


The missing-cell potential foundation adds six checked laws after `b54d6785`.
`POTENTIAL.md` records exact semantics, blind review, proof dependencies, positive
controls, four new spec mutations, two false-claim rejections and finite checks.
The ordinary/default suite passes with the unchanged 10-CPU/60-wall proof gate.
No play/history cutoff theorem is claimed; the reviewed draft statements stay
outside LAWS.bend until discharged. Game.bend and the 617-root finite coverage
are unchanged. Optional kernel/external and unrelated merge gates remain unrun.


After `7bf080da`, four additional ordinary Bend laws discharge the successful
hard-drop decrease, solid-ending history work bound, exact strict cutoff and
at-most-depth cutoff safety. The step proof uses actual above-top geometry, and
a literal engine history attains four in one placement. `POTENTIAL.md` records
the domains, separate blind reviews, module chain, mutations and negative control.
The root now has 96 laws and twenty examples; the default gates also exercise
34 core / 41 spec mutations and fifteen negative controls. Native adoption is
next; 617 accepted roots / 799 unresolved and the closure goal are unchanged.
Optional kernel/external and unrelated merge gates remain unrun.


NativeDag now applies the proved physical-count predicate at positive-depth
solid-target cache misses. Other targets and depth-zero checks are retained;
resource exhaustion remains UNKNOWN. `make test-native-return` passes, including
twelve cutoff/target/equality/exhaustion controls across cache powers 0/1/16,
serial/parallel replay and compiled Bend acceptance. The ordinary proof closure
is unchanged from `28b3c9f9`. `POTENTIAL.md` and `PERFORMANCE.md` record the paired
sixteen-start comparison and all fourteen independently accepted sample programs.
Producer negatives are not negative certificates. Optional kernel/external and
unrelated root merge gates remain unrun; no Game.bend or toolchain change.


The completed proved-cutoff frontier experiment adds 727 independently replayed
and compiled-Bend-accepted programs. Corpus-v8 binds 1,344 accepted / 72 unresolved
roots by exact starts/report/table/acceptance digests. The fixed original entry
covers 4,738 first-bag orders and 23,879,520 conditional two-bag pairs; 302 first-
bag orders still reach uncertified continuations. `POTENTIAL.md` records hashes,
parameters and storage. Producer-only negatives are not impossibility proofs;
whole-frontier continuation, later-family closure and infinite play remain open.


An isolated depth-seven/H=4 initial-entry search restricted terminal membership
to the exact 1,344 checked corpus-v8 starts returned producer LOSE within 32m ticks.
No positive program was accepted, and the negative is not an impossibility proof.
Finite membership controls and corrected source checking pass; the initial
computed-scrutinee rejection is retained. `POTENTIAL.md` records bounds, source
identities and the additional exact subset/composition audit a future positive
would require. Complete entry into checked continuations and closure remain open.


The mirrored-target refinement now supplies complete finite solid entry for all
ordered pairs of bags. `SOLID-ENTRY.md` binds the exact 1,133-start family, initial
Atlas/solid Bend acceptance, all 178 required reflected checks, composition and
defect controls. This discharges finite checked-entry coverage for the new policy;
the old 72-root deficit remains specific to its original policy. Later-family
closure, all five cell-count phases and infinite play remain unresolved.


The next frontier is now concretely enumerated: 226,027 complete states after
two bags, with phase-six occupied-cell counts. `SOLID-ENTRY.md` records the exact
12,992,512-byte database hash, input/source identities, weighted path coverage,
bounded-chunk/8-MiB-page-cache configuration, component RSS and rejection controls.
No third-bag or safe-family certificate follows from enumeration. The next
obligation remains continuation and closure across the required bag phases.


Following c21f949f, closure research now includes a bounded exact-key feedback
worklist, conservative candidate exclusions and parent repair. `SURFACE-CLOSURE.md`
records the sampled third-bag positives, D=1/D=2 predicate probes, stronger entry
audit, 65-query pilot, source hashes, controls and phase-scheduling limitation.
The independently audited result remains OPEN; 50 reachable finite programs and
18,671 outstanding macro states do not prove closure. UNKNOWN is not a loss.


The phase-fair feedback continuation is independently audited OPEN. It preserves
the original pilot, confirms exact edges/target epochs and all five cell phases,
and leaves 76,098 reachable obligations. Four H=18 positive returns are separately
checked; 27 broader-height producer negatives remain uncertified. The next
native producer/file limitation is fixed-duration DAG return. The separate
bounded-duration pure checker is established below; native/file integration must
retain positive progress, exact defaults and all-order infinite-play requirements.
`SURFACE-CLOSURE.md` records source/artifact identities, counts and remaining gates.


## Bounded-duration graph foundation

`BOUNDED-RETURN.md` records the separate checker and four new ordinary laws.
Exact ReturnDag and Game.bend are unchanged. The proof reuses exact graph types,
lookup/transport and tree assembly, preserving actual game transitions, all
available-piece responses, rank descent, target admission and positive progress.
A fresh blind statement review preceded proof construction; it confirmed the
existential finite upper-bound scope and identified graph-linked identity,
completeness and closure as absent conclusions. The new examples are partial bags.

The full `make test` suite passes, followed by a final clean root check after
whitespace cleanup. Raw logs/source identities are retained in
`artifacts/bounded-return-proof/manifest.json`. Optional kernel,
external skill tools, backend/GPU and root Cargo merge gates remain unrun. The original proof increment changed no Rust/native producer or dependency.
The subsequent native/file integration is recorded below; target-family closure
and M2/M3 remain open.


## Bounded native and streamed replay

`BOUNDED-RETURN.md` records the separate untrusted bounded producer, explicit
mode metadata and matching serial/parallel/compiled checks. Exact defaults,
Game.bend and both pure graph checkers remain unchanged. Early admitted target
successes below the root bypass memo insertion; roots still require progress.
Bounded path counts are null, preserving the distinction between finite return
prefixes and full maximum-horizon draw sequences. A separate duration-aware extractor/census is now available below; feedback
synthesis has not yet been adapted.

Final native integration covers twelve bounded small decisions (cache 0/1/16),
six checked positive programs including mixed seven/fourteen-placement branches,
22 rejecting commands and five altered-header error reports; legacy exact
manifests and all prior native/exact controls pass. A failed initial expectation
is retained: the direct depth-fourteen height-six query exhausts 32m ticks and
remains UNKNOWN. Height twenty is only a positive integration fixture. Ordinary
gates remain 100 laws / 22 examples / 80 mutations / seventeen negative controls.
Final source/log/artifact hashes are recorded in `artifacts/bounded-native/manifest.json`
(SHA-256 `eed4d40c7d9d47e4c9ae05eb3a59bd8a2ff6aca27239c486966974f6c16785fa`).
No producer-correctness, completeness, decoder/backend theorem or closed safe
family is supplied. Optional kernel/external tools/GPU/root merge gates remain
unrun. Next prefer shorter returns and independently audit variable-duration
endpoints before applying this lane to the candidate worklist.


## Variable-duration endpoint census

`VARIABLE-FRONTIER.md` records the disk-backed actual-endpoint extractor and
SQLite state/duration census. It requires a matching compiled-Bend acceptance,
replays every stored row, then visits all root-reachable references by a
backwards disk-mark pass. All physical reachable terminal edges are recomputed;
unreachable valid rows do not enter the frontier. Exact 44-byte state identity,
positive legal completion duration and actual cell phase are retained. The
producer, receipt/decoder chain, extractor and database stages remain unproved.

Seven finite fixtures agree with an independent small in-memory DFS oracle.
The script runs 31 commands / nine rejections, including semantic defects with
updated hashes and an invalid unreachable row. The mixed test graph yields
4,041 physical terminal records and 2,783 complete states at durations seven and
fourteen (cell phases eight/six). This is not draw-order multiplicity or a closed
safe family. Buffer settings are 53,248-byte row reads, one-byte disk marks and
4,096-record census batches with an 8 MiB SQLite page cache; no total RSS cap is
claimed. Final default/native gate logs and source/artifact hashes remain under
`artifacts/bounded-frontier/`. No Bend law, game, native producer or dependency
changed. Next integrate shorter-return selection and the actual endpoints into
the candidate worklist. M2/M3 and optional kernel/backend/root merge gates remain
open or unrun as previously documented.


## Shorter-first probes and fresh H=18 worklist

`SURFACE-CLOSURE.md` records the actual same-binary height-six observation:
depth-seven WIN within 483,637 ticks versus direct depth-fourteen UNKNOWN at 32m,
with the same engine/start/target/cache/work allowance. Both positive checking
and duration-aware extraction/census pass. This is a search-ordering example,
not a universal speedup or a new safe-family theorem.

The H=18/D=2 pilot accepts actual init at seven, with 1,160 complete endpoints,
attained height at most eight, and leaves five sampled roots unresolved at
fourteen. A fresh disk-backed candidate integrates 215 newly revalidated old
positive programs, retaining all actual endpoint edges and cell phases. It has
216 finite READY roots / 76,378 open states and zero inherited exclusions.
The independent audit checks all 76,594 states / 129,430 exact edges, and the
prior H=6 checkpoint remains byte-identical. The initial audit's SQLite lock
was a harness issue; corrected sorted streaming comparisons pass.

Research sources/artifacts and the exact checkpoint are bound by
`artifacts/bounded-frontier/research-manifest.json`, SHA-256
`6364c38bd8b70bf30ecbb88d8ed42def9cfd7b1cd23e5265dc17412a63665c2d`.
No tracked Bend, game, native source or proof claim changed after the passing
collector gates. Next query the actual reachable unchecked frontier fairly and
investigate separately checked bag-boundary bridge decomposition for difficult
longer returns. CLOSED/M2/M3, formal stronger-family/decoder/backend bridges and
optional kernel/external-tool/GPU/root merge gates remain open or unrun.


## Phase-fair H=18 search continuation

The preserved reuse checkpoint is continued in a new database, selecting 64
actually reachable outstanding roots fairly across all five phases. Thirty-five
checked finite returns are installed; 29 longer attempts remain UNKNOWN with no
installed edges or exclusions. The new checkpoint has 251 READY / 85,328 NEEDS /
29 UNKNOWN states. Independent selected-root, source/receipt, exact-edge and
phase audits pass all 85,608 states / 148,172 edges. The first launch's missing
binary was a retained harness failure before search, corrected by copying and
verifying the binary; it is not a game result.

`SURFACE-CLOSURE.md` binds the new database and exact evidence manifest. No
tracked Bend/game/native source or public law changed; prior full gates remain
the last relevant source validation. M2/M3 and stronger-family/decoder/backend
proofs remain open, with kernel/external-tool/GPU/root merge gates still unrun.


## Intermediate bridge components and retained unsuccessful retargeting

`SURFACE-CLOSURE.md` records 648 actual intermediate non-F solid roots, 228
checked one-bag components and 420 uncertified producer negatives. Independent
bank/source/receipt/endpoint checks pass. New private union targets with 22 and
228 exact bridge roots typecheck and pass 8,412 finite full-state membership/
target assertions, but both first-leg queries return producer LOSE. No final
composed program is accepted; the original root remains UNKNOWN in the preserved
251-READY / 85,357-open worklist. These outcomes do not refute the game goal.

A broader accepted intermediate Boundary18 program yields 406 hole-containing
endpoints, all unpruned by the existing seven-placement potential bound. Return
to F remains unproved for them. The next first-leg union must admit such holes
while final endpoints still satisfy F. The exact bridge research manifest is
`artifacts/bounded-frontier/bridge-manifest.json`, SHA-256
`b0e93adf40726d3b140b0396bfda726777102d1cb83d647f83bb3bf3147325f2`.
No tracked Bend/game/native source or public law changed. Formal stronger-family,
composition/decoder/backend and closed-family witnesses remain open; optional
kernel/external-tool/GPU/root merge gates remain unrun.


## General endpoint-cap pruning

`RETURN-BUDGET.md` records three new ordinary laws, one actual nonzero-endpoint
example, blind statement review and finite falsification. The proof directly
uses the existing general actual-history inequality and Nat order. Current
full default/native gates pass: 103 laws / 23 examples / 34 core and 50 spec
mutants / eighteen negative controls, with 112,183 new compiled assertions.
Game.bend, old Potential.prunable and canonical NativeDag remain unchanged.
The private F/231-bridge target has maximum potential three, supported by explicit
component values and native/JS predicate controls. Cap-three pruning completes
its previously exhausted query at 18,175,470 ticks with producer LOSE, not an
accepting composed return or a game-loss certificate. Target-cap/fast-membership,
producer and backend bridges remain unproved. Strong safe-family closure, M2/M3
and optional kernel/external-tool/GPU/root merge gates remain open or unrun.


## Finite hole-bridge composition control

The partial-bag fixture in `RETURN-BUDGET.md` accepts a forced O then every
ordering of a full bag, returning to F in eight placements. Its 2,832-row graph
passes actual game and canonical compiled Bend replay; an independent 5,040-order
replay checks 40,320 placements and all 268 endpoints. Four malformed joins reject
on actual and direct compiled-Bend paths. The initial collector metadata rejection
is retained and corrected. No generic composition proof, new-game reachability
of the fixture start, repair of the actual UNKNOWN root or safe-family closure
is claimed. Documentation-only follow-up: ordinary/default/native checks from
`dbbc46f7` remain applicable; optional gates remain unrun.


## Actual-root recovery continuation

`ROOT-RECOVERY.md` records sixteen more actual-replayed/compiled-Bend-accepted
one-bag F components, bringing the separate bridge bank to 247 roots. Independent
input, receipt, endpoint and target audits pass. Both enlarged first-leg searches
are producer-negative only; 545 direct thirteen-placement queries are UNKNOWN.
No actual-root return or policy closure is claimed. The observer supplies hints,
not certified losses; its finite paired/root footer checks pass. The canonical
native gate passes again, public proof sources stay unchanged, and optional
kernel/external/GPU/root merge gates stay unrun. The 251-READY / 85,357-open
checkpoint remains byte-identical and keeps every UNKNOWN obligation open.


## Regional recovery exploration

`REGIONAL-RECOVERY.md` records longer bridge-assisted recovery UNKNOWNs and
rejected guard, larger-cache and terminal-cutoff candidates. A private Bend
regional restriction passes finite direct and global-game controls; all 5,040
first-bag greedy runs survive, while all 128 longer sampled greedy runs get
stuck. Bounded local synthesis at two pressure budgets remains UNKNOWN for both
regions/initial modes, with no closed candidate. Two later ordinary Bend laws
establish the conditional numeric height budgets; the actual Game embedding
and closed controller are still unproved. See `REGIONAL-BUDGET.md`.
Independent regional closure, global refinement, bag/progress accounting and
actual new-game survival remain open. Native gates retain their passing results;
the game, main worklist and skipped optional gates are unchanged.


## Proved regional scalar bounds

`regional_local_height` and `regional_raised_height` establish the two universal
Nat implications in `REGIONAL-BUDGET.md`. One literal example law inhabits and
attains both bounds. Blind statement review, finite falsification, literal
controls and the full default gate pass: 105 public / 24 example laws, 34 core /
55 spec mutants and twenty negative controls. Actual board/trace interpretations,
regional closure, Game refinement and infinite survival remain open. No game,
native source, kernel verdict or original worklist update follows.


## Regional policy repair and floor-hole lead

`REGIONAL-POLICY-SEARCH.md` records 22,700 initial and 5,582 resumed local
expansions, with no exported closed candidate. Structural/source/checkpoint
audits pass, preserving the original runs and global worklist. A suspected
universal floor barrier makes prefix-only clears inadequate after an opening S;
121,200 finite actual-merge controls and two standalone literal Game checks
support investigating it. One literal GameHistory starts at actual init and
first clears row one after the seventh placement. The two local barrier
implications are now established as ordinary Bend laws in `FLOOR-BARRIER.md`.
The complete restricted-history impossibility theorem and any corrected
full-game strategy remain open proof obligations. Numeric proofs are at
`79f400ee`; no new kernel verdict,
actual safe-family closure, game loss certificate or worklist exclusion follows.


## Actual merge floor barrier

`floor_barrier_merge` and `floor_barrier_prefix` establish the exact local
claims in `FLOOR-BARRIER.md` using the existing executable merge and full-row
refinement proofs. Fresh blind review matches the intended scope; finite
falsification and supplemental inhabited/edge literal checks pass. Four new
spec mutations and two negative controls address helper changes and stronger
false readings. Full-history regional impossibility, an all-opening S/Z law,
a replacement closed policy, its actual Game refinement and safe new-game entry
remain open. The prefix-only search should not be continued. All canonical row
clears remain legal; Game/native sources and original worklist are unchanged.
Optional kernel/external-skill/GPU/root merge gates remain unrun.


## Full-game pressure discovery

`FULL-PRESSURE.md` records two compiled computationally accepted seven-placement
online returns, from actual init and the explicit q1 board, covering each
next-bag order. Their terminal pressure contracts are independently audited in
addition to canonical Boundary(17) checking. All canonical clears are retained.
The private initial policy has 1,943 distinct endpoints without complete
continuation coverage; q1 is absent from that census, so the other program
does not close it. Family closure, all five cell phases and complete safe entry
remain open. These programs do not resolve the stronger solid/smooth recovery
query. Public proofs/Game/native sources and the original worklist are unchanged;
prior root/native gates remain applicable and optional unrun gates stay unrun.


## Reachable pressure worklist

`PRESSURE-WORKLIST.md` adds a separately audited queue rooted at init. Forty
queries at eight million ticks accept seventeen new finite programs; ten preserved
sixty-four-million-tick retries yield four more after replay-wrapper recovery.
The current checkpoint has 22 READY / 14,522 NEEDS / 19 UNKNOWN states and 14,626
exact edges, covering all five cell phases. Every state is root-reachable, every
READY edge set equals its bound census, and every positive has canonical compiled
Bend acceptance plus fresh actual-game pressure replay. Three relevant controls
reject an out-of-pressure terminal and omitted queue edges/states with updated
digests/counts. Only four of 1,943 original initial endpoints have continuations
here; complete entry coverage, closure and survival remain open. No producer
negative is promoted. Native gates pass again; public proofs/Game/native sources,
original worklist and unrun optional/kernel/root-merge gates are unchanged.


## Checked parent-policy repair

`PARENT-REPAIR.md` replaces the four expanded first-bag endpoint policies with
finite programs returning at height <=8 and half-deficit <=20. Canonical compiled
Bend checking, strict all-row pressure audit and complete census pass; one root
needs a preserved 64m retry after 8m UNKNOWN. Global admission remains the original
height17/cells40/deficit48 family, checked again at every terminal. A fresh
independent audit reconstructs the selected edge/state sets and root reachability:
five selected programs, 5,411 open states and 5,423 exact edges. Nineteen former
UNKNOWN roots are detached from this partial policy, not declared losing or
blacklisted; every original checkpoint is retained. Smaller frontier counts
reflect changed/unexpanded branches, not a proved reduction in total search cost.
Only four initial endpoints have continuations; complete entry and closure remain
open. Private controls pass; public sources/gates and unrun optional gates are
unchanged. No new universal Bend law or kernel verdict is claimed.


## Uniform height-eight family and alternate ordering

`UNIFORM-PRESSURE.md` fixes height8/cells40/deficit20 at all endpoints and starts
from its checked empty-board entry, freshly reusing three admitted repairs. Forty
phase-rotating queries accept twenty-five new finite programs; fifteen exhaust
16m ticks. Five bounded fourteen-placement/64m retries remain UNKNOWN. A private
score-only producer variant solves two of those five exact roots at the original
seven-placement/16m budget; all positives receive canonical compiled Bend, strict
actual-game replay and complete census checks. A preserved merged checkpoint
has 31 READY / 25,968 NEEDS / 13 UNKNOWN, 26,313 exact edges and all five phases.
Independent reconstruction and fresh replay pass, including missing-edge/state
and false-CLOSED controls with updated hashes/counts. Only four initial endpoints
have continuations; complete entry/closure/survival remain open. No UNKNOWN is
excluded or cached negative. The canonical native suite passes again; public
sources, ordinary proof gates and unrun optional/kernel/root merge gates remain
unchanged. A scoring success on two roots is not a universal performance theorem.


## Normalized height capacity established

`NORMALIZED-CAPACITY.md` records the ordinary universal `9*height` occupancy
bound under actual full-row normalization and maximum-height hypotheses. The
word-view count/full-mask/height bridges are checked against Game; one example
law attains 72/180 at heights 8/20. Fresh blind review, pre-proof falsification,
three new spec mutants, two omitted-premise negatives and full `make test` pass.
Totals are 108 public / 25 examples / 34 core and 62 spec mutants / 24 negatives;
the canonical native suite passes again too. The law is necessary only: it
does not admit every lower-count board, produce a move, or close any family.
Game and unrun optional/kernel/root merge gates are unchanged.


## Three further checked continuations; clear-first probes exhausted

`CONTINUATION-FOLLOWUP.md` records three new same-budget alternate-order returns
and a preserved copied checkpoint: 34 READY / 30,174 NEEDS / 10 UNKNOWN, 30,552
exact edges, zero exclusions. Fresh independent actual-game replay, exact state/
edge reconstruction, provenance checks and updated-digest rejection controls
pass. Only four of 1,943 initial endpoints are continued. Clear-first probes
solve none of ten remaining queried roots at depth7/16m; their checked empty
control is not installed. Three rows in earlier UNKNOWN emissions are unverified
bridge leads only. No UNKNOWN becomes a negative game fact. The capacity
increment's full ordinary/native gates pass; optional/kernel/root merge gates
remain unrun. Complete continuation coverage, safe-family closure and infinite
play remain open; public runtime and all older checkpoints are unchanged.


## Extracted bridges, composition controls and three larger-work returns

`BRIDGE-RETURNS.md` records three independently replayed seven-placement bridge
programs extracted from partial emissions; original root requests remain UNKNOWN.
A private exact-union target and concrete splice controls are validated, including
three eight-placement bridge cases and one direct one-step case. Four altered
certificates are rejected with updated table digests. Three larger-work root
returns use no bridges but pass canonical Bend and original strict endpoint
checks. A preserved copied checkpoint now has 37 READY / 33,693 NEEDS / seven
UNKNOWN, 34,181 exact edges and zero exclusions. Independent complete graph
reconstruction/replay and updated-digest edge/state/CLOSED rejection controls
pass. Only four of 1,943 entry endpoints have continuations. A finite four-worker
producer workload samples about 221 MiB simultaneous combined RSS; checking/
census peaks and hard memory bounds remain unestablished. Structural-equality
timeouts, all exhausted probes and setup/control diagnostics are retained.
Canonical native integration passes again; public proof/Game sources and the
108-law ordinary suite are unchanged. Optional/kernel/root merge gates remain
unrun; complete continuation coverage, closure and infinite play remain open.


## Local response repair retains prior roots and checks seven new continuations

`LOCAL-POLICY-REPAIR.md` records six checked local policy replacements: nine
response edits replace seven exact endpoints without changing parent endpoint
counts or losing known continuation children. Independent paired enumeration
changes only thirty affected component bag orders among 30,240. All seven new
endpoints have checked continuations (five at 16m, two after preserved UNKNOWNs
and separate 64m retries). Six larger full-parent alternatives are retained but
not selected. The fresh checkpoint has 44 READY / 43,794 NEEDS, 44,319 exact edges,
all 37 previous READY roots and zero exclusions. Old UNKNOWN keys are detached
by actual policy changes, never classified losing or filtered at admission.
Fresh independent all-order replay of all 44 components (221,760 order cases),
exact census/edge/state reconstruction and init reachability pass. A fresh
canonical-valid stale policy fails the stronger repair claim; updated-digest
edge/state/CLOSED controls reject too. Native integration passes again; public
proof/Game sources and the 108-law ordinary suite are unchanged. Optional/kernel/
root merge gates remain unrun. Only four of 1,943 initial endpoints are continued;
zero current UNKNOWN labels does not resolve the unexpanded frontier. Full entry,
policy closure, hard pipeline memory bounds and infinite play remain open.


## Complete finite two-bag entry into the current endpoint contract

`STRICT-TWO-BAG-ENTRY.md` records a separate checked initial policy covering all
25,401,600 ordered bag pairs into the height8/half-deficit20 family. The converted
height3 first entry reaches 1,638 exact roots; 1,507 old continuations are actually
converted/replayed and 131 fresh strict searches all succeed at 16m. Canonical
pure Bend accepts every component and the initial entry against the explicit
Atlas of selected starts. Independent all-order component enumeration, exact
root matching and complete SQLite state/edge reconstruction pass. The frontier
has 879,134 phase-six states and 1,653,601 exact edges, with zero missing
continuations. Four converter, four composition and two Atlas controls reject.
Two private subset-target entry searches remain UNKNOWN at 64m; metadata-loader
and premature-audit diagnostics are retained. Native integration passes again;
public proof/Game sources and the 108-law ordinary suite are unchanged. Optional/
kernel/root merge gates remain unrun. The prior 44-program worklist is unchanged
and has no READY root in this new second frontier. Complete finite entry now
meets this contract under the new policy; closed-family safety, subsequent phase
coverage, hard pipeline memory bounds and infinite play remain open.


## Exact auxiliary boundary codec

`BOUNDARY-KEY.md` records six ordinary Bend laws for exhausted height-eight
complete states: exact low bits and fixed column order, both round trips, decoded
range and exact accepting/rejecting pack interface. The logical payload is eighty
bits; a host wire adapter uses ten bytes, with no Bend heap-size claim. A fresh
blind statement reading matched before proof construction. Pre-proof scalar,
state/key and three well-typed mutant controls pass; ten new gate mutations and
two missing-premise negatives reject. Full default/native gates pass: 114 public
/ 25 example laws / 34 core and 72 spec mutants / 26 negatives. Four-worker
compiled wire replay checks all 879,134 frontier states and 1,638 program roots
in 5.18 observed seconds. Source, log and receipt hashes are retained in
`artifacts/boundary-key/proof-delivery.json`; helper drafts, wrong-directory
unfilled-root check and the unselected whole-file-hash exporter are retained.
The selected exporter streams rows and one-MiB hash chunks. This domain permits
raw full rows and rejects actual init's bag127; it is not game admission or safe
family membership. Game, native producers and existing 44-byte production
formats/checkpoints are unchanged. Root/scoped guides and native documentation
were reviewed and need no workflow edit for this auxiliary codec. Optional
kernel/external/root merge gates remain unrun. Closed-family safety, subsequent
phase coverage, hard whole-pipeline memory bounds and infinite play remain open.


## Audited compact copy of the complete two-bag frontier

After codec commit `191f148a`, `BOUNDARY-KEY.md` records a separate ten-byte-key
SQLite copy of all 879,134 states, 1,638 programs and 1,653,601 exact edges.
Every state/program row is tied to the compiled codec wire records. Independent
SQL inverse comparison in both directions preserves all rows and scalar fields;
key widths, database integrity, weights/durations and endpoint joins pass. Four
semantic overlay controls reject missing edge/state, wrong weight and swapped
columns. The copy is 152,580,096 bytes versus 463,589,376 (67.09% smaller).
Construction/audit take 21.79/29.19 observed seconds with 45.70/66.56 MiB process
peak RSS; eight-MiB connection caches, streaming hashes and file-backed temporary
SQL storage are used. Each artifact command has a 180-wall-second cap, separate
from unchanged ordinary proof limits. `artifacts/boundary-key/compact-delivery.json`
binds source/copy, scripts, logs and receipts. Original source hash and all
production formats/checkpoints remain unchanged. This documentation/artifact-only
follow-up retains the passing 114-law ordinary and native gates at `191f148a`;
optional/kernel/root merge gates remain unrun. README, strict entry and codec
docs are updated; RULES and root/scoped/native guides need no further interface
or workflow change. No game speedup, new continuation, safe-family closure or
hard whole-pipeline memory bound follows. Infinite play remains open.


## First checked continuations from the complete compact frontier

`COMPACT-CLOSURE.md` records forty exact old-root hints rechecked against the
current strict endpoint target and thirty-nine new native positives. Forty fresh
roots span all five recorded cell counts, with incoming-incidence and high-deficit
selection; 38 accept at 16m and one more after a preserved UNKNOWN/64m retry. One
root remains UNKNOWN at both budgets. All 79 positives pass fresh canonical
compiled Bend, strict actual replay, complete disk census and independent all-5040
order enumeration (398,160 component cases). All 80,949 endpoint records also
pass compiled codec wire checks. The separate compact worklist retains every
879,134-state source-frontier row and adds 63,213 third-boundary states: 942,347
total, 79 READY / 942,267 NEEDS / one UNKNOWN, with zero exclusions. Independent
reconstruction checks exact initial/new state unions, every edge/program, statuses,
provenance and every original query attempt in both SQL set directions. Three
semantic SQL controls and two exact-root report controls reject; a compiled
raw-state control distinguishes boundary/codec acceptance from half-target
rejection. Its mistaken rank-zero draft is retained and corrected to a positive
incoming rank, without changing checker contracts. Fresh four-worker pipelines
observe 316.70 MiB maximum sampled summed process RSS; this is not a hard bound.
Native integration passes again; public Game/proof/native sources and the passing
114-law ordinary suite at `191f148a` remain unchanged. Optional kernel/external/
GPU/root merge gates remain unrun. `artifacts/compact-closure/manifest.json` binds
all new scripts, data, parameters, attempts, controls, logs and receipts. README,
strict-entry, boundary-key and native research docs are updated; RULES and root/
scoped guides need no interface/workflow change. This is an open partial
continuation worklist, not complete third-bag coverage or a safe-family certificate.
All later phases, full closure and infinite play remain open.


## Next-phase continuations and conditional hard-root responses

The follow-up in `COMPACT-CLOSURE.md` rechecks 31 exact old-root hints in cell
phase four. All pass current strict-target canonical compiled Bend, actual replay,
complete census and independent all-5,040-order enumeration (156,240 cases). The
new checkpoint preserves every prior state/edge/attempt, promotes exactly 31
pending roots and adds 20,219 edges / 13,102 phase-two endpoint states. It has
955,449 states: 110 READY / 955,338 NEEDS / one UNKNOWN, with zero exclusions.
Compiled codec checks cover every new complete endpoint record. Independent
incremental reconstruction, query-budget/provenance checks and semantic omitted-
state/edge/unsupported-READY controls pass. Its first SQL audit grouped UNION
outside the intended EXCEPT set; preserved source/log show the diagnostic. Both
sets are parenthesized before the complete successful rerun; data/claims stay
unchanged. Native integration passes again.

The hard root's 319 outer fair-placement queries use 253,388,415 native ticks:
I/S/T/L supply emitted, canonical-Bend/strict/census/720-order-checked conditional
children (2,880 cases); O/Z/J remain UNKNOWN at 64m each. Three separate thirteen-
placement best-candidate probes also exhaust 64m each. Four partial-bag tasks
retain exact eleven-word keys, stay separate from boundary READY nodes, and do
not settle the root. Actual draw/play origin checks reject a wrong-piece child;
an omitted-J enumerator mutant fails exact coverage. All historical UNKNOWNs
remain intact. The particular root is traced to one final Z response in four
initial bag pairs; sixteen target-valid alternative move codes represent eight
states, but no replacement policy is yet emitted/checked. Other pending states
remain unqueried; this is not a bound on all missing continuations.

`artifacts/compact-closure-followup/manifest.json` binds all exact inputs, source/
checkpoint identities, parameters, programs, partial tasks, queries, controls,
diagnostics and audits. Build/audit process peaks are 53.36/83.41 MiB, with no
new aggregate/hard pipeline memory bound or game speedup claim. README, compact-
closure, native research and strict-entry docs are updated; BoundaryKey, RULES
and root/scoped guides need no interface/workflow changes. Public Game/proof/
native sources and the 114-law ordinary suite at `191f148a` remain unchanged;
optional kernel/external/GPU/root merge gates remain unrun. Required next work
is checked incoming-policy repair or further reachable continuations across the
remaining phases. Full closed-family safety and infinite play remain open.


## Checked incoming-policy repair preserves complete finite entry

`ENTRY-REPAIR.md` records an append-only O-then-Z response repair of the one
second-bag parent reaching the current queried UNKNOWN. Eight last-Z alternatives
all remain UNKNOWN at 16m; 32 of 84 new two-response endpoint candidates receive
fresh 16m queries, six accept and 26 exhaust. All positives pass canonical compiled
Bend, strict actual replay, complete census and independent all-order checks.
Selection prefers an already represented parent endpoint. The chosen continuation
has 1,305 endpoints, with 1,296 new successor states; unselected/exhausted evidence
is retained. The repaired parent appends eight rows to 4,624 unchanged original
rows. Independent paired all-5,040-order replay changes exactly IJTLSOZ/JITLSOZ
(four weighted initial pairs), preserves every other move sequence and all three
READY children, and removes only the old queried endpoint from its endpoint set.

Fresh canonical Bend initial Atlas acceptance and removed-target/wrong-bag
controls pass, with three concurrent sixty-wall-second runtime caps. Independent
full reconstruction rebinds all 1,638 component source/receipt/census identities
and exact endpoint sets, reuses unchanged replay evidence for 1,637 components,
and checks the entire entry union in both SQL directions. All 25,401,600 ordered
bag pairs remain covered; the separate frontier now has 879,133 states / 1,653,600
edges. Every continuation start and actual init remain unchanged. The new worklist
retains all 110 old programs/attempts, adds the chosen continuation and has 956,744
states: 111 READY / 956,633 NEEDS / zero current UNKNOWN labels, with 102,473 edges.
The old UNKNOWN is detached only by the actual policy change, not proved losing
or filtered at admission; its historical attempts and partial programs remain.
Disk reachability from the new complete entry covers every represented state.
Zero UNKNOWN labels does not establish closure, and the old root stays unresolved.

A freshly canonical/strict-valid stale parent fails the stronger repair comparison;
omitted-state/edge/unsupported-closed controls reject too. Every new endpoint
passes compiled codec wire reconstruction. A first Atlas runner stops before
checks because select.py shadows Python's standard module; source/log are retained,
the helper is renamed choose-candidate.py, selection bytes remain unchanged and
the subsequent cases pass. Native integration passes again. Construction/audit
process peaks are 58.81/107.44 MiB; no aggregate/hard pipeline bound or speedup is
claimed. `artifacts/compact-entry-repair/manifest.json` binds all exact sources,
queries, selections, databases, receipts, controls, diagnostics and audits.
README, entry/closure/native research docs and this ledger are updated; root/
scoped guides, RULES and BoundaryKey interfaces need no workflow change. Public
Game/proof/native sources, pin and the 114-law ordinary suite at `191f148a` remain
unchanged. Optional kernel/external/GPU/root merge gates remain unrun. Later
phases, all pending continuations, certified non-losing closure and infinite play
remain open.

The final audit additionally rebinds all 111 selected macro-program witnesses,
matches their exact endpoint/edge unions and derives the entire state union from
their censuses, beyond the prior-database preservation checks. The stronger final
host audit takes 65.96 seconds; this is distinct from per-component subprocess
caps and the unchanged ordinary proof gate. Earlier successful audit source/log
are retained, and the delivery manifest binds the final stronger result.


## Frozen-bank propagation through all bag phases, with exact closure analysis

`BANK-CLOSURE.md` records a frozen 1,910-root / 1,975-hint catalog from accepted
metadata and eleven earlier checkpoints. Four validators add 588 exact reachable
programs, each freshly canonical-Bend/strict/all-order/census checked. Three
waves install 35 phase-two, 27 phase-zero and 526 phase-eight roots, completing
representation of every cell phase alongside the earlier 111 programs. The new
component replays cover 2,963,520 order cases. Iteration reaches a fixed point
only for this frozen catalog: independent audit finds no matching pending root,
not game-policy closure. The repaired complete two-bag entry stays unchanged.

The separate checkpoint has 985,424 states: 699 READY / 984,725 NEEDS, 614,635
exact edges, zero admission exclusions and every prior state/program/attempt.
Independent full reconstruction rebinds all 699 source/receipt/census identities,
reconstructs wave-by-wave promotions, complete state/edge unions, actual phase/
geometry statistics and root reachability from the fixed entry in six rounds.
All 512,750 new root/endpoint frames pass compiled codec checks and exact
source-to-wire binding. Omitted-state/edge/unsupported-closed controls reject.
Native integration passes again.

SQL greatest-fixed-point and independent Python reverse propagation agree that
the largest closed subset for these selected macro-program choices is empty.
Every one of the 699 roots has an exact immediate NEEDS endpoint witness; all
witnesses are independently checked against actual censuses. SCC analysis finds
a 627-root cycle among 73 components, but its uncovered exits prevent universal
closure. Both graph implementations pass abstract positive closed-region and
cycle-with-exit controls. Analysis only changes temporary tables; no game state
is labelled losing or excluded, and other choices/strategies remain open.

Fresh reuse takes 99.18 observed seconds, compiled wire checks 3.44 and final
independent audit 46.81 seconds / 116.70 MiB process peak RSS. No new aggregate/
hard pipeline memory bound or controlled speedup is claimed. Configured limits
are preserved and no stop is hit. Earlier pre-wire/full-audit and pre-SQL-fixture
graph-analysis source/logs are retained beside the final stronger checks. Exact
inputs, receipts, settings, witnesses, controls and resources are bound by
`artifacts/compact-bank-closure/manifest.json`. README, entry-repair and native
research docs are updated; root/scoped guides, RULES and BoundaryKey interfaces
need no workflow edit. Public Game/proof/native sources, toolchain and the 114-law
ordinary suite at `191f148a` remain unchanged. Optional kernel/external/GPU/root
merge gates remain unrun. New continuations, different response choices or reuse
beyond this root-only catalog are required; the observed cycle does not establish
infinite play. Safe-family closure and all pending states remain open.


## Exact-target return probes and conditional suffix repair

`EXACT-TARGET.md` freezes the 699 READY complete states, including the empty
exhausted board, as a candidate target. These are supported finite-return roots,
not certified safe states. Sixteen seven-placement native queries all exhaust
at UNKNOWN under fixed budgets; none is excluded or classified losing. The
private pure Bend exact-membership module typechecks and passes finite
differential checks plus actual native/canonical Atlas positive and budget/
endpoint/bag controls. No universal theorem about that generated lookup is added.

Established computational evidence: two three-placement conditional programs
return to the exact target for all six remaining orders after particular fixed
O,I,S,Z prefixes. Canonical compiled pure Bend explicit Atlas acceptance,
independent all-row/all-order actual replay and disk census agree. Fourteen
independently checked counter-DAGs rule out *any* last-three-placement repair
after the other selected prefixes into this fixed target, covering every legal
draw chosen by the counterstrategy and all forty player move codes. They are
host exhaustive certificates, not new Bend proof terms or boundary-root losing
proofs. Omitted-response, forged-bag and false-refutation controls reject.

Two complete stitched alternatives also pass fresh canonical Bend, strict actual
all-row pressure replay, disk census and all 5,040 orders each. Paired original/
new replay preserves every original row, earlier response and nonselected order;
six additional order cases end in the target. Nevertheless, neither unsupported
endpoint set shrinks: 317 and 655 boards remain. This improvement cannot satisfy
all-order closure. The alternatives remain separate, with no production worklist
change. The 699-program checkpoint, historical UNKNOWN attempts and complete
25,401,600-ordered-pair initial entry stay unchanged and digest-checked.

The final audit and 488-file artifact manifest bind the delivered evidence under
`artifacts/compact-exact-return/`. Native integration passes again. A timed suffix
command reaches 148.08 MiB peak RSS; no aggregate or hard memory guarantee is
claimed. Initial membership-parser failure and pre-certificate positive run are
retained. No public Game/proof/native source, toolchain, dependency or ordinary
proof-limit changes. The passing 114-law ordinary suite at `191f148a` still
applies; optional kernel/external/GPU/root merge gates, decoder/backend proofs
and formal Rust correspondence remain open. Root/scoped guides, ENTRY-REPAIR,
RULES and BoundaryKey interfaces were assessed unchanged. Required next work:
repair more partial states or change earlier responses, then certify complete
policy closure and guaranteed entry. No infinite-play witness is established.


## Earlier-response returns and complete streamed counterstrategies

`EARLIER-RETURN.md` establishes a larger conditional finite return into the same
exact target: after the original O,I,S responses from empty/exhausted bag, a
thirty-row program covers all 24 orders of the remaining four pieces and reaches
eight target states. Canonical compiled pure Bend explicit Atlas acceptance,
independent prefix and all-row/all-order actual replay, endpoint/bag controls and
matching disk census pass. Two producer variants are independently accepted for
this result. No complete initial entry, full-bag return or safe-family claim is
inferred from this particular reveal prefix.

Independent host checks also accept sixteen complete counterstrategies: fifteen
four-placement cases after original O,I,S prefixes, and the five-placement case
after empty's original O/I responses. The latter's first counter-draw is Z; every
legal continuation is forced to lose or exhaust outside this exact target.
A full-bag return policy into this target must avoid that exact earlier response
combination when O,I are drawn first. Other earlier choices, larger targets and
survival elsewhere remain unresolved. These are finite computational negatives
for conditional targets, not new Bend proof terms or losing-state classifications.

Counter records stream to disk with older-node references and all forty response
codes. Four independent replay workers check all 647,667 rows / 25,906,680 move
cases, with exact root/prefix, full range coverage and segment/whole-file binding.
Valid-row and false-marker/forged-bag/missing-response/false-winning-refutation
controls pass. The final audit binds both positive variants, all counter ranges
and hints to source bytes. New partial facts are not installed as production
READY nodes; no admission exclusions or historical-query changes occur.

The full-bag retry remains UNKNOWN at all four selected starts. Its terminal-
memo implementation reaches 2.29 GiB command RSS and is rejected for resource
behavior; the interior-only replacement repeats the same starts/budgets with
179.05 MiB maximum command RSS. Counter replay reaches 93.33 MiB per command.
No aggregate or hard memory bound is claimed. Per-query finite caps, raw results,
rejected versions and incomplete streams are retained. An incomplete counter
stream is never accepted as a global refutation. The 515-file evidence manifest
is under `artifacts/compact-earlier-return/`; the new doc records its digest.

Native integration passes again. Public Game/proof/native sources and toolchain
are unchanged, so the passing 114-law ordinary suite at `191f148a` still applies
with unchanged limits. Optional kernel/external/GPU/root merge gates, formal Rust
correspondence and decoder/backend proofs remain open. Root/scoped guides,
RULES, BoundaryKey, ENTRY-REPAIR and kernel PERFORMANCE were assessed unchanged.
The selected 699-program checkpoint and complete 25,401,600-pair initial entry
retain their exact digests. Required next work remains different earlier
responses or another supported target, complete policy closure, and guaranteed
entry from actual init. The infinite-play objective is not achieved.


## Complete current-piece counterstrategy after the rightmost O opening

`COUNTER-BANK.md` accepts conditional facts from every completed row in an
unfinished stream, without promoting its UNKNOWN root. All 399,912 rows pass
independent actual replay and byte/coverage binding. The extracted 11,813
nonterminal facts use complete state/rank keys; partial-bag bits are preserved.

Seventeen fresh component counterstrategies cover every distinct I-placement
successor after an initial O at R0/column 8. Each covers all five remaining draws
online, under the unchanged Game and exact 699-state target. Independent checks
replay explicit prefixes, directly compare the inherited accepted rows and
check every appended record, including unused records. New replay covers
5,454,470 rows / 218,178,800 move cases. Changed inherited bytes still reject
after rehashing; actual-prefix mismatch and unfinished-root promotion reject.

A separate actual-Game check composes the seventeen roots at the legal I draw,
covering all forty response codes: 34 played codes / seventeen successors, six
invalid codes. The parent state is independently replayed from both actual
init/full bag and empty/exhausted bag. Missing-successor, wrong-child-rank and
wrong-opening-position controls reject. Established finite computational claim:
this O opening cannot force a one-bag return to this exact target. Any such
return policy must choose another O placement when O is first. This is not a
losing-state classification, a refutation of later/larger-target returns, or a
new Bend proof term. Other openings and infinite play remain unresolved.

Two subsequent full-bag retries using 12,100 exact facts remain UNKNOWN at their
budgets. No reflection quotient is assumed by the alternative score order.
Maximum timed-command RSS is 214.34 MiB, and appended-row replay reaches 96.44
MiB; neither is an aggregate or hard memory bound. The physical counter files
total 2,597,630,488 bytes because accepted prefixes are stored repeatedly.
Verification reuse saves work, not those bytes. Finite bounds, complete logs,
proof files, controls and evidence identities are retained under
`artifacts/compact-counter-bank/`; the new document records the manifest digest.

Final audit rebinds all component/range/parent bytes and the immutable production
database and two-bag entry. Native integration passes again. Public Game/proof/
native sources and toolchain remain unchanged; the passing 114-law ordinary
suite at `191f148a` still applies with unchanged limits. Optional kernel/external/
GPU gates, root Cargo/merge checks, formal Rust correspondence and decoder/
backend proofs remain open. Root/scoped guides, RULES, BoundaryKey, kernel
PERFORMANCE, BANK-CLOSURE, EXACT-TARGET and ENTRY-REPAIR were assessed unchanged.
The worklist remains 699 READY / 984,725 NEEDS with no state exclusions or query
rewrites. Required next work remains an online return policy with different
earlier choices or another supported target, complete safe-family closure and
guaranteed entry. The infinite-play objective remains active and unachieved.


## Shared physical counter prefix and second edge constraint

`SHARED-COUNTER.md` establishes the column-0 counterpart through fresh actual
transitions, not reflection. All seventeen I successors after O at R0/column 0
have independently accepted five-placement counterstrategies into the unchanged
exact target. All 5,858,506 appended rows / 234,340,240 move cases pass, with
complete range coverage, prefix/file identity and root/state binding. Actual
I-draw composition covers all forty responses and matches the parent reached
from actual init/full bag and empty/exhausted bag. Missing-component, wrong-rank
and wrong-opening controls reject.

Established computational claim: both tested edge O responses are unavailable
to an online policy guaranteeing one-bag return into this particular target.
At this checkpoint, middle openings remain unresolved. This does not classify
empty losing or resolve other targets/horizons or infinite play. Two subsequent
full-bag retries using 12,101
exact facts remain UNKNOWN. These are host counterstrategy checks using the
compiled pure Bend Game, not new Bend proof terms or kernel verdicts.

One accepted prefix file plus per-branch append files preserve all logical
IDs and full state bits. At equivalent new records, standalone storage is
1,326,784,616 bytes versus 2,683,286,120 with seventeen prefix copies. This batch
does not hit imported facts or reference prefix rows; an explicit valid control
exercises references into the shared file. Self-reference, omitted-response,
false-winning-refutation, wrong-prefix and unfinished-root controls reject.
Finite search/reader bounds and raw observations are recorded; maximum command
RSS is 243.02 MiB and replay 99.17 MiB, without aggregate/hard-bound claims.

The syntax-aborted first launch and first successful audit are preserved beside
the corrected run and stronger final audit. Native integration and final
source/byte/coverage audit pass. The 1,726-file evidence manifest is under
`artifacts/compact-shared-counter/`; the new doc records its digest. Production
database and complete two-bag entry retain exact digests, with no state exclusions
or query rewrites. Root/scoped guides, RULES, BoundaryKey, kernel PERFORMANCE
and earlier entry/closure docs were assessed unchanged. Public sources and
toolchain are unchanged; the passing 114-law ordinary gate at `191f148a` still
applies with unchanged limits. Optional kernel/external/GPU gates, root Cargo/
merge checks, formal Rust correspondence and decoder/backend proofs remain
open. An actual complete return/closure witness and guaranteed entry are still
required; the infinite-play objective remains unachieved.

## Complete first-bag obstruction for the exact continuation target

`FIRST-BAG-OBSTRUCTION.md` completes the seven middle opening columns. All
seventeen distinct I successors per middle O placement have accepted rank-five
counterstrategies. Independent replay checks every appended record: 41,010,958
rows / 1,640,438,320 move cases in 5,120 complete ranges. Actual I-parent
composition covers all forty codes per opening. Combining the seven parents
with the earlier two edges covers all nine O placements, including all 36
played aliases and four invalid codes from actual init. Exhausted-empty and
actual full-bag starts agree. O then I are legal first draws; each later
environment choice follows the current player response, without lookahead.

Established computational negative: for every online policy there is a legal
first bag beginning O,I that loses or ends outside the exact 699-state target,
SHA-256 `74023b9214abfe66d0d965c9ddaa2cd6c4bb0917a5291e1056dd44d4daa0b487`.
This does not refute later entry, larger targets, another closed family or
infinite play. The 699 states themselves remain uncertified safe. Earlier
full-query UNKNOWN reports are preserved; this separate complete certificate
settles their bounded target claim without rewriting their attempt statuses.

Of 119 source tasks, 117 report complete candidates and two time out at UNKNOWN.
Both timeout emissions contain completed roots, receive explicitly derived
untrusted reports and pass the same full independent replay. No producer verdict
is silently upgraded. Recovery framing/start/rank controls and preparation/
composition missing-response, wrong-rank/position/target controls pass/reject as
expected. The first checksum preparation attempt times out at component 86;
source/logs are preserved. The corrected Python physical-hash controller and
unchanged actual semantic reader pass, with sixty-wall component limits intact.

Shared logical IDs and complete state words are unchanged. All 8,694,323,096
raw suffix bytes are retained in 481,185,519 bytes of lossless archives, with
verified decompressed hashes and exact-path restoration. Final audit rebinds
every range/root to those bytes, all controls and the unchanged databases.
Native integration passes again. Private evidence and a complete manifest live
under `artifacts/compact-middle-counter/`; the maintained doc records identities.

Root/scoped guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier entry/
closure docs need no edits: no workflow, public law, codec, kernel or production
policy changes. Passing ordinary 114-law evidence at `191f148a` applies to
unchanged public sources; it is not rerun. Optional kernel/external/GPU gates,
root Cargo/merge checks, formal Rust correspondence and decoder/backend proofs
remain open. The full infinite-play objective remains active. Further entry
search must change target or horizon; a changed target cannot inherit old
negative facts without a fresh proof for that namespace.

## Larger attainable union still requires new continuation policies

`ENTRY-ROOT-UNION.md` checks the exact union of the 1,638 first-bag continuation
starts and 699 later READY roots. Their 482-root overlap gives 1,855 states.
Fresh actual all-row entry replay and canonical compiled Bend Atlas acceptance
cover all 5,040 first-bag orders from actual init into this union. Removing an
actually reached target and changing exhausted bag values to 127 reject.
This changes the target, without reusing negative facts from the smaller one.

All 2,337 recorded programs from the two named banks are rebound to source
reports/tables, compiled receipts, strict audits, censuses and independent
all-order endpoint receipts. Exact endpoint sets match both source databases.
The overlap consists of duplicate table/root policies, leaving 1,855 distinct
policies. Their source-record edge count is 2,268,235 with duplicate options
counted. Each policy has an endpoint outside the entire union, at least 174.
SQL greatest-fixed-point elimination permits choosing any recorded program per
root, yet eliminates every root immediately. Python endpoint subtraction and
2,337 concrete exit witnesses agree; abstract alternative-choice, cycle-exit,
missing-program and empty-endpoint controls pass.

This is a finite obstruction for the recorded programs, not arbitrary moves
from those states. Entry is available for this larger target, but closure and
infinite play remain open. No source worklist or admission rule changes.
The original metadata-ledger lookup failure is retained beside the corrected
explicit ledger binding. Private artifacts and final audit/manifest are under
`artifacts/entry-root-union/`. No new Bend law, term or kernel verdict is claimed.
Public sources/pins and production entry/worklist are unchanged from `2dc70a84`;
the prior native/ordinary checks apply without rerunning. Optional kernel,
external, GPU, root merge, Rust correspondence and decoder/backend gates remain
open. Root/scoped guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier
entry/closure docs were assessed unchanged. Next work needs new response
programs or checked continuations for the external endpoints, followed by
complete closure and guaranteed-entry certification.

## Checked exhausted-empty return, without closure

`UNION-RETURNS.md` converts the previously accepted actual init/full-bag entry
to an empty/exhausted boundary program. All old records remain byte-identical;
one new root changes only bag 127 to zero, keeping moves and references. Actual
draws agree for all seven pieces. Complete compiled canonical graph/explicit
Atlas acceptance and independent actual all-row/all-order replay pass, and disk
census matches all 1,638 endpoints for all 5,040 orders. The report identifies
an untrusted host derivation, followed by checking; no new Bend term is claimed.

A fresh private native target namespace agrees with the exact union set on
59,360 cases. One-piece positive/full rejection and one-tick UNKNOWN controls
pass. All sixteen new seven-placement native queries exhaust their 16m-tick
budgets at UNKNOWN, totaling 66,972,061 actual transitions. Their 367 emitted
rows remain unaccepted, and even the separately settled empty-root query keeps
its original UNKNOWN attempt status. No old negative facts transfer targets.

The first combined Atlas validation times out. Separating complete Atlas calls
retains a passing full positive receipt, but its full endpoint-removal call
times out too. Final controls check an actual reachable rank-one node against
the full original older context: unchanged compiled canonical local checking
accepts the original target and rejects removing its endpoint or forging target
bags. A failed local conjunct invalidates full graph checking; full negative
Atlas verdicts for the large certificate are not claimed. Both failed attempts
and the complete positive receipt are preserved with exact source identities.

Independent final audit checks all identities, endpoint/census equality and
old-bank preservation. Every old option still escapes the union; the new empty
option reaches 1,638 nonempty phase-eight roots. Exact elimination gives
1,855 to 1 to 0, leaving no closed subset under these recorded choices.
The maintained doc records the ignored artifact manifest and resource scope.
No production program, admission rule, worklist or initial two-bag policy is
changed. Fresh native integration passes; public sources/pins and prior ordinary
114-law evidence are unchanged from `7bd87e14`. Ordinary proof limits remain
ten CPU / sixty wall seconds. Optional kernel/external/GPU/root merge gates,
Rust correspondence and file-decoder/backend/search-completeness obligations
remain open. Root/scoped guides, RULES, BoundaryKey, kernel PERFORMANCE and
earlier entry/closure docs were assessed unchanged. New supported continuations
and complete closure remain necessary for the active infinite-play objective.

## Exact positive facts and preserved partial computation

`POSITIVE-BANK.md` admits positive subgames only after complete canonical
compiled Bend Atlas acceptance and independent actual all-row/all-order checks.
Two native UNKNOWN streams retain 367 completed rows; separate rank-two/rank-
five component reports pass full acceptance and both rejection controls. The
original whole roots, report statuses and absent winning-table fields remain
unchanged. The first bank has 5,677 physical rows / 5,339 complete state/rank
facts, including the checked empty-root program. No negative facts transfer.

Bounded four-worker host discovery schedules the 27 phase-zero roots, where
the bank's observed cell phases can apply. Two unhinted comparisons and a
one-transition control complete the first 30-query wave: only known empty
reuse, 29 UNKNOWNs, 448,000,001 transitions. A separate positive-emitting
version repeats four terminal queries for a new capture purpose; search
statistics/outcomes agree, and 1,517 complete rows are retained. Fifty-two
maximal projections cover all those rows and pass full compiled canonical
Atlas acceptance, actual replay and both complete rejection controls.

The expanded bank has 7,194 physical rows / 5,617 distinct facts. Independent
source/byte/coverage binding and actual all-bank replay check every fact and
reference; full/exhausted masks remain distinct. An accepted control plus
self-reference, wrong-fact-bag, missing-full-mask-fact and legal-outside-target
mutations pass/reject as expected. The second 27-query wave again reuses only
known empty and leaves 26 UNKNOWNs after 416m transitions. Its 236 emitted rows
remain unaccepted. Partial-state certificates are not new full-root guarantees.

Final audit rebinds the full component calls, original UNKNOWNs, complete
capture coverage, relocated words/references, both banks, finite query bounds,
semantic controls and unchanged source/database identities. Private evidence
and its manifest are under `artifacts/union-positive-bank/`. The initial audit
is retained beside the final version that additionally binds fresh native
integration. Public Game/proof/native sources/pins are unchanged from
`5667d4cf`; ordinary 114-law evidence applies without rerun and ten-CPU /
sixty-wall proof limits stay unchanged. Optional kernel/external/GPU/root merge
gates, Rust correspondence, decoder/backend, bank/relocation and search-
completeness proofs remain open. Root/scoped guides, RULES, BoundaryKey, kernel
PERFORMANCE and earlier entry/closure docs were assessed unchanged. Complete
closure across all five phases and guaranteed entry are still required; the
infinite-play objective remains active and unachieved.

## External exact target and monotone continuation coverage

`EXTERNAL-TARGET.md` freezes all discovered states plus initial continuation
starts as 986,580 exact exhausted/height-eight states. The read-only SQL lookup
uses an eight-MiB page cache, no mmap and complete bag/word guards before ten-
byte key construction. Exact SQL set equality, all stored-member lookups, ten
negative controls and write rejection pass. The initial set-comparison grouping
failure is preserved beside the corrected build. Old/new target identities
remain separate, and complete old-target inclusion is verified before reuse.
Earlier compiled actual-init entry into the old target therefore supplies
finite entry into this candidate, not into a certified safe family.

A four-worker pilot queries two pending roots in each phase. One phase-eight
root yields a 3,924-row online program after 3,294,240 Game transitions. Actual
all-row/all-order replay covers 5,040 orders and 1,427 exact leaves. Independent
Python SQL membership and complete canonical compiled Bend acceptance against
that exact small leaf Atlas pass; full removed-leaf/wrong-bag controls reject.
No million-entry Atlas list is constructed. Standard Boundary acceptance,
strict-target enumeration and complete disk census agree on the same leaves.
Nine pending queries stay UNKNOWN at the wall cap with no final transition
counts; their retained partial data is not promoted. Controls verify known
empty reuse, a genuine one-piece return and one-transition UNKNOWN progress.

The accepted program has truthful host-export provenance and explicit external,
Boundary and strict-target receipts. A separate source-bound checkpoint promotes
only its root: 700 READY / 984,724 NEEDS, 616,062 edges and zero new states.
All old states/geometry/entry flags/programs/edges/attempts and complete two-bag
entry remain intact; one new checked attempt is appended. Concrete witnesses
show every selected program still has an unresolved exit, leaving no nonempty
closed subset under those choices. No state is classified losing or excluded.

Final independent audit reconstructs target equality, entry inclusion,
certificate bytes, exact leaf/census membership, monotone checkpoint deltas and
closure witnesses. Evidence/manifest are under `artifacts/external-exact-return/`.
Scoped agent guidance records this external-target validation/provenance path;
root guidance, RULES, BoundaryKey and kernel PERFORMANCE need no edit. Public
Game/proof/native sources and pins are unchanged from `59374db0`; fresh native
integration passes and prior ordinary 114-law evidence applies without rerun.
Limits stay ten CPU / sixty wall seconds. Optional kernel/external/GPU/root
merge gates, Rust correspondence, host-codec/SQL orchestration, decoder/backend
and search-completeness proofs remain open. Complete closure and guaranteed
safe entry are still required for the active infinite-play objective.


## Phase-eight subgame reuse and nine additional continuations

`PHASE-REUSE.md` reuses exact checked subgames from the previous phase-eight
program against the unchanged 986,580-state SQL target. Every imported row is
reconstructed and freshly actual-replayed: 3,924 rows / 3,813 distinct exact
rank/full-state facts. Thirty represented pending bottom-row roots are queried
with four workers, bounded memo/positive structures and the existing sixty-wall
query cap. Nine finish; 21 remain UNKNOWN without final transition/RSS counts.
This regional experiment is not an all-phase or search-completeness result.

All nine complete programs pass full canonical compiled Bend acceptance into
their exact leaf Atlas and both full rejection controls, independent all-row/
all-order Game replay and full-word Python SQL inclusion. Standard Boundary
acceptance, strict-target enumeration and disk census also pass. Each program
covers 5,040 orders; total stored rows are 38,343. Positive reuse is observed,
but no paired speedup for reuse is established.

An isolated monotone checkpoint has 709 READY / 984,715 NEEDS, 629,599 edges
and zero new states. Its SHA-256 is
`b93e71d1b369e66e8344ae409f76ab7576370c7e9ffa37437007aaa22ff81b4f`.
The nine roots add 13,537 exact parent/endpoint edges; every child was already
represented. All old state metadata, programs, edges and attempts remain;
nine checked attempts are appended. Eighteen old programs reach newly supported
roots, but every selected program still has an unsupported exit. Exact closure
witnesses eliminate all 709 in one round, so no safe family is established.
The old checkpoint, frozen target and complete initial entry remain unchanged.

A bounded 8,192-entry membership cache passes complete stored-member and finite
negative/eviction/alias controls. Fixed-workload ABBA produces identical accepted
certificates but the cached median is slower; regional searches disable it.
One cached run reports 2.27 GiB peak RSS despite its entry cap. Completed
uncached regional searches peak at 127.53 MiB individually; killed jobs and
aggregate concurrent memory remain unmeasured. No hard pipeline memory theorem
or causal leak diagnosis is claimed.

Independent delivery and resource audits pass; the retained 461-file manifest
is described in `PHASE-REUSE.md`. Public Game/proof/native sources and pins are
unchanged from `20b5b0c1`, so prior ordinary 114-law/native evidence applies
without rerun. Limits remain ten CPU / sixty wall seconds. Optional kernel,
external-skill, GPU and root Cargo/merge gates remain unrun. Formal Rust,
host-codec/SQL, decoder/backend and search-completeness bridges remain open.
Further work needs new continuations or response choices across all five phases,
complete closure and guaranteed safe entry for the infinite-play objective.

## Bounded structural component selection and a further return

`BANK-FOLD.md` preserves the 8,192 imported-row cap while expanding to 6,952
rows / 6,841 exact state/rank facts. All added rows have exact finite structural
equivalence checks against accepted sources and complete coverage by 21 freshly
actual-replayed, independently SQL-checked, canonical compiled Bend accepted
five-piece projections, each with both full rejection controls. First-step
rank-six relevance is absent in the complete source tables; the selected deeper
contexts are heuristic candidates, not settled adversarial obligations.

One revisited bottom-row root, holes six/eight, passes complete 5,040-order
replay and canonical leaf-Atlas/rejection checks, SQL inclusion, standard
Boundary acceptance, strict-target enumeration and matching census. Its 1,289
endpoints are already represented. Separate checkpoint: 710 READY / 984,714
NEEDS, 630,888 edges, zero new states. All old state metadata/programs/edges/
attempts and entry are preserved; one accepted attempt is appended. Twenty
new searches remain UNKNOWN. Exact witnesses eliminate all 710 selected
programs in one closure round; no safe family is established.

Seventy earlier raw rank-six candidates match actual first-step states; three
roots have six candidate current-piece responses, missing J. These remain
unaccepted until complete replay, SQL inclusion, canonical acceptance and
controls pass. Their original whole-query UNKNOWNs remain unchanged.

Final audit passes, including component coverage, source/receipt identities,
checkpoint preservation and closure. Premature follow-on dependency errors are
retained beside the ordered successful rerun. Completed winning-producer RSS
is 178.06 MiB; killed and aggregate/hard memory remain unmeasured. Public
Game/proof/native sources and pins are unchanged from `d962f8b9`; prior ordinary
114-law/native evidence applies without rerun. Optional kernel/external/GPU/root
merge gates and Rust/host/decoder/backend/completeness bridges remain open.

## Checked captured responses and complete current-piece coverage

`CURRENT-PIECE.md` independently accepts eighteen specified first responses
from three immutable UNKNOWN attempts. Each has a complete six-piece strategy
covering all 720 remaining orders, actual all-row/all-order replay, independent
SQL leaf inclusion, full canonical compiled Bend acceptance and both complete
rejection controls. Exact source-prefix/suffix reconstruction and every copied
reference are checked. Separate replay covers all 12,672 imported rows and
eighteen actual first placements; invalid-first-move and forged-bag controls
reject. The three banks contain 3,903 / 4,494 / 4,275 rows, below existing caps.

Fresh search finds J responses and produces three new full seven-choice
programs. Each independently passes all 5,040 orders, full canonical leaf-Atlas
acceptance and both rejection controls, SQL inclusion, standard Boundary
acceptance, strict-target enumeration and matching disk census. The 4,420
parent/endpoint edges all lead to existing states. A separate monotone copy
reaches 713 READY / 984,711 NEEDS, 635,308 edges, zero new states. All old state
metadata/programs/edges/attempts and entry remain; three checked attempts are
appended. Fourteen older programs reach newly supported roots, but witnesses
eliminate all 713 selected programs in one closure round. Infinite play and
complete safe-family closure across all phases remain open.

The earlier attempts keep their UNKNOWN status, distinguished from the later
certificates settling these finite claims. Fifty-two other raw inventoried
components remain unaccepted. Fresh candidate checks do not establish a new
literal/kernel or host/file/backend theorem. Peak completed command RSS is
134.58 MiB; aggregate/hard memory remains unmeasured. The retained directory-
guard failure is corrected without overwriting prepared data. Final audit and
manifest pass. Public Game/proof/native sources and pins are unchanged from
`e8b0a54b`; prior ordinary 114-law/native evidence applies without rerun.
Optional kernel/external/GPU/root merge gates and formal Rust/host/decoder/
backend/completeness bridges remain open, with unchanged ordinary limits.

## High-incoming phase-six obligations and exact membership acceleration

`PHASE-SIX.md` freezes four phase-six NEEDS roots with 136/132/132/130 incoming
selected programs. Eighty old source tables are scanned one at a time; selection
retains 3,655 headers and caches two tables. Twenty-five root-reachable subgame
projections pass fresh complete actual replay, independent SQL inclusion, full
canonical compiled Bend leaf-Atlas acceptance and both full rejection controls.
All copied bank rows/references and relevance witnesses are checked. Relevance
paths do not supply a policy with future information.

A fixed 2 MiB prefilter is built from the exact frozen SQL family. Every possible
hit still uses SQL. All 986,580 stored members, 10,000 finite differential cases
with 24 SQL-rejected false positives, seven invalid-input guards and corrupted-
file rejection pass. Independent Python reconstruction matches every bit.
Equal-certificate ABBA makes the same 3,294,240 Game calls per run and changes
median full search time from 21.053 to 2.795 seconds. This is one workload's
7.53x improvement, not a universal or kernel speedup theorem.

The four initial sixteen-million-call queries remain UNKNOWN with complete
counters. Three emitted O/I/S responses from one query pass full fresh 720-order
checks before reuse. A separate 32m-call-budget feedback experiment, with all
wall/retained-entry/proof-checker limits unchanged, finds a full return after
13,122,360 calls. Its 4,514 rows / 5,040 orders / 1,120 distinct leaves pass full
actual/SQL/canonical acceptance, both full controls, standard Boundary/strict
enumeration and matching census. The new phase-six root supports 132 old parents.

An isolated copy reaches 714 READY / 984,710 NEEDS and 636,428 edges, adding
1,120 parent/endpoint edges and zero states. All old metadata/programs/edges/
attempts and initial entry remain; one checked attempt is appended. Exact
witnesses eliminate all 714 selected programs in one round. The initial UNKNOWN
attempt is preserved separately from the later certificate; no state is excluded.
Full all-phase closure and guaranteed safe entry remain open.

The helper-module import failure is retained and corrected without altering
selected inputs. Final audit and manifest pass; maximum completed command RSS
is 228.73 MiB, with aggregate/hard memory unproved. Public Game/proof/native
sources and pins are unchanged from `d4cf18cd`; prior ordinary 114-law/native
evidence applies without rerun. Ordinary ten-CPU/sixty-wall limits remain.
Optional kernel/external/GPU/root merge gates and formal Rust/host/file/decoder/
backend/completeness bridges remain open.


## Reflected 120-cell second-rank audit

Both completed inverse ranks passed the independent audit across 258
partitions. Fourteen masks have complete tables. For the L/J-only mask,
the checked pressure-148 rows and inherited lower rows exceed the combined
cap. The forward checker can use that outer layer at pressure 148 only.
It leaves a branch to normal game search when its verified lookup tables
do not cover the required mask and pressure. The three earlier pressure
tiers were re-audited and their inputs were sealed for this run. Forward
receipt smoke controls passed. The rank-five, opening-prefix and live
forward checks are still pending. A closed policy and guaranteed access
from the initial state remain open. See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).


## Checked composition of reflected policy shards

`Laws.policy_shards_join` composes per-shard checks against one shared exact
representative set. The coverage check requires every orbit in that set to
have a local controller. The step and prefix laws prove that the first
matching shard plays safely, including when its local representative is
mirrored or its successor belongs to a different shard. The new-game law
applies this to `Game.init()` given initial orbit membership.

The ordinary checker and proof controls passed. The four examples check
a local reply across a shard boundary, reflected dispatch to a later shard,
an uncovered representative and a shard with missing replies. The targeted
mutations that skip coverage or local checks were rejected. The full suite
and optional BendTT check were skipped for this change. The distributed
checker still needs a concrete accepting policy and a verified artifact
reader to apply these laws to generated shards.

## Deeper retry of the unresolved 130-cell starts

The recovered full-bag receipts bind all 256 open starts to exact carrier
words and opening schedules. Among them, 20 have three successful opening
draws in the last receipt, 92 have two and 144 have none. The input audit
covers 32 disjoint requests and rejects a stale plan digest. The queued
four-worker retry keeps the exact target and gives each opening up to two
million placement probes. Its Game queries and compiled Bend acceptance
are pending. See
[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md).

## Recover the L/J constraint at pressure 148

The independent audit has completed through rank three. A bounded
SQLite merge verifies the complete T/L/J partition payload after the
in-memory row cap, recovering an upper bound of 803,434 rows. The compact
in-memory L/J lookup accepts the two complete components and passed
exact membership controls on all 733,272 stored boards and the same
number of single-bit probes. The queued required-draw check will use the
lookup to tighten the S/L/J and T/L/J bounds. It compares with the existing
index in the reverse placement order. No additional safe set, concrete
return, or guaranteed entry follows from the recovered bounds.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#recover-the-capped-lj-lookup).

## Ranked entry into a sharded recurring policy

The entry checker requires each current orbit to have a local controller
and every legal draw to take it to the next frontier. The soundness proof
uses the actual Game draw to distinguish rejection by the bag from an
invalid move. With enough legal draws, the checked controller reaches a
member of the recurring set. The new-game theorem joins this entry to
the checked recurring policy.

The ordinary checker, proof controls and two targeted mutations passed.
The full suite and optional BendTT check were skipped for this change.
An accepting certificate from the actual new game and a concrete
sharded closed set remain open. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#compose-entry-with-recurring-closure).

## Audited 120-cell prefix upper bound and actual first-bag fixture

The complete inverse and prefix audits pass. Exactly 134,886 rows
remain in the necessary I/O opening carrier. The first forward launch
found a stale positive-control tier and exited before classifying a
start. The original control input is restored and the repaired runner
passes full input checks. Its Game queries are queued.

The checked historical first-bag witness is now bound to a candidate
ranked entry fixture over reflected orbits. Compile and interface
checks passed. Full compiled acceptance and replay through the new
fixture are pending. The earlier actual first-bag evidence still applies
to the unchanged original policy. Guaranteed access to a recurring
closed set remains open. See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Five more certified handoffs and the recovered L/J check

The deeper 130-cell retry certifies five more first-to-next-boundary
policies, independently verifies 59 further exclusions and leaves
192 starts open. The new programs pass compiled Bend, independent
complete-bag replay and the three acceptance controls. The new
phase-two target has 20 physical states once the five new reflected
programs pass acceptance. See [EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md).

The required-draw recheck on the S/L/J and T/L/J suffixes passes in
both move orders and yields tightened upper bounds. The repaired
120-cell forward sweep is running. The ranked first-bag fixture
needs the rerun after the corrected host `Turn` serialization.
No closed safe set or guaranteed empty-board entry is established.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Sample a fixed-triple screen for the reflected 120-cell carrier

Both move orders verify 359 fixed-prefix exclusions on the first
1,024 starts, including 124 starts still open in the full-bag receipts.
The union of those two checked samples excludes 503 starts. The
remaining starts and any unsampled starts retain their prior status.
The full fixed-triple pass is prepared. The active Game workers were
drained at a shard boundary so the ranked first-bag and 20-state
phase-two checks can use the same four worker slots. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#test-fixed-triples-before-full-bag-search).

## Exclusion into the 20-state target and the sharded first-bag replay

The expanded phase-two check accepts five reflected one-bag policies,
audits all 31 remaining-mask layers and excludes every one of the 22,669
starts in the necessary I/L carrier. The rank-five layer and carrier
match those of the ten-state target. The result excludes this one-bag
handoff and leaves the full closed-set objective open. See
[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md).

Actual compiled Bend sharded entry reaches one of the supplied target
orbits on every first-bag order. Whole-certificate acceptance and its
corruption controls time out on the structural comparator. The native
prototype reduces comparison CPU on the fixed sample but exceeds the
ordinary proof gate. The unchanged structural comparator passes
`make check`. The optimized runtime fixture experiment and full
fixed-triple sweep are queued. The full test suite and optional BendTT
check were skipped. See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Complete the native first-bag experiment and prioritize prefix exclusions

The frozen native-equality fixture accepts its complete ranked entry
certificate. Replay covers all 5,040 first-bag orders from actual init
and reaches 1,628 physical endpoints. Missing-reply and incorrect-bag
controls reject. The native comparator alone exceeded the main proof
entry's CPU gate. The combined change below admits the native
comparator. The finite-frontier scope is unchanged.

The 120-cell fixed-triple screen is running. The audited forward
checkpoint preserves 791 exclusions and 3,049 open starts. Input
controls check disjoint selection and prefix/forward reconciliation.
The next full-bag pass is queued for unqueried screen survivors.
No recurring closed set or guaranteed access into one is established.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Native exact equality and early policy lookup

Native exact column comparison now passes the ordinary proof gate
with early exit in state membership and reply lookup. New Bend2 laws
cover complete membership and first-match priority. The exact word
proof covers every bit. The observed lookup throughput improvement
is scoped to the finite first-bag sample.

The ordinary four-entry gate, proof controls and targeted mutations
pass. The full suite and optional BendTT check were skipped. A
complete recurring policy certificate still needs concrete evidence.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#check-native-word-equality-and-stop-at-the-first-match).

## Recurring return banks and the reconciled fixed-triple carrier

A closed return bank now supplies a new-game survival theorem when
paired with a checked finite entry tree from actual init. Each local
tree must answer every available draw, make progress and terminate
in the same bank. Ordinary Bend and the negative controls pass.
A concrete bank and initial entry, an executable shared-DAG lift,
the full suite and the optional BendTT gate remain open.

The full reflected 120-cell prefix audit excludes 94,730 starts
after combining both sets of receipts. Of the remaining 40,156,
1,734 retain a prior UNKNOWN and the other 38,422 enter the running
filtered full-bag pass. The exclusion is scoped to the tested target.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Direct checked return-graph cursors

Accepted return DAGs now expose a checked cursor at the requested
state and rank. A cursor move follows the actual selected edge into
a checked lower-rank cursor or the exact target. The ordinary four-entry
checker, proof controls and two targeted mutations pass. The full
suite and optional BendTT check were skipped. The later graph-bank
laws compose these cursors. Disk-reader correspondence is open.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

At the checked filtered-search checkpoint, 2,816 of the 38,422
previously unqueried 120-cell starts have receipts: 1,020 exclusions
and 1,796 open results. The four-worker pass is still running.

## Recurring execution with shared return graphs

The Bend2 graph-bank theorem composes an accepted entry graph with
a closed set of graph programs. Restart binds a checked graph root
to the actual successor state. The same executor handles both entry
and recurrence without tree expansion. Ordinary proofs, four
examples and both targeted mutation checks pass. The full suite and
optional BendTT check were skipped. The concrete closed bank and
disk-backed reader proof remain open.

The filtered 120-cell search now has 4,608 checked starts from its
38,422-start cohort, with 1,856 exclusions and 2,752 open results.
No positive certificate exists in this checked slice. Four workers
continue the pass. See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Shared return-row validation and remapping

The Bend2 shared-table checker proves bank closure after one graph
check plus exact root matches. A block-join theorem allows separate
workers to produce checks against the same immutable older suffix
and target. Ordinary checking and both targeted mutation checks
pass. The full suite and optional BendTT gate were skipped.
Disk-backed reader correspondence and an actual closed bank remain
open.

An independent audit maps ten accepted finite programs from 2,090
source rows to 2,070 shared rows and verifies every exact rewritten
reference. Compiled input binding passes and the full check is
queued. The separate filtered search has checked 6,912 starts,
with 2,649 exclusions and 4,263 still open. The four-worker pass
continues. See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md).

## Prove cursor lookup by row position

Bend2 proves that on a checked table a positive in-range ID selects
the exact same row and older suffix as the corresponding list slot.
A fixed-buffer host audit of the remapped fixture checks 2,070 rows
and 6,228 positioned references against the fixed-width format.
Full compiled game replay of that table is queued. The general byte
decoder and file reader correspondence and a certified recurring
bank remain open.

`make check test-proof-cases test-proof-entries` and three isolated
mutations pass. The mutations reject dropping the selected row,
dropping the older rows on descent, and changing the 104-byte stride.
The full suite and optional BendTT check were skipped.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#address-checked-rows-by-position).

## Recheck closure with all twenty phase-zero handoffs

The reflected policy catalog now includes all twenty independently
accepted handoffs. Projection and physical-board elimination agree on
the empty fixed point. All twenty survive the first four pruning
rounds. The catalog check is scoped to the stored policies.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#admit-the-twenty-checked-phase-zero-handoffs).

The 130-cell receipts identify four open starts with partial
solutions for all opening pieces except Z. The bound input checks
pass and the deeper retry is queued behind the current Game workers.
See [EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#prioritize-the-four-single-draw-gaps).
The full and optional proof suites were skipped for this documentation
change. A certified recurring bank and guaranteed entry remain open.

## Check the complete final-round target from phase two

The final pruning layer now has a digest-bound physical target
with 128 boards from all 64 reflection classes. A queued full-height
search covers the union of both earlier handoff families. Seed
binding and three input controls pass. The inverse and forward
enumerations remain pending. The full and optional Bend suites
were skipped for this documentation change. A recurring set and
guaranteed entry from empty remain open.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#search-for-entry-into-all-final-round-boards).

## Certify the four prioritized Z-first routes

The bounded retry completes four previously unknown 130-cell
handoffs. Each passes compiled Bend, independent Game replay
on all 5,040 orders and all three acceptance controls. The
120-cell sweep resumes after the checkpoint. Four independent
reflection checks are pending before these routes enter an
enlarged target. The full and optional Bend suites were skipped.
Guaranteed recurring play from empty remains open.
See [EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#verify-all-four-complete-policies).

## Verify nine more handoffs and widen the entry search

Four reflected Z-first programs pass independent replay. The
28-handoff reflected catalog still prunes to empty, with 136
physical boards in the last nonempty round. The nine-original
S/Z retry passes compiled acceptance, independent all-order
replay and all scoped rejection controls. Nine reflected
programs independently pass. The running full-height inverse
check for the combined 154-board target has a capped rank-two
mask. Complete coverage remains open. The full and optional
Bend suites were skipped. Guaranteed recurring play from empty
remains open.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#enlarge-the-target-after-the-z-s-retries).

## Check the full final layer and recover T/J

The catalog admits all 46 physical handoffs and still prunes to
empty. The 154-board inverse target equals its last nonempty round.
The checked T/J recovery reuses exact audited inputs and agrees in
both enumerators. All 31 suffix masks pass, and both move orders
exclude all 34,913 candidates. Any certified recurring set needs
a phase-zero board outside the current 154-board target. The
smaller queued check is covered by inclusion. A further 12-start
S/Z/T pilot passed input preflight and is draining existing shards
before it runs. The full and optional Bend suites were
skipped. A closed bank and guaranteed entry from empty remain open.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#recover-the-eight-outstanding-masks).

## Verify the complete S/Z/T cohort

The 12-start pilot and the 75-start extension supply 81 checked
one-bag handoffs. The compiled certificate and all-order Game
checks pass, and six capped inputs remain open. Reflection and
the updated catalog closure calculation are queued. The observed
memory peak is per worker. The full and optional Bend suites
were skipped. A recurring set and entry from empty remain open.
See [EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#check-a-pilot-for-the-three-unresolved-opening-pieces).

## Partition the 302-board inverse target

All 81 reflected S/Z/T policies pass independent compiled Game
acceptance and all-order replay. The enlarged catalog still prunes
to empty and its last layer has 302 physical phase-zero boards.
The four-worker inverse driver partitions one drawable piece's
destination layer, retains the exact other layers and audits the
disk union. Input controls pass and the six-part T/J reference
reproduces all 24,860 monolithic rows. The full 302-board search,
closure outside this menu and entry from empty remain open.
The full and optional Bend suites were skipped. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#partition-the-larger-full-height-inverse-check).

## Prove the selected-draw partition equivalence

Bend2 proves both directions of the finite partition law over
actual successful Game moves and exact successor membership.
The proof carries the unchanged other-draw guard. The ordinary
proof gate, certificate and entry controls, and two targeted
mutations pass. Filesystem binding and range coverage are
checked by the research runner, and the full 302-board run
remains open. The full and optional Bend suites were skipped.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#prove-the-partition-step-in-bend2).

## Recover the 302-target full-bag candidate list

Independent checks pass for all 31 suffix masks. The eight
fixed-prefix partitions then supply a complete 228,598-board
candidate directory after a bounded disk merge. The memory
cap that interrupted the first merge is resolved. The 28
forward requests cover and exclude all 228,598 candidates in
two move enumerations. A recurring set must include a phase-zero
board beyond the 302 checked targets. Guaranteed entry remains
open. The full and optional Bend suites were skipped
for this documentation change. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#recover-the-complete-302-target-candidate-list).

## Recover 44 novel policies beyond the 302-board target

The 95-start retry yields 44 independently checked handoffs,
35 two-order exclusions and 16 caps. Three additional starts
match older checked policies into the same target. Reflection
and the deeper 120-cell pilot are queued. Closure and
guaranteed entry remain open. The full and optional Bend
suites were skipped for this documentation change.
See [EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#recheck-the-remaining-novel-starts-at-130-cells).

## Test the near-reference 120-cell cohort and queue the larger union

The deeper 120-cell pilot excludes six starts in both move orders
and leaves six capped. It produces no new policy. All 44
reflection checks pass, and the 390-board input preflight binds
the full union. The enlarged catalog retains 390 boards in its
last nonempty round and has empty closure. The partition search
and fresh replay are staged. Its terminal row union and audit are streamed
with bounded SQLite caches. A recurring set and guaranteed entry
from empty remain open. The full and optional Bend suites were
skipped for this documentation change. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#prepare-the-390-board-full-height-check).

## Extend the phase-eight pressure search

The 168-cell shell preflight verifies the 126 phase-six targets
and separates the 62 usable combined layers from the incomplete
lower T/L/J layer. The bounded inverse, reordered forward screen
and any full-bag survivor check are queued after the live
390-board run. Guaranteed recurrence and entry remain open.
The full and optional Bend suites were skipped for this
documentation change. See
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md#extend-the-phase-eight-search-to-168-cells).

## Preserve canonical play under equivalent rotations

Bend2 proves the complete Game outcome is unchanged when a
piece's rotation is replaced by its checked representative.
Both targeted mutations reject an inequivalent replacement.
The capped-tail worker preflight confirms coverage of every
compiled shape-and-column group in both enumeration orders.
The ordinary proof gate and focused proof controls pass. The
16-start retry, full test suite and optional BendTT gate
remain open. See
[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#retry-the-16-capped-starts-with-distinct-actions).

## Recover two capped ranges for the 390-board target

All 31 suffix layers pass. The final first-I preimage has
two output-capped ranges and 20 exact ranges. The recovery
preflight binds every input range and schedules eight smaller
recomputations. The full packed directory and forward checks
remain open. The full and optional Bend suites were skipped
for this documentation change. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#recover-two-output-capped-first-i-ranges).

## Exclude new phase-eight starts at 168 cells

The independent shell checks and both placement orders exclude
all 3,683 first-I candidates. The existing 4,490-board
predecessor family for the 126 phase-six destinations is
complete through 168 occupied cells. The result leaves
other phase-six targets and guaranteed entry from empty
open. The full and optional Bend suites were skipped for
this documentation change. See
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md#extend-the-phase-eight-search-to-168-cells).

## Complete the 130-cell carrier and recover the 390-target preimage

The 16-start retry supplies five independently accepted policies
and 11 exclusions in both move orders. The 130-cell fixed-prefix
carrier has no unresolved starts. The 390-target recovery and
audit validate a 777,228-board candidate directory. Its forward
run has surviving prefixes, so a bounded full-bag pilot is queued.
The wider 140-cell inverse preflight passes. A recurring set and
guaranteed entry from empty remain open. The full and optional
Bend suites were skipped for this documentation change. See
[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#retry-the-16-capped-starts-with-distinct-actions)
and [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#recover-two-output-capped-first-i-ranges).

## Complete the 390-target fixed-prefix screen

The independent audit covers 95 ranges and excludes 776,952 of
777,228 candidates. The 276 survivors need online full-bag
classification. The 32-start pilot treats membership in the
fixed-L preimage at mask 125 as a necessary condition and
checks all remaining legal draws before accepting a policy.
Renewal and guaranteed entry from empty remain open. The full
and optional Bend suites were skipped for this documentation
change. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#recover-two-output-capped-first-i-ranges).

## Classify the 390-target full-bag pilot

The pilot excludes 24 of 32 starts in both move orders under I
first. Eight starts reach the search limit. The follow-up binds
those exclusions and dispatches the other 252 starts at the next
available four-worker checkpoint. Full and optional Bend suites
were skipped for this documentation change. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#prioritize-i-first-in-the-full-bag-follow-up).

## Recheck closure with the five distinct-action reflections

Five mirrored phase-zero policies pass compiled Bend, independent
all-order replay and certificate corruption controls. Adding the
five original and five mirrored policies still yields an empty
fixed point in both host closure calculations. The last nonempty
target grows to 400 physical boards. Renewal and guaranteed entry
from empty remain open. The full and optional Bend suites were
skipped for the documentation changes. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#check-closure-with-ten-more-phase-zero-policies).

## Complete the 390-target census and recompute closure

The audited 390-target carrier yields 102 online full-bag
policies. The 174 other prefix survivors are excluded.
Compiled Bend acceptance, independent all-order replay and
negative certificate controls pass for every policy. Adding
them to the checked menu still gives an empty fixed point.
The last nonempty round contains precisely the 102 new
phase-two starts. Phase-four ingress into this target is
queued. Guaranteed entry and renewal remain open. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#complete-the-390-target-full-bag-census).

## Audit the 140-cell child layers

The independent audit covers 982 partitions and 17 layers.
Two combined five-draw layers exceed the lookup cap and the
six- and seven-draw layers lack usable children. The 140-cell
carrier and the associated forward classifications remain open.
See [EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#audit-the-140-cell-child-layers).

## Prove incremental reuse of inverse layers

The two Bend laws characterize expanded draw coverage as
either full baseline coverage or a response into an added
child for one draw together with expanded coverage for the
other supplied draws. They use exact successful Game
outcomes. The four ordinary Bend proof entries pass and
the focused mutation that drops the other draws is rejected.
The remaining default tests are running at the worker
checkpoint. BendTT could not start without Lean 4.34.0 or
a built kernel. Root Rust gates and other optional suites
were skipped. The 400-target inverse run still needs a
complete independent carrier audit and forward checking.
See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#reuse-exact-layers-for-the-400-target-extension).

## Recover the 140-cell tail with split membership

The preflight binds both complete five-draw input tiers. Their
exact unions hold 610,379 and 611,572 boards. The compact
producer index and the independent split lookup pass the
membership controls. The four-worker tail recovery is queued
behind phase-four ingress. Both remaining tail layers and
forward policy checking stay open. The change is confined
to host research tooling and its documentation. See
[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md#prepare-split-membership-for-the-140-cell-tail).

## Bind fixed-prefix counters for the 400-target extension

The host rebind checks all 95 old screen receipts and packs
one prefix code per original ordinal. It identifies 500,009
L-then-I exclusions for a single incremental preimage and
membership join. Reclassification requires the verified
400-target suffix addition. Larger-target conclusions remain
open. See [SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#preserve-fixed-prefix-exclusions-for-the-larger-target).

## Confirm both inverse carrier audits

The 400-target incremental carrier has 940,486 fixed-prefix
roots, including 163,258 additions over the prior scope.
The 102-target phase-four carrier has 354,781 fixed-prefix
roots. Both need full-bag classification. Default Bend tests
for the incremental laws passed. The independent BendTT gate
remains unavailable. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#audit-both-pending-inverse-carriers).

## Drain the remaining checkpoint work

The scoped 120-cell batch excludes 106,245 starts and leaves
28,641 unresolved. The shared-row check accepts ten finite
returns and leaves the bank open. The 140-cell split-tier
run stops before starting workers. Safe closure and
guaranteed entry remain open at pause. See
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md#reconcile-the-completed-120-cell-batch).


## Proof library compression, first pass

The structural scan covered 185 non-vendored Bend files (28,913 lines).
Removed the unused recursive `Rules/Equality.word_same`; the supported native
`column_same` comparator and its proofs are unchanged. A repository-wide caller
search found only self references. Focused ordinary checking of
`Proofs/Equality.bend` passes. Evidence is retained under
`artifacts/proof-slim-first/`. Public laws and Game semantics are unchanged.
The full default suite will be rerun after the sequential consolidation pass.
The infinite-play search remains paused; optional kernel validation is unrun.


Arithmetic consolidation moves additive cancellation into `Proofs/Arithmetic`
and reuses it for cycle balance and bag exhaustion. The seven nested predecessor
applications are replaced by cancellation of seven; row addressing also uses
the common predecessor. All four changed modules pass focused ordinary checks.
The public statements, hypotheses and proof-checker limits are unchanged.


Bit identity consolidation removes three independent inductions for AND with
all ones. `Proofs/Bits.and_ones` now serves bag count, capacity and potential
order. The right-zero identity also lives in Bits, removing Collision's
unrelated dependency on bag accounting. All four consumer modules pass focused
ordinary checking; the identities and public laws retain their original types.


Bag accounting compression replaces the 254-case `remove_one` enumeration with
`Count.remove_single_column`. Its original type is unchanged and still ranges
over every U32 mask, including unrestricted high bits. Shared structural lemmas
prove intersection count bounds, nonzero count positivity, complementary-mask
partition, and singleton removal for arbitrary word widths; arithmetic
antisymmetry joins the bounds. Seven literal cases check the actual piece masks.
This change removes 672 net Bend lines across the three affected modules.
All 163 pure Bend files pass the four default proof entries under the unchanged
ordinary limits. The existing draw-extra-consumption mutation still rejects at
`draw_if` after a fresh positive baseline. Evidence: `bag-general.log`,
`bag-proof-entries.log` and `bag-mutation.log` in `artifacts/proof-slim-first/`.
These are ordinary checks; the optional BendTT kernel gate remains unrun.


Inverse target partitioning now derives guarded splitting/joining from the
same Reply lemmas used by draw-layer reuse. It no longer reconstructs moves and
outcomes in a second guarded implementation. The independent remaining-draw
obligation still travels with each result. Focused ordinary checking passes;
fresh positive baselines and both existing partition mutations (dropped right
part and dropped later chunks) pass their expected-rejection checks.


Fold consolidation reuses `Rules/State.or_fold` in occupancy/drop/height proofs
and `Rules/Cells.and_fold` in reflection. Two duplicate recursive definitions
are removed, along with unused imports in BagPartition, InverseState and
Submasks. Proof-facing list folds remain outside the fixed-size Game runtime.
Focused ordinary checks of BoardHeight (including occupancy/drop), Reflection,
BagPartition and InverseState (including Submasks) pass. Example aggregator
imports are intentionally retained: they provide proof-gate coverage.


Further bag-history consolidation factors the 42 unequal-piece transition
branches through one preservation proof, with a checked bridge from the native
piece comparison to disequality. All 49 piece pairs and the original transition
type remain. The module and aggregate PROOF entry pass ordinary checking; fresh
controls reject merged piece names at `transition` and the uncovered-row
restoration at its expected law. This saves another 57 Bend lines. No checker
speedup is established by the isolated timing.

Full-suite attempts before this increment exposed resource-sensitive aggregate
checks: one main-entry check and a later row-restoration mutant exited without
a verdict. The same mutant also exhausted the fixed budget on untouched
`06a358ec`; an isolated final-source check produced its expected rejection.
A residual mutation cohort failed its fresh positive baseline, so it supplies
no new passing controls. These failed runs remain under
`artifacts/proof-slim-first/`; none is counted as a rejection or full-suite pass.
The original 10-CPU/60-wall limits and checker remain unchanged.


Final first-pass compression handoff: seven code commits through `962c663f`
remove 787 net lines and 184,080 bytes across the 185 non-vendored Bend files.
The sorted fixed-timestamp gzip stream shrinks by 5,188 bytes. `PROGRESS.md`
records each change and the rejected example-split experiment; README points
to the shared singleton-counting argument. Public laws/proof wiring, runtime,
toolchain, checker and mutation table remain byte-identical to `06a358ec`.

Final validation of source revision `962c663f`: all four ordinary entries have
passing checks, and the import-coverage audit accounts for all 163 pure Bend
files. Tooling/index/inverse controls, all 58 negative controls and all six
finite game/integration suites pass. Fresh frozen cohorts pass 169 module
mutations plus one distinct aggregate mutation (170/222 total); the source and
log audit checks every passing baseline and mutant against the final bytes.

**The complete `make test` gate has not passed.** Aggregate checks intermittently
exit without a verdict near the unchanged ten-CPU-second budget. The same
row-restoration case also failed without a verdict on untouched `06a358ec`,
while a final-source rerun rejected it correctly. There is a frozen passing
main-entry baseline, but 52 aggregate-entry mutation controls still lack final
results. Missing verdicts are unresolved, never accepted as negative controls.
The next validation priority is reliable aggregate-check headroom without
weakening claims, coverage or limits. The example-splitting experiment passed
coverage but showed no timing gain, so its layout change was rejected.

Evidence is under `artifacts/proof-slim-first/`; the final validation audit
SHA-256 is `8e9c9ffec941330c11d54d8e298913406d99a45b0ffddd690100a863b8d5fb5a`.
Optional BendTT/kernel and external lawcheck/statechart gates are unrun.
Native/SQLite and root Rust gates are skipped for unchanged sources in this
isolated worktree; no root-main merge or push was performed. The pre-existing
OBLIGATIONS rewrite is preserved separately from the staged task appendices.

Second slimming pass, step 1 — contact selection (based on `1d8c35d0`).
`Proofs/Contact` now supplies four local contact implications for an arbitrary
shift bounded by 31, then uses one catalog-independent limiting-column selector.
This removes 25 repeated four-way selection trees and repeated landing-shift
expressions; the original `at_window` type and all public laws remain unchanged.
The pinned ordinary Contact and aggregate PROOF checks pass (aggregate 7.99 s
wall, 9.00 s user, 0.43 s system on this run; not a controlled speedup claim).
Two new wrong-column mutations and the existing two-step-floor mutation reject
with proof diagnostics. The initial binder-order attempt failed and was repaired;
logs are retained under `artifacts/proof-slim-second/`. Full final-suite validation
is pending; the previous aggregate budget issue is not yet declared resolved.
A profiling-only compiler copy identified repetition; it is not proof evidence.
Production compiler pin, 10 CPU / 60 wall limits and runtime are unchanged.

Second slimming pass, step 2 — shared column views.
`Rules/Cells.columns` replaces the duplicate fixed-board list views in Potential
and OccupancyDrop. `Rules/ColumnPairs` owns the common pair type, left/right/union
projections and paired-board construction used by occupancy and potential proofs.
The ten-column runtime representation and all public law statements are unchanged.
Pinned ordinary OccupancyDrop, PotentialCount, Potential and aggregate PROOF
checks pass. Three fresh controls reject wrong left projection, intersection in
place of union, and a duplicated ninth column; the last fails in the independent
`full_from_bits` bridge. The initial ninth-column mutant was linearity-invalid;
it was corrected to be well typed, and the observed shared-lemma location was
recorded before rerunning. All receipts are under `artifacts/proof-slim-second/`.
Final full-suite and optional gates retain the status stated above.

Second slimming pass, step 3 — empty-column fold proofs.
`OccupancyDrop.sparse_rows` now uses induction over an arbitrary number of zero
columns plus a general zero-start fold lemma. These replace expanded OR identity
chains; the eleven placement cases and exact FitsWindow premise are preserved.
The obsolete local two-argument OR congruence helper is removed. Pinned ordinary
OccupancyDrop and aggregate PROOF checks pass (aggregate 7.60 s wall, 8.76 s
user, 0.37 s system; a single observation, not a speedup guarantee). A new
right-wall-premise mutation and the existing wrong-span mutation are rejected.
Source and receipts are retained under `artifacts/proof-slim-second/`.
Final full-suite and optional gates retain the pending/unrun status above.

Second slimming pass, step 4 — unused dependency edges.
Removed unused Support, WordEquality, Limits and Placement imports from
BoardHeight, Capacity, OccupancyDrop and ReflectionPolicy respectively. All four
ordinary entries pass, and coverage now includes all 164 pure Bend files (the
new shared ColumnPairs module adds one). Full `make test` is running on these
source bytes. A separate candidate replacing local predecessor functions with
Base Nat.sub was rejected: subtraction by zero is not definitionally the
identity for an arbitrary Nat, so additive cancellation failed. All six files
from that candidate were restored exactly; its diagnostic remains in
`artifacts/proof-slim-second/base-reuse-entries.log`. No such substitution is
included in this change. The infinite-play search remains paused.

Second-pass validation correction: the first full run passed all four entries,
all 58 negative controls and the tooling/index/inverse checks, then stopped at
mutation-selector preflight. Two existing Potential selectors still named the
old column-view location/spelling. The omitted-tenth-column control now mutates
`Rules/Cells`; the zero-cost control uses `C.columns`. Their defects and expected
proof failures are unchanged, and both reject in fresh isolated checks.
All 228 selectors now resolve uniquely (222 existing plus six new controls).
The first run is retained as `artifacts/proof-slim-second/full-test.log`; it is
not reported as a full-suite pass. A complete rerun follows the selector repair.

Final second-pass compression handoff — checked source `08d1a3e6`.
Four focused cleanups share limiting-column selection, board/column-pair views
and zero-padding fold proofs, and remove four unused imports. Relative to
`1d8c35d0`, the 186 non-vendored Bend files contain 26,076 fewer bytes, six more
readable lines, and 822 fewer bytes in the sorted fixed-timestamp gzip stream.
Public LAWS/PROOF, Game, checker and toolchain pin remain byte-identical. The
original 222 mutation controls remain, with two moved selectors and six new
controls. No theorem domain or premise was weakened.

**The complete `make test` gate now passes.** All four entries cover 164 pure
Bend files; all 58 negative controls and 228 isolated mutations pass, supported
by 70 fresh positive baselines. Both eight-control proof-tooling suites, compact
index controls, 29 inverse-carrier and 16 inverse-program controls pass. All six
finite game/solid/potential/return/bounded-return/return-budget suites pass.
This resolves the previous first-pass aggregate-control gap for the final source
under the unchanged 10 CPU / 60 wall limits; no general speedup is asserted.

The final source/receipt audit verifies current source/checker hashes and all
positive, rejection and mutant receipts. Its SHA-256 is
`e0b4738910c0a972b03c23cb5cc2c27b562a935e4e107d7490802371ceb80b99`.
Evidence, rejected attempts and the earlier selector failure are retained under
`artifacts/proof-slim-second/`. README documents the shared abstractions and
PROGRESS records each change. RULES, PERFORMANCE, AGENTS, setup and pin docs were
reviewed and need no semantic or workflow updates. Optional BendTT/kernel and
external lawcheck/statechart checks remain unrun; native/SQLite and root Rust
gates were skipped for unchanged sources in this isolated pass. No root-main
merge or push was performed. The unrelated OBLIGATIONS rewrite is preserved,
and the infinite-play research goal remains paused.
