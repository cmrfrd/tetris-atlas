# Find phase-six policies beyond the surviving catalog

The [I-then-O catalog](COMPACT-IO.md) retained 98 boards in its
first pruning round and 15 in its second. Each of the 15 has
exactly one stored policy whose entire destination set survives
the first round. Each of those policies has two destinations,
with just four distinct pairs across all 15 starts.

For each pair, try every combination of stored policies from its
two members. The smallest union of destinations outside the
98-board set has **396 boards** for the phase-six pair supporting
the two reached phase-eight winners. All 396 already have a
one-bag policy. They would need two-bag coverage to make this
pair survive the second round under that choice. The other
three minimum unions have 1,388, 1,414 and 1,436 boards.
These are costs for the stored policies. Arbitrary placements
can change the obligations.

## Search the full-height phase-six predecessor

Freeze all **45 phase-four survivors** as the exact destination
set. Twenty of these were outside the earlier 28-board slice.
Use the proved normalized capacity and cell conservation to
bound occupied cells plus four times the remaining piece count
by 204. Independent inverse enumerators check 43 exact
remaining-piece layers. Four hit the work cap and 16
depend on a missing layer. The upper pass checks 55 layers.
Dropping an uncomputed draw constraint can only enlarge a
winning set.

The upper layer after I first has **55 boards**. None of the
nine phase-six members of the original 98 can reach it with a
legal I placement. Every nonempty bag-closed family visits
phase six because occupancy advances by eight modulo ten per
bag. This rules out a closed family within those 98 boards even
if it can use placements absent from the catalog.

Invert I once more to get a checked full-bag upper layer of
8,233 phase-six starts. For each, test all legal replies to a
fixed first draw followed by I. Reject the start if any such
two-draw prefix has no reply in its five-piece upper layer.
Four workers make 15,247,978 placement attempts and leave 397
candidates. Exhaustive forward checks use exact layer membership
when available and use the upper layers only to reject.
Budget exhaustion is recorded as UNKNOWN.

## Verify the new handoffs

The forward pass finds 32 policies. A larger-budget retry of
the 12 unresolved starts at or below 96 cells finds 12 more.
Every one of the **44** policies passes the compiled exact Bend
Atlas checker and an independent complete Game replay of all
5,040 bag orders. Removing the destination, forging its bag
mask or removing the current I response causes rejection.
Each policy reaches a single exhausted phase-four board.
Across the 44 policies there are just two such destinations,
and both have two more checked bags.

Independent catalog pruning checks 39,787,905 edges across
31,371 policies. The revised catalog retains **142, 59 and
zero** boards. All 44 new phase-six starts now have three
checked bags. The initial forward search leaves 82 starts above 96 cells
unresolved. The complete retry checks all 82 as additional wins.
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

## Check the bridge from the two reached winners

The two phase-eight winners reached from empty each have
68 occupied cells. One bag adds at most 28. The full-height
phase-six upper layer supplies 2,633 possible starts at or
below this 96-cell bound. The two-draw screen leaves 83 of
them. Forward checking resolves all 83, with 71 negatives
and exactly 12 accepted starts, each with 96 cells.

A bag from either reached winner to any of the 12 must clear
zero rows. Every intermediate occupied cell must therefore
belong to the eventual destination. This leaves two possible
destinations per winner by exact column inclusion. Exhaustive
Game search under that condition finds no bridge to either
destination, even when it chooses the order of the seven
pieces. The two searches use 12,089,560 and 13,060,880
placement attempts. The preceding online search also rejects
every fixed first draw. Its initial scoring versions hit
their work and memo limits before the decisive checks.

The 45-board target can be reached in one guaranteed bag
from other phase-six boards. The 44 positives do not establish
reachability from empty or a closed family. A route from the
two reached winners through a broader two-bag target would
need phase-four destinations outside these 45.

## Evidence and resource use

The exact and upper inverse passes take 138.25 and 58.12
seconds with at most four workers and peak at 194.1 and 169.5
MiB RSS per observed command. The forward cohort peaks at
253.1 MiB per observed command. Sharded catalog checking
takes 49.59 seconds at 30.3 MiB peak RSS. Aggregate memory
was unmeasured.

Inputs, receipts, search source and earlier capped attempts are
under `artifacts/rank-four-frontier/` at revision `68a653c5`.
The SHA-256 of `delivery.json` is
`79257af294a0e913cc046f7fc756138253cc87332f3b34fb13a2040a59ceb390`.
`make check` passed all four ordinary entries covering 132
Bend files. The full Bend and Rust suites, external skill
tools and optional kernel verdict were skipped. Guaranteed
safe entry from empty and infinite play remain open.
