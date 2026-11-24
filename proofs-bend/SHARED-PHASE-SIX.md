# Check two additional phase-six continuations

Start from the 116 exact phase-six destinations reached by the
seventh-bag policy at `015f7f3fff3f7ffbbe36`. Select four
starts with the fewest recorded unchecked next destinations and
two others with the highest incoming order counts. Each selected
start lies outside the prior phase-six avoidance slice and has
one checked bag. [Prior starting point](PHASE-SIX-BOTTLENECK.md)

## Test exact destination sharing

For each start, preserve the first five placements and fold the
last two at terminal height twelve. Each of the six folds passes
compiled Bend and independent replay of all 5,040 orders.
The paired replay checks that the first five placements match
the original policy on every draw history.

Select the pair whose two folds together need the fewest new
phase-four continuation policies. Their missing sets have 195
and 222 boards and are disjoint. Refold each against the other's
destinations, preferring already checked destinations first.
All four combinations of original and refolded policies still
need 417 new continuations. Keep the independently folded pair.

Enumerate every legal pair of last placements after the fixed
prefixes, before the offer reduction. The complete sets have
146,142 and 133,461 exact destinations. They share 28 boards,
all outside the prior catalog. This bounds cross-policy reuse
for those prefixes and the height-twelve cut. Other prefixes and
higher cuts remain untested by this comparison.

## Check the handoffs and the route from empty

Verify the 417 missing starts at a height-fourteen terminal
bound using sixteen million work units, a power-16 cache, an
eight MiB output table cap and a fifty-second wall limit per
query. The first pass verifies 411. All six capped queries pass
at height sixteen. Both passes use the same playable height of
twenty rows. Every admitted next-bag program passes compiled
Bend and independent actual-Game replay of all 5,040 orders.

Each folded policy passes the exact compiled Bend handoff
against its full continuation set. The checker rejects the old
catalog slice, removal of a required destination, and full bags
substituted for exhausted masks.

The two starts account for 147 and 98 seventh-bag orders from
the same checked phase-eight parent. Their histories are
disjoint at the seventh-bag boundary. The two policies cover
every eighth- and ninth-bag order after **541,158,508,800
seven-bag prefixes** on that route from empty. This gives
**13,746,291,977,134,080,000 nine-bag prefixes** for these two
branches.

The expanded catalog retains **72, thirteen and zero** starts.
Both new survivors lie outside the 109-board avoidance target.
Each supplies a new two-bag phase-six target. Guaranteed
phase-eight entry to the wider target, safe closure and universal
entry from empty remain open.

The disk-backed verifier streams 30,086,712 edges across
20,650 options at 19,561 starts. It takes 32.4 seconds with
25.2 MiB peak RSS for that command. The recovery passes take
65.3 and 1.0 seconds, peaking at 78.1 MiB per observed command.
The six-fold screen peaks at 404.6 MiB and the full destination
scans at 184.7 MiB per command. At most four Game workers ran
concurrently. Aggregate peak memory was unmeasured.

At revision `df6c6cb5`, inputs and receipts are under
`artifacts/shared-phase-six/`. The SHA-256 of `delivery.json` is
`cb6f00501ff193f0f22d1eae70a53652c168a7a7e65a957b06055846516dc52d`.
Focused compiled Bend, independent Game replay and rank checks
passed. `make check` passed all four ordinary entries covering
132 Bend files. Full Bend and Rust suites, additional skill
tools and the optional kernel verdict were skipped.

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) verifies
two phase-eight policies that hand off to these two starts on
every bag order.
