# Extend branches from the two reached three-bag winners

Both eleven-bag winners have a checked next-bag policy into
the same two phase-six boards. Those boards have checked
policies into 418 phase-four destinations, including 417 new
phase-four starts with one checked bag. Screen those 417 for an
additional all-order continuation. [Checked histories from empty](PHASE-EIGHT-THREE-BAG.md)

## Reduce the phase-two continuation gap

Select six starts with the smallest recorded gaps outside the
24-board phase-four avoidance slice. Add the two remaining
starts with the largest incoming order counts. Freeze the
exact current catalog before folding.

For each option, preserve the first five placements and fold
the last two at terminal height fourteen. All eight folds pass
compiled Bend and independent paired Game replay of all 5,040
orders. Keep the best continuation gap for each start across
its original and folded policies. The two smallest gaps are
105 for the first original policy and 143 for the second
folded policy. The fold for the first needs 106 and its
original policy stays selected. The second original needs
166, so its fold saves 23 new continuations.

The two missing sets are disjoint. Use sixteen million work
units, a power-16 cache, an eight MiB table cap and a
fifty-second wall limit per query. All 248 phase-two starts
pass with a height-sixteen terminal bound. The playable field
remains twenty rows. Every continuation passes compiled Bend
and separate actual-Game replay of all 5,040 orders.

## Check both phase-four handoffs

Both selected phase-four policies pass the compiled Bend
exact Atlas gate against their exhausted destination sets.
The gate rejects the previous catalog slice, removal of a
required destination and replacement of exhausted bags with
full masks. Both starts now support every order of two
complete bags.

Starting from each winning 77-placement history from actual init,
replay bag twelve. Exactly 2,520 orders land at the phase-six
parent shared by the two repaired phase-four starts. At that
parent, 18 thirteenth-bag orders reach the first repaired start
and two reach the second. Thus for either winner, **50,400
ordered pairs of bags twelve and thirteen** can be followed
by every order of bags fourteen and fifteen. This covers
**1,280,240,640,000 four-bag sequences per winner** under the
checked selections. The other phase-six parent contributes
no prefixes to these two handoffs.

## Recheck the catalog

The new catalog has 20,901 options at 19,811 starts. The
disk-backed verifier streams 30,186,269 edges in 32.7 seconds
at 27.8 MiB peak RSS for that command. The live counts are
**76, fifteen and zero**. Both repaired phase-four starts
survive the first round and lie outside the current 113-board
avoidance target. Guaranteeing a fourth bag on every draw from
either winner still requires a complete handoff into phase-four
boards with two checked bags. Safe closure and guaranteed entry
from empty remain open.

The recovery pass takes 34.6 seconds with up to four Game
workers and peaks at 75.4 MiB RSS per observed command. The fold
screen peaks at 348.3 MiB per command. Aggregate peak memory
remains unmeasured.

At revision `7542e04d`, inputs and receipts are under
`artifacts/reached-phase-four-advance/`. The SHA-256 of
`delivery.json` is
`452ae10ffeeeddc9ac0b26f2615541072e41cd10264832ccbc62a7c4e5157328`.
Focused compiled Bend, independent Game replay and rank checks
passed. `make check` passed all four ordinary entries for 132
Bend files. The full Bend and Rust suites, additional skill
tools and optional kernel verdict were skipped.
