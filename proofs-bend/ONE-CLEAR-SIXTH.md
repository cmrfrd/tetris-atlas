# Check a sixth-bag handoff on the one-clear route

The [one-clear fifth-bag handoff](ONE-CLEAR-FIFTH.md) reaches
509 phase-two starts with checked fifth-bag policies. Test a
sixth-bag handoff at one of these reached boards.

## Select and verify the tail fold

Stream the checked catalog and tally the incoming fourth-bag
orders for each phase-two start. There are 510 options across
the 509 physical starts. Select the two options with the fewest
unchecked phase-zero destinations, then two additional options
with the greatest ratio of incoming orders to unchecked
destinations. Test each at terminal heights six and eight,
preserving the first five placements.

All eight folds pass compiled Bend, independent pressure
checking and paired Game replay. Among those folds, select
`07030103000003010100`, reached on 56 of the 5,040 fourth-bag
orders. Its height-six fold reduces 1,145 endpoints to 582
and the unchecked gap from 1,113 to 526. Before admission of
the new continuations, the number of orders ending at a
checked sixth-bag start rises from 405 to 837.

## Verify all sixth-bag starts

Reuse 56 checked continuations and verify 526 fresh ones. Each
new policy passes compiled Bend, the independent pressure checker
and full Game replay. The parallel batch took 158.7 seconds with
82.7 MiB peak RSS per observed command.

The exact Atlas check accepts the folded fifth-bag table against
all 582 sixth-bag starts. It checks every fifth-bag order and
rejects both deletion of an endpoint and a wrong bag state.
An independent replay of the fourth-bag table confirms that
56 orders reach the selected board. Composing with the earlier
opening gives 2,983,680 checked four-bag prefixes and covers all
5,040 fifth-bag orders and all 5,040 sixth-bag orders after each
prefix. This accounts for 75,790,245,888,000 six-bag sequences.

## Check closure of the expanded catalog

Add the fold and its 526 new continuations to bring the catalog
to 16,365 options across 15,291 starts. The
[sharded rank checker](BAG-CLOSURE-RANKS.md) verifies successive
live counts of 58, 7 and 0 in 25.2 seconds at 25.8 MiB peak RSS.
The seven second-round survivors match the prior catalog. The
phase-two fold root is the sole first-round survivor outside
the earlier 87-board avoidance target. The
[ingress check](ONE-CLEAR-SIXTH-INGRESS.md) subsequently widens
that target to 89 boards and covers all 58 survivors.

The first-round set contains 20 phase-four boards, all within
the 22-board target audited in the
[phase-four expansion](ONE-CLEAR-FIFTH.md#widen-the-phase-four-target).
The empty phase-six I-first upper layer therefore excludes
any nonempty bag-closed family contained in the first-round set,
even with arbitrary legal placements. Such a family must visit
every even occupancy phase, including a phase-six to phase-four
handoff. A closed family outside those 58 boards and guaranteed
entry from empty remain open.

At `artifacts/one-clear-sixth/`, the SHA-256 of `delivery.json`
is `b68b03e2e8db35f28912d4e478848cae349cb33372d829da28d3267ee7d288fc`.
The scope comparison in `closure-scope.json` has SHA-256
`2189f076d79f91c93623b25a921d532b5338106b5ca006c880c171a43ae7174f`.
Focused Bend, Game replay, Atlas and closure checks passed.
The full Bend and Rust suites and optional kernel verdict were skipped.
