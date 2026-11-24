# Complete a seventh-bag handoff at a reached phase-zero board

The [585 checked sixth-bag programs](REACHED-PHASE-TWO-SIXTH.md)
all end outside the current menu on at least one order. Fold the
last two placements of selected programs toward known phase-eight
starts, then verify every destination of the best fold.

## Reduce the handoff gap

Rank the checked sixth-bag programs by distinct destinations
without a checked seventh-bag program. Test the best four
reflection classes at terminal heights six and eight. Keep
the first five moves fixed. Seven folds pass compiled Bend,
strict pressure checking and paired Game replay. One height-six
trial has a draw with no admissible offer under its fixed prefix.

The best fold starts at `00030701010300000001`. It reduces
804 distinct destinations to 431 and shrinks the unchecked
gap from 773 to 371. Paired replay checks every order, confirms
the first five placements and checks the exact new histogram.
The number of orders ending at an already checked start rises
from 360 to 1,014. The largest observed fold process peaks at
258.2 MiB RSS.

## Check every destination and compose the reached route

All 371 new phase-eight programs pass compiled Bend, strict
pressure checking and independent replay of all 5,040 orders.
The four-worker cohort takes 91.3 seconds and peaks at 80.9 MiB
per observed command.

Compiled Bend accepts the folded sixth-bag policy against all
431 exhausted boards with checked seventh-bag policies. Removing
one reached leaf or substituting full bags for the exhausted
terminals makes the exact checker reject the certificate.

Game replay counts exactly nine fifth-bag orders that lead to
this start from the reflected phase-two board. The audited
fourth-bag replies reach that phase-two board on 3,783,600
prefixes. Hence **34,052,400 five-bag prefixes** reach the
selected phase-zero board. All sixth- and seventh-bag orders
from it are checked, covering **864,985,443,840,000 seven-bag
sequences** on that branch.

## Recheck closure and arbitrary legal moves

The expanded menu has 13,703 options at 12,709 starts. The
selected phase-zero board is its only new first-round survivor.
The surviving rounds are 52, seven and zero, with the same
seven second-round boards as before. The independent rank
checker streams 20,079,445 edges in 20.1 seconds at 25.5 MiB
peak RSS.

The first-round set's 18 phase-four boards are all in the
[20-board target](SYMMETRIC-CATALOG.md) with an empty I-first
upper layer at full phase-six capacity. A closed family must
contain a phase-six start that can force a handoff into a
phase-four member. The I-first obstruction rules out such a
family within the 52 survivors and all their subsets, even
with arbitrary legal placements.

At source revision `b9cd1c74`, the delivery and independent
first-round exclusion receipts under
`artifacts/reached-phase-zero-seventh/` have SHA-256 digests
`776c9bbb69d79c80ee8a9ca72b05e5b2e0d77ce02e40db4239c54fc34866d7f3`
and `3bd3a15ab96fe935ea94513404b694efdb78c2d6420d72a8a13f7aa3fd227dff`.
Focused fold, replay, composition and rank checks passed. The full
Bend test suite, optional kernel verdict and Rust suites were
skipped for these documentation changes. A larger closed family
and guaranteed entry from empty remain open.

[SEVENTH-PHASE-ZERO-RETURN.md](SEVENTH-PHASE-ZERO-RETURN.md)
tests all-order handoffs into a target that includes this board and its mirror.

[REFLECTED-PHASE-ZERO-SEVENTH.md](REFLECTED-PHASE-ZERO-SEVENTH.md)
checks the mirrored route and its complete seventh-bag handoff.
