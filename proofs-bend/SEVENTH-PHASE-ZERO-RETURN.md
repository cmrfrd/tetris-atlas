# Test the reached seventh-bag board as a renewal destination

The [15-board target](COMPACT-PHASE-ZERO-EXPANSION.md) excludes a
guaranteed return at any positive bag boundary from empty. Add the
ten-cell phase-zero board with a [checked seventh-bag handoff](REACHED-PHASE-ZERO-SEVENTH.md),
`00030701010300000001`, and its mirror, `01000000030101070300`.
The 17-board calculation tests whether either new destination
unlocks an all-order phase-two handoff.

At full phase-two capacity (budget 200), both inverse enumerators
check 87 exact layers. Four masks hit caps and 36 dependent masks
are omitted in that pass. Independently checked upper layers
extend coverage to 118 masks, including the full bag. The full-bag
upper layer is byte-identical to the 15-board result. Compiled Bend
and separate Game replay accept policies for all 5,040 orders from
each of the same twelve starts, with the removed-leaf and wrong-bag
controls rejected.

The incoming all-order predecessor is unchanged. The earlier
two-bag obstruction from phase four therefore applies to the
17-board target. A repeat of this obstruction at the relevant
phase-four boundaries excludes guaranteed positive-time return
from empty to these boards, even with arbitrary legal placements.
A reachable bag-closed family still needs phase-zero destinations
outside the tested target.

The exact and upper passes use four workers and took 95.8 and
63.9 seconds. Peak RSS per observed command was 227.9 and 208.2
MiB, respectively. The delivery receipt under
`artifacts/seventh-phase-zero-return/` at source revision `5e38bb07`
has SHA-256 `f4bbfd3114f3e76f4482bace1d67e455af598fa1d5378d97a26c2ff56554985c`.
Focused checks passed. The full Bend test suite, optional kernel
verdict and Rust suites were skipped for these documentation
changes. A closed family and guaranteed entry remain open.

[PHASE-ZERO-ESCAPE.md](PHASE-ZERO-ESCAPE.md) widens the
phase-zero target to 21 boards. The set of twelve predecessors
stays the same.
