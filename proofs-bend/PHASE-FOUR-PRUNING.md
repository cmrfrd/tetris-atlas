# Check the surviving catalog boards against arbitrary placements

The [extended policy catalog](PHASE-TWO-READMISSION.md) retains seven boards
after two pruning rounds. No reachable bag-boundary state can force a
one-bag handoff into those seven, even using placements outside the catalog.
The same obstruction used for its phase-four member rules out safe closure
for every nonempty subset of the larger 49-board first-round set.

## Check one-bag entry to the seven boards

At a successful bag boundary, the occupied-cell count modulo ten advances by
eight after each bag. The seven-board target has six phase-two boards and one
phase-four board. Only phase-four and phase-six starts can lead to them,
respectively. The bound on `cells + 4 * remaining` at the start of the bag is
202 in phase four and 204 in phase six, by the [capacity law](NORMALIZED-CAPACITY.md)
and successful-step conservation. Clears only decrease this quantity.

From phase four, have the adversary draw I first. Two enumerators compute
and independently check every nonempty submask of the remaining six pieces
against the six exact target boards. At each mask a board must offer a
successful response to every allowed draw that reaches that draw's child
layer. The six-piece layer is empty at full capacity. A first move cannot
land in a winning state for the suffix.

From phase six, the exact 18-board target in [I-FIRST-FIFTH.md](I-FIRST-FIFTH.md)
contains the only phase-four member, `00000300030307010303`. Its independently
audited six-piece upper layer after I is empty at the phase-six budget.
Target inclusion transfers the exclusion to the singleton.

For any fixed online policy from empty, the adversary can therefore repeat
the one-bag obstruction at each live boundary. Each such bag yields a loss or
ends outside the seven boards. This excludes guaranteed entry to these seven
at any positive bag boundary, including entry at a time chosen by the player.

## Check closure of the 49-board first-round set

The catalog rank receipt puts exactly 18 phase-four boards in the 49-board
set, and the audit verifies equality with the earlier 18-board target.
A nonempty bag-closed family must visit all five even occupancy phases over
five consecutive bag boundaries. In particular it must force a phase-six
handoff into one of those phase-four boards. The I-first obstruction prevents
that handoff even when the policy can use arbitrary legal placements.

The 63-mask pass used four workers for 36.0 seconds and peaked at 117.8 MiB
per observed command. The evidence combines compiled Bend Game transition
checks, independent inverse enumeration and the occupancy-phase argument.
The receipts live under `artifacts/phase-four-rank-two/` and
`artifacts/phase-four-rank-one/`. At source revision `6a16594e`, the respective
one-bag and closure audit SHA-256 digests are
`fa64af15ce459a21815bf36b60cd4c11eff62f165ceac46483b0eb13cddecbd7` and
`5d7639cc24371612eae84bb3b7c344b412be897206bced2b7d738be6053bd6f3`.

Focused receipt and documentation checks passed. Full Bend, optional and
root Rust suites were skipped for this documentation-only change. Finding
and entering a larger closed family remains open.

## Identify the only handoff into the 15 phase-two boards

Use all 15 phase-two members of the first-round set as the target at budget
202. The exact pass checks 95 of the 127 nonempty masks. Three masks hit a
cap and 29 dependent masks are omitted. The upper-bound pass uses the
verified layers and weakens the remaining recurrence by dropping missing
draw constraints. Independent inverse enumeration checks the resulting upper
layers. It supplies 119 masks in total, including the full-bag mask, whose
upper layer contains only `00000300030307010303`.

Replay the existing 162-row policy from that board against the full 15-board
target. Both the compiled Bend certificate checker and direct Game replay
accept. The direct replay checks all 5,040 orders and reaches the same two
exact leaves. The checker rejects a removed leaf and a wrong
terminal bag encoding. The first replay wrapper assembled the node list in
reverse order and was rejected. The corrected wrapper preserves the original
table bytes and their index order.

The upper layer and the positive policy establish that this board is the
unique full-height phase-four source that can force a one-bag handoff into the
15. The phase-six I-first obstruction excludes a guaranteed handoff into
that source. Consequently any bag-closed family that can be reached from
empty must include a phase-two board outside these 15. It must also include
a phase-four board outside the earlier 18, by the phase-six obstruction
applied to that entire target. These are necessary conditions on the search
for an inductive family. The new boards and a winning policy remain open.

The exact and upper passes used four workers, taking 136.1 and 47.1 seconds.
The largest observed command peaked at 216.1 MiB, an individual-process
measurement. At source revision `6a16594e`, the delivery receipt under
`artifacts/phase-four-rank-one/` has SHA-256
`d94b28db622d96fc990f1d8e5030230245369d9143dc966b44c336691704ba25`.
Focused replay and its two negative controls passed. Full Bend, optional
and root Rust suites were skipped for this documentation-only change.

[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md) extends the checks
to both orientations of the catalog.
