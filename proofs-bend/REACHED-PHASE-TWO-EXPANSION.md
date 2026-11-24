# Check four reached phase-two continuations

Add four phase-two boards to the [18-board target](SYMMETRIC-CATALOG.md).
The wider target supports five new checked first-draw responses from
the audited opening. The full-bag phase-four winning layer stays the
same two boards.

## Select and replay the four exits

Join the checked option menu to the exact fourth-bag frontier. Among
798 options based at reached phase-two boards outside the 18-board
target, pick the two with the fewest destinations outside the
[15-board phase-zero set](COMPACT-PHASE-ZERO-EXPANSION.md). Each start
has twelve occupied cells. Their terminal sets contain 303 and 320
boards, with 302 and 320 outside the target. Include both mirror starts,
which also occur in the audited frontier.

The source programs include unreachable table rows. The first exact
leaf check rejected those extra rows against the reached-leaf Atlas.
Keep only the rows actually reached from the root and remap their
references in postorder. The resulting tables have 2,281 and 2,297
rows, down from 2,484 and 2,913. Direct replay verifies every original
order and the complete terminal set. Compiled Bend checks both compact
tables and their reflections against their respective exact leaf sets.
Each covers all 5,040 orders, with the removed-leaf and wrong-bag
controls rejected.

## Check the full-capacity phase-four handoff

At budget 202, two inverse enumerators agree on 79 exact layers.
Six masks hit a cap and 42 dependent masks remain uncomputed in the
exact pass. The upper pass has 113 independently checked layers,
including the full-bag layer. It contains the same two phase-four
boards as the 18-target run. Fresh compiled Bend checking and replay
accept the all-order return from both.

A two-bag return from phase six into the 22 boards would need to force
the first bag into those two phase-four boards. The earlier full-capacity
I-first obstruction forbids that handoff. From empty, phase two first
occurs at bag four and recurs every five bags. The two-bag obstruction
can be repeated at the corresponding phase-six boundaries, so no online
policy guarantees entry into the 22 boards at any positive bag boundary.

## Complete the five reached first-draw replies

The independently checked six-piece upper layers change after S, Z and T.
Invert the single first draw into each old and widened layer. Join starts
in the widened upper preimage and outside the old upper preimage to the
audited third-bag frontier. The old bounds exclude a return to the smaller
target for all five resulting board-and-draw pairs.

Run a bounded online solver on each pair. All five produce a 63-row suffix
with a single exhausted destination. Three suffixes follow T, one follows
S and one follows Z. Compiled Bend and separate Game replay verify each
first move and all 720 remaining orders. The first replay reused the
two-row terminal assertion from a smaller target. The corrected replay
checks exact full-word target membership. Removed-leaf and wrong-bag
controls reject all five suffixes.

Graft each new suffix into a complete height-eight fourth-bag policy.
Paired Game replay checks all 5,040 orders per start and confirms that
all placements on the other six first-draw branches match the baseline.
The five replacements pass compiled Bend and strict pressure checking.

Under the audited opening, the five distinct roots account for **42,657**
three-bag prefixes. All **214,991,280** corresponding four-bag orders have
a checked fourth bag. On the five designated first-draw branches, the
new fourth-bag policies end at the first selected phase-two board or its
mirror. Both have a checked fifth bag, covering **154,793,721,600**
five-bag orders on those branches. A sixth-bag return and safe closure
remain open.

The two inverse passes use four workers, take 117.9 and 77.4 seconds,
and peak at 217.0 MiB per observed command. The delivery receipt under
`artifacts/reached-phase-two-expansion/` at revision `7feddcec` has
SHA-256 `a0d7c07d4b88c3ae094dbf7e7651eef3bc9176612e9cc844f2dd96d6f477d0d7`.
Focused checks passed. Full Bend, optional and root Rust suites were
skipped for these documentation changes.

[REACHED-PHASE-TWO-SIXTH.md](REACHED-PHASE-TWO-SIXTH.md) checks
a sixth bag after every reached fifth-bag destination.
