# Exclude guaranteed entry to the 33-board closure candidate

The [10,440-option menu](PHASE-ZERO-EXITS.md) retains 33
boards after its first pruning round. The full-height
check rules out guaranteed entry into those boards from
empty at any positive bag boundary, even with arbitrary
legal placements between boundaries. It also excludes
closed nonempty subsets of the candidate.

## Check the new phase-zero and phase-two targets

The full-board budgets use the [Bend capacity law](NORMALIZED-CAPACITY.md).
A live normalized board has at most 180 cells. Round that
bound down to the largest count in the start phase, then
add 28 for the seven pieces. The resulting bound on
`cells + 4 * remaining` covers every successful move in
that bag, including any intervening clears.

Check the two changed destination phases. At budget 200,
the exact six-piece layer after I in phase two is empty.
At budget 202, the analogous phase-four layer has two
states. Both enumerators agree on all 126 submasks across
these two cases, with 123 dual enumerations and three
empty-child steps.

For phase four, reuse the 63 mask layers that exclude I
and check the other 64 with the two enumerators. The
full-bag winning layer has exactly one board,
`00000300030307010303`. Compiled Bend accepts a 162-row
policy from it for all 5,040 orders, ending at two of the
three phase-two targets. The missing-leaf and wrong-bag
controls are rejected. The generated table is byte-for-byte
identical to the previous compact policy for that start.

## Combine the five phase checks

| Start phase | End phase | Destination boards | Budget | Checked obstruction |
|---:|---:|---:|---:|---|
| 0 | 8 | 9 | 208 | I-first winning layer empty |
| 2 | 0 | 3 | 200 | I-first winning layer empty |
| 4 | 2 | 3 | 202 | One full-bag winning start |
| 6 | 4 | 17 | 204 | I-first upper layer empty |
| 8 | 6 | 1 | 206 | I-first winning layer empty |

The delivery audit matches the exact seed bytes and
budgets for all five cases. The unchanged phase-zero and
phase-eight cases reuse the [14-board audit](PHASE-CLOSURE-GAPS.md).
The phase-six case reuses the [17-board obstruction](UPSTREAM-EIGHT.md).
Its excluded destinations include the only phase-four
board that could force entry to the three phase-two targets.

The adversary starts bags in phases zero, two, six and
eight with I and chooses the suffix to force a loss or
finish outside the target. Any surviving phase-four start
under this construction is outside the singleton winning
layer. At that board the adversary can choose a first draw
and suffix to force a loss or avoid the phase-two targets.
Repeat from empty. This rules out guaranteed positive-time
entry even if the player can change its intended entry
time. A nonempty set closed at every bag boundary would
also need a phase-two member that could force return to a
phase-zero member. The empty phase-two layer excludes that
possibility for every subset of the 33 boards.

The two new passes took 31.2 and 89.4 seconds with four
workers each. The peak per observed command was 206 MiB.
The receipts are under `artifacts/thirty-three-target/`
and `artifacts/thirty-three-all-draws/`. The combined
delivery digest is
`776155f538bfba2cc76bc61fcf1422f4fe499f937206b9f071d6f32737e33bbb`.
The exact computation uses compiled Bend Game with a
separate recurrence argument.

The focused checks ran at revision `7723c0c4` and passed.
The full Bend, optional and Rust suites were skipped
for this documentation-only change. A larger safe target
and guaranteed entry into it remain open.
