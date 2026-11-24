# Check the next phase-zero renewal tier

The [five-bag search](PHASE-ZERO-FIVE-BAG.md) classified
phase-zero boards through 130 occupied cells. Its 12
winners enter the 321 verified phase-eight boards under
every bag order. Test whether the full phase-two domain
can enter those 12, then test the next phase-zero tier
for additional routes into the same phase-eight family.

## Exclude entry to the 12 at full height

A [normalized board](NORMALIZED-CAPACITY.md) has at most 180 occupied cells.
In phase two the largest possible count is 172.
During the next full bag, occupied cells plus four
times the remaining pieces are therefore at most 200.
After the fixed draws I and L, five pieces remain.
The column and row-grid enumerators agree on all 31
nonempty submasks of those pieces at budget 200.
The complete layer for all five remaining pieces is
empty.

Consequently no normalized phase-two board can
guarantee a one-bag handoff into the 12. The adversary
can draw I and L at every phase-two boundary and
choose a remaining order that defeats the policy's
handoff. From empty, this avoids every positive-time
bag boundary in the 12 or forces a loss. A closed
family with its phase-eight slice in the 321 must
allow phase-zero boards above 130 cells. All
even occupancy phases occur in any nonempty closed
family, and every phase-zero state in that family
needs a guaranteed next-bag handoff into its
phase-eight slice.

## Test reuse of the verified suffixes

For each possible first draw, take the exact suffix
origins from the 12 compiled successors. At exactly
140 starting cells, independently invert the first
placement into those origins. The seven predecessor
sets contain 5, 438, 26, 28, 231, 201 and 191 boards
in O, I, S, Z, T, L and J order. Their intersection
is empty.

Then allow the policy to stay in the new occupancy
tier for several draws before joining a verified
lower-tier suffix. The library contains 1,831
distinct board and mask states, including the
321 target boards. For every remaining-piece mask,
enumerate the high-tier states with a legal response
to every allowed draw into either the lower library
or an accepted high-tier child. Both enumerators
verify all 127 layers in this restricted construction.
There are eight high-tier states with five pieces
left and zero with six or seven pieces left. A full
140-cell policy needs suffixes outside this library.

## Resolve the 140-cell tier

The direct inverse pass at budget 168 left the layer
after I unresolved. Split the state space by the
quantity bounded by conservation. A legal drop from
the new tier either leaves that quantity at 168 or
reduces it to at most 158. The same lower-tier layers
remain valid because future drops cannot increase it.

Reuse 14 exact masks from the direct pass. For each
remaining mask, keep all available required-draw
constraints, with successors drawn from the union of
the lower and new tiers. When a child has both parts
verified, split one such child into ranges of at most
2,048 boards. Invert only placements with the exact
number of cleared lines needed to restore pressure
168. The independent row-grid enumerator and merge
audit check 300 subproblems and supply upper layers
for the other 49 masks. After I, the resulting upper
layer contains 48 lower-tier and 129 new-tier boards.

Inverting I at the full bag gives **2,984** possible
140-cell starts. Testing I second eliminates 2,313.
The forward recurrence resolves the remaining 671 with
627 negatives and **44 winners**. There are no unresolved
starts at this tier. All 44 stored policies pass compiled
Bend and independent replay of all 5,040 legal orders.
Controls reject an omitted destination, an incorrect
terminal bag and an omitted response to I.

The exact range at or below 140 cells now contains
**56** predecessors of the 321 phase-eight boards.
The 44 new policies use 26 distinct phase-eight
destinations and each guarantees five bags. The
31,748-option catalog prunes to **519, 436, 377, 56
and zero**.

## Exclude the combined handoff from the cataloged phase-four route

The 76 cataloged phase-four boards with 84 cells would
need zero line clears over two bags to reach 140 cells.
Their occupied cells would all persist in the final
state. None of the 76 is a columnwise subset of any of
the 2,984 candidate phase-zero boards.

Check phase-two ingress at the 122-cell bound, which
covers every state one bag after a cataloged phase-four
board. For the 44 new targets alone, the five-piece
layer after I then L contains one board. Checking all
127 masks shows that the six-piece layer after I is
empty, so the single later suffix cannot provide a
full-bag strategy.

A policy can choose between 130- and 140-cell
destinations in response to draws. Repeat the inverse
with the **union of all 56** as its target. Both
enumerators agree on all 63 suffix layers after I,
and the six-piece layer is empty again. No phase-two
board with at most 122 occupied cells can guarantee
entry to any mixture of the 56.

Every cataloged phase-four board has at most 94 cells.
To guarantee a return into the 321 from one of those
boards, the policy must handle a branch that reaches
150 phase-zero cells. Only a 94-cell phase-four board
can reach that count in two bags. Such a branch must
clear zero lines in those two bags. The next search resolves that branch and checks the 160-cell tier.
[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md)

## Evidence and resource bounds

The full-height test into the original 12 takes 17.43
seconds. The suffix-library construction takes 10.74
seconds. The incremental inverse for the 140-cell
tier takes 485.28 seconds at 179.0 MiB peak RSS per
observed command. Its forward search takes 2.05
seconds at 257.6 MiB. The mixed-target inverse takes
36.93 seconds at 100.5 MiB. Up to four Game workers
run concurrently. Aggregate RSS was unmeasured.

Sources, inputs, caps and receipts at revision
`d69d795c` are indexed by
`artifacts/phase-zero-five-bag-140/delivery.json`,
SHA-256 `0722231e4dd70e4da807f49e59e4b6478dae64c7c2185f06327640663e11c277`.
`make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, external
skill tools and optional kernel verdict were skipped.
Guaranteed safe entry from empty remains open.
