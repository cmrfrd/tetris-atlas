# Exclude renewal through the current phase-four slice

The [321 phase-eight starts](PHASE-EIGHT-FOUR-BAG.md) each
have four checked bags. To renew this family after five,
the intervening phase-zero board must admit an online
one-bag return to the same 321. The search below constrains
that return and excludes every closed family whose
phase-eight and phase-four slices stay inside the current
321 and 45 boards, respectively.

## Bound the phase-zero predecessors

Start with all 321 targets and the full-height 208-cell
budget for occupied cells plus four times the remaining
pieces. Nine inverse layers complete under independent
enumeration. Thirteen hit the work cap and 41 depend on
missing layers. The unrestricted six-piece layer after I
remains unresolved.

The [conservation law](NORMALIZED-CAPACITY.md) lets us
solve smaller exact domains. From a 90-cell phase-zero
board, one bag gives a budget of 118 and leaves only six
of the targets in range. From a 100-cell board, a budget
of 128 includes 105 targets. Both passes check all 63
nonempty suffix masks and find an empty layer after I.
No normalized phase-zero board at or below 100 cells can
guarantee entry to the 321 in one bag.

At the 130-cell bound, the budget is 158 and all 321
targets are in range. The two inverse enumerators check
19 exact layers. Dropping unchecked draw constraints yields
26 verified upper layers, including 98 boards after I.
Inverting the I placement gives **836** possible full-bag
starts. Every one has **130 cells**. This is a necessary
condition for any guaranteed return at or below that bound.

Testing I second on the three available five-piece upper
layers reduces the 836 to 438. The bounded forward search
definitively excludes 224 of those boards across two passes.
The other 214 hit the larger work cap in this pass.
[The follow-up](PHASE-ZERO-FIVE-BAG.md) resolves all 214.
The argument below
uses the complete upper layer and applies to all 836,
including the unresolved boards.

## Join the stored four-bag routes

The accepted phase-eight policies use 17 phase-six boards.
Their checked policies reach just two phase-four boards.
The stored complete options from those two reach 821 distinct
phase-two starts. Stream every stored option from the 821,
and index distinct phase-zero endpoints with at least 80
cells in SQLite. The catalog digest matches the independent
rank receipt. Endpoints below 80 are too small to reach the
smallest phase-eight target in one bag.

The index contains **429,078** candidates. None is larger
than 130, and **none matches** any of the 836 upper starts.
This excludes fifth-bag renewal from every terminal board
of these stored four-bag routes, with arbitrary legal
placements during the fifth bag.

## Allow arbitrary placements for the intervening bags

A phase-four board with fewer than 74 cells cannot reach
130 in two bags. From a 74-cell board, reaching 130 in
two bags requires zero line clears. Every occupied cell
in the starting board must still be occupied at the end.
The sole 74-cell board in the 45-board phase-four slice
fails exact column inclusion against all 836 upper starts.
This eliminates **43 of 45** phase-four boards regardless
of the two intervening bags' placements or draw orders.
Both phase-four boards used by the stored routes are among
these 43.

The two remaining phase-four targets have 84 and 94 cells.
Invert the full phase-six ingress into this pair at budget
204. Independent checks cover all 63 remaining-piece
masks and find an empty layer after I first. Consequently
no normalized phase-six board can force a bag handoff
into the pair. A separate compiled Game screen checks
each of the 44 prior phase-six parents.

Any nonempty bag-closed family visits phase six. If the
policy restricts phase four to the 45 boards, the adversary
can force a loss or a handoff to one of the 43 excluded
boards. From those 43, two more bags
leave a phase-zero board that cannot guarantee a return
to the 321. The obstruction applies with arbitrary
phase-six, phase-two and phase-zero membership. The scope
is the restriction on the phase-eight and phase-four slices.

Applying the same necessary test to all 2,776 cataloged
phase-four starts leaves **183** candidates. All have 84
or 94 cells. Only the two just excluded as a joint handoff
already have two checked bags. These 183 identify a wider
phase-four target for testing ingress, with their renewal
and reachability still open.

## Reproduce the checks

The 90- and 100-cell exact passes take 2.56 and 17.21
seconds. The 130-cell exact and upper passes take 93.17
and 48.92 seconds. The phase-six test into the final
pair takes 28.69 seconds. The largest observed command
peaks at 292.8 MiB RSS during the 130-cell forward retry.
Up to four Game workers run at once. Aggregate memory was
unmeasured. The disk index uses an eight MiB SQLite page
cache and mapping is disabled.

The evidence and search source at revision `6be6beaa`
are indexed by `artifacts/phase-zero-five-bag/delivery.json`,
SHA-256 `ad4b8160e9b06993a283a5b66775564b211165a0b59cda2998efb3b7644a778d`.
Compiled Bend Game is used by both inverse enumerators
and the forward searches. `make check` passed all four
ordinary entries covering 132 Bend files. The full Bend
and Rust suites, external skill tools and optional kernel
verdict were skipped. Unrestricted closure and guaranteed
safe entry from empty remain open.
