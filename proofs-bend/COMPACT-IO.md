# Compact the reached I-then-O handoff

The cheapest fixed I-first branch in the previous menu draws
O second at phase-six parent
`00007000770007f0007f001ff000ff000ff000fd000ee0007a`.
Its 21 phase-four destinations leave 18,225 missing phase-two
continuations under the previously selected options.
[Previous branch audit](I-FIRST-PHASE-FOUR.md)

## Verify a compact five-piece suffix

Replay every I placement and every legal O reply. Deduplicate
complete boards and bag masks. The 1,400 placement attempts
produce 153 exact starts after I then O. Nine starts have
54 cells and the other 144 have 74 cells.

Search all 153 at a height-eight terminal bound, with two
million work units, a power-14 cache and an eight MiB output
cap per query. Seven policies pass. The other 146 attempts
return UNKNOWN within those limits. All nine 54-cell starts pass at heights ten
and twelve. Each success passes compiled Bend and independent
replay of all 120 remaining orders.

Select four distinct starts with the fewest unchecked
phase-four destinations. Preserve the first three of the
five suffix placements and fold the last two. The best result
has **21 destinations** at height ten, including just **two**
without a checked next bag. Both missing phase-four starts
pass the checked next-bag search at height twelve. The initial
recovery wrapper shadowed the selected option with a path.
Renaming the binding corrected it before any search ran.

The selected I and O actions match the prior policy. Graft
the new five-piece suffix after that exact prefix. Paired
replay preserves every action on every other opening and
preserves both opening moves for I then O. Only ten of the
5,040 complete orders change any placement. Compiled Bend
accepts the graft and both independent replays cover all
5,040 orders.

## Reduce the next-bag workload

The new suffix alone still needs 18,544 distinct phase-two
starts under the initial phase-four continuation choices.
Locate all twenty pending phase-four policies by exact
source digest and fold each at terminal heights fourteen
and sixteen. All forty folds pass compiled Bend and paired
replay. The selected twenty folds reduce the union to
**9,736 missing phase-two starts**, about 47 percent below
the original I-then-O workload.

Complete the phase-four continuation with the highest ratio
of suffix orders to missing starts. Its 240 missing
phase-two boards all pass at terminal height sixteen,
including compiled Bend and independent replay of all 5,040
orders for each start. The complete phase-four policy passes
the exact Atlas check. The five-piece suffix and graft also
pass exact Atlas checks against their checked phase-four
destinations. All three reject removal of a required leaf
or a forged terminal bag.

The covered I-then-O orders with two further bags rise from
**10 to 18 of 120**. Across the whole bag at the selected
phase-six parent, the number of orders reaching two-bag
phase-four boards rises from **176 to 336**. After the 240
new checks, 9,496 phase-two starts remain pending under the
selected continuations. A full two-bag extension after
every I-then-O order and safe closure remain open.

The disk-backed rank verifier streams 31,011,494 edges in
34.4 seconds at 27.2 MiB peak RSS per observed command.
The expanded catalog prunes to **79, fifteen and zero**.
The one new first-round survivor is the completed
phase-four start.

The initial suffix searches peak at 51.6 MiB, the five-piece
folds at 81.1 MiB and the phase-four folds at 471.5 MiB per
observed command. The 240 phase-two checks take 37.2 seconds
at 78.0 MiB peak RSS per command. At most four Game workers
run at once. Aggregate memory remains unmeasured.

At revision `635d6c42`, the inputs and evidence are under
`artifacts/compact-io/`. The SHA-256 of `delivery.json`
is `fa6b98e130bb3f218c874bad3ab83dcf1429454ee29d5ecba9e35e41d79e5ac2`.
Focused compiled Bend, independent Game replay and rank checks
passed. `make check` passed all four ordinary entries covering
132 Bend files. The full Bend and Rust suites, additional
skill tools and optional kernel verdict were skipped.
