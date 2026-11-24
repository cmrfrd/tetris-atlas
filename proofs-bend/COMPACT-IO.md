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
new checks, 9,496 phase-two starts remained pending under the
selected continuations.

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

## Batch the remaining phase-two checks

The next cohort freezes the 9,496 distinct missing exhausted
boards under the 20 selected phase-four continuations. Each
of four persistent workers searches and verifies one board
at a time, with a cache of 2^16 entries, 16 million work units,
a 50-second subprocess cap, and separate eight MiB limits on
the native transcript and serialized table. Only unresolved
starts are retried at higher terminal heights.

The compiled Bend local checker receives the immediate
predecessor row and every earlier row referenced by the
current row. The host checks consecutive row IDs and exact
earlier references. The two accesses made by the local
checker, reading the predecessor and looking up a selected
child, therefore agree with those on the full list.

For endpoint counts, replay each reachable edge once
through the compiled Bend game. Process node IDs from
highest to lowest and add each row's incoming prefix count
to the selected child. Every legal draw consumes one bag
bit and each child has lower rank and ID. At rank one the
board must have an exhausted bag and meet the terminal
bound. By induction in this order, the weight at each row
counts exactly the legal prefixes ending there. Each bag
must account for 5,040 complete orders.

A 16-board pilot produced byte-identical policy tables
and identical endpoint counts under full ordered replay
and weighted replay. The measured cohort time fell from
3.39 to 1.22 seconds. The weighted replay visited 80,093
reachable edges across the pilot. The controls reject an
unavailable stored move and a missing child. The pilot
speedup is for this workload and includes batching.

At terminal height sixteen, 9,494 of the 9,496 starts pass
in 324.63 seconds. Both remaining starts pass at height
eighteen, and no height-twenty search is needed. The largest
observed worker peak RSS is 189.1 MiB. Aggregate RSS was
unmeasured.

The 9,496 accepted tables occupy 2.57 GiB on disk. The
admission script checks each report and table digest,
then streams the endpoint catalog through a SQLite index
with an eight MiB page cache. The independent rank checker
streams 39,787,861 endpoint edges in 53.05 seconds at
27.4 MiB peak RSS. The expanded catalog has 31,327 policies
on 30,212 start boards. It retains **98, 15 and zero**
boards in successive pruning rounds.

## Compose all 120 I-then-O orders

Replay the I and O actions from the exact phase-six parent.
The five-piece suffix sends all 120 orders to 21 checked
phase-four policies. These policies cover all 5,040 orders
each and have 10,039 distinct phase-two destinations in
total. Every destination has a checked full-bag policy.
Full compiled Bend exact-Atlas checks pass at both handoffs,
including rejection after removing a required leaf or
forging a terminal bag.

An indexed rerun produces the same composition receipt
byte for byte. For the rank-one row with a single legal
draw, the host finds its exact terminal state in the
target set and passes that singleton to the compiled local
checker. The full-list and indexed runs take 228.68 and
2.46 seconds respectively on this composition. Their
observed peak RSS is 267.7 and 306.1 MiB.

All **120 of 120** I-then-O suffix orders now have two
additional bags guaranteed, covering **3,048,192,000**
conditional ordered continuations. In the whole graft at
this parent, **1,190 of 5,040** orders reach a phase-four
board with two further checked bags. For each prior reached
phase-eight winner, 2,520 first-bag orders select this parent.
Together with the fixed I-then-O opening in the second bag,
that gives 302,400 two-bag prefixes with two further full
bags guaranteed in this branch. The known routes to the
winners start from empty on specific histories. Guaranteed
entry from empty across all legal orders and closed-policy
survival remain open.

At revision `f7dce572`, the batch inputs and evidence are
under `artifacts/compact-io-batch/`. The SHA-256 of
`delivery.json` is
`4583d458edefecaed2950796d48701af2ce278b3de0912f9cee323e960a0f047`.
The focused Bend and independent replay gates and all four
ordinary `make check` entries covering 132 Bend files pass.
The full Bend and Rust suites, external skill tools and
optional kernel verdict were skipped.
