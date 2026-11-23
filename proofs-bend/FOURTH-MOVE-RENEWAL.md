# Revising the fourth move

[FIFTH-MOVE-RENEWAL.md](FIFTH-MOVE-RENEWAL.md) checks counterstrategies
for all 11,970 recorded phase-eight openings into the 2,026-board
target K′. Truncate those checked adversarial prefixes to their first
three placements. The resulting histories reach 10,094 distinct
states, keyed by all ten columns and the complete remaining bag.

## Four-piece continuation search

For each of the four possible next draws, try the forty placement
codes in compiled Bend Game. A successor can use one of the 225
checked three-piece programs from the previous experiment. Otherwise
try to build a new one by requiring a response to each of its three
remaining draws into the original or virtual reflected pair bank.
Keep a four-piece continuation only if each of its four draws has
a successful reply. This chooses each move using the current draw
and the observed state.

The complete scan finds 49 such continuations, including repairs
for 68 of the original prefix cases. A separate checker replays
the sampled three-placement origins, verifies that the previously
blocked fourth move changes, and checks all 24 remaining bag orders
and their exact K′ destinations. Every certificate passes compiled
exact Bend. Removed-leaf and wrong-bag controls reject.

Six states have exactly three of the four required replies through
the index. Direct enumeration of legal placements against exact
K′ membership independently reproduces one known positive control
and finds an adversarial fourth draw at all six states. All six
direct searches finish within their caps. The other indexed misses
remain unresolved beyond the tested hint banks.

## Whole-bag improvements

Insert the new suffixes at exact reachable states and keep the
previously checked three-piece repairs elsewhere when they match.
All 59 affected whole-bag policies pass fresh compiled Bend and
independent strict pressure-family replay. Paired replay over all
5,040 orders per policy preserves the first three placements and
every order already reaching K′. Each revised policy has an outside
destination and no first draw has all 720 remaining orders in K′.

Of the 59 roots, 38 are exact endpoints of the checked first-bag
policy from empty. Across the 59 roots, comparing with the original
programs gives 4,299 additional returns into K′. Comparing with the
latest previously checked variants instead gives **3,516 additional
returns**, summed over the policies. The replay compares all 19
overlapping variants order by order and finds no loss of previously
covered orders.

## Parallel execution and evidence

The initial direct-SQL scan was stopped after 101 complete batches.
The full run groups the same states into 158 batches and reuses
the existing audited four-MiB lookup filter. Of 40,467,134
candidate original or reflected lookups, 28,869 require SQL.
Every possible hit still compares all eleven state words in SQL.
Across all 1,616 completed reference states, both scans select the
same replies, and the 13 shared certificates match byte for byte.
The filtered run took 20.35 observed seconds.

The scans, acceptance and paired replays use at most four Game
processes at once, at most 32,768 memo entries and 65,536 generated
plus imported rows per search job, and an eight MiB per-connection
SQLite page cache with mmap disabled. Largest observed filtered-run
command RSS was 100,532,224 bytes. These are per-job limits and
observations. Receipts and delivery comparisons are under
`artifacts/fourth-move/`.

Fresh finite acceptance and whole-bag checks ran on the unchanged
Game and proof sources. The full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped for this
isolated research change. Certified safe closure and guaranteed
entry from empty remain open.


[EARLY-RENEWAL.md](EARLY-RENEWAL.md) reuses these four-piece programs
to check third-move changes across the actual first-bag frontier.
