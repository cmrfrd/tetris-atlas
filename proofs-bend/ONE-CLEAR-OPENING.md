# Complete the one-clear opening search

The [previous opening search](PHASE-SIX-EXPANSION.md) classified the
28-cell preimages of conditional second-bag handoffs. This pass
checks the 102 distinct 18-cell boards in the same exact preimages.
Seven drops add 28 cells, so reaching an 18-cell board requires
exactly one row clear.

## Search both coordinate frames of the clear

For each candidate, insert a full row into the target at the
possible clear heights. The packed-board property bounds the
clear row by the final board height. Until the clear, check
placements in the lifted target. On the clearing move, inspect
the actual Game merge and identify the cleared row. Continue in
the original target frame after that move. Compiled Game
evaluates every retained hard drop.

The initial four-worker pass reaches its memo cap on 90 boards
and finishes the remaining twelve. The refined pass evicts
memoized failures at its 8,192-entry bound. It also checks the
connected components of the unoccupied target cells. In the
lifted frame an extra adjacency connects the cells immediately
above and below the inserted row. This covers connectivity of
pieces placed after that row collapses. Each remaining sprite
lies within one component and fills four cells, so every
component must have cardinality divisible by four.

The refined pass finishes all 102 boards with 4,322,112 Game
calls. It finds 38 legal first-bag histories. The twelve
earlier exclusions agree. Independent replay checks all 38
histories from actual init, confirms their single cleared row
and compares the exact exhausted boards. The longest refined
worker takes 4.0 seconds at 95.6 MiB peak RSS. These are
existential opening histories, with all-order continuation
checked separately.

## Repair two O-first orders in the existing opening

Search the final one and two placements of the original audited
opening with up to four workers. Exclude the already integrated
18-cell endpoint. Two last-move hits would replace the recent
S-first repair, so leave those orders alone. The new O-first
hits follow the same first five draws and choices. Change their
two final moves so both reach `00010303070303030303`. Clone
shared rows as needed for those histories.

Paired replay verifies every first-bag order and every placement
outside the selected tails. Compiled Bend accepts the 639-leaf
opening and the exhausted-empty refill variant, with both exact
Atlas controls rejected. The new endpoint has a complete checked
second bag. Its T-first branch reaches
`00030100010003000000` on all 720 suffix orders while the other
six draws retain their checked second-bag decisions.

Reflect the [prior phase-six handoff](PHASE-CLOSURE-GAPS.md) and
the fourth-bag programs at all 187 of its destinations. Twenty-three
archived entries needed their report metadata recovered from the
checked catalog. A runner log collision was corrected before
replay. Four workers reconstruct and check the reflected tables
in memory and independently replay every order. The reflected
third-bag policy passes the exact 187-board Atlas check. The
longest reflection worker takes 14.3 seconds at 150.6 MiB peak
RSS. The opening covers **25,401,600 two-bag order pairs** and
the two new first-bag orders followed by T in bag two cover
**36,578,304,000 four-bag sequences**.

## Compare the same continuation sets

Replay all 639 second-bag tables used by either opening. Within
the earlier third-bag continuation set, the prior opening covers
6,028,484 two-bag prefixes and the revised one covers 6,027,984.
Add the newly certified phase-six mirror to the comparison set
for both openings. It adds zero prefixes for the prior opening
and 1,440 for the revised opening, which then covers 6,029,424
prefixes. The gain on the expanded set is 940. Both policies
remain available.

The expanded menu has 14,924 options at 13,853 starts. The
phase-six mirror is the only new first-round survivor. The
rounds retain 55, seven and zero, with the same seven
second-round boards. The rank checker streams 22,042,018
edges in 22.7 seconds at 24.8 MiB peak RSS. All 55 first-round
survivors lie inside the existing 85-board avoidance target.

At source revision `2384de9c`, the delivery receipt and closure
summary under `artifacts/one-clear-opening/` have SHA-256 digests
`0f60549dd4fd9c6076727b2f36baea09f939909a84bfe6ed4ee21210e65f26df`
and `c79cacfd3989eaff60e068d8ca4302a364aafe4455900dde14712a5415ac927b`.
Focused replay, Atlas and rank checks passed. The full Bend
test suite, optional kernel verdict and Rust suites were
skipped for the documentation-only change. Guaranteed entry
into a larger safe family and infinite play remain open.

[ONE-CLEAR-FIFTH.md](ONE-CLEAR-FIFTH.md) completes a fifth bag
after one reached fourth-bag start.
