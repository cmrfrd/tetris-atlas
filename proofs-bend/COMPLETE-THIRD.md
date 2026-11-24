# A complete third-bag handoff for 128 first-bag orders

The revised two-bag policy covers all 25,401,600 ordered pairs from
empty. On 128 first-bag orders it reaches one exact boundary where
every ordering of the second and third bags is now checked.
Across the whole revised frontier, 2,916,995 ordered pairs have
checked third-bag continuations, covering 14,701,654,800 ordered
triples. Guaranteed safe entry and closure remain open.

## Fold a second-bag program into verified third-bag starts

Use the [weighted third-bag frontier](WEIGHTED-THIRD.md) and the
479 exact phase-six starts with checked whole-bag programs. Rank
the first-bag boundaries by incoming first-bag orders divided by
the number of distinct second-bag exits that lack a continuation.
Take the six highest-ranked programs and try folding their final
two decisions into exhausted pressure targets at heights four, six
and eight. The search retains up to 128 offers for each draw
obligation. It uses the 128-entry tail cache from the
[cache comparison](COMPACT-PHASE-ZERO.md).

Nine of the 18 alternatives pass compiled Bend and independent
replay. Seven have a final-two-move obligation with no legal
offer into the requested target. Two reach the retained-offer cap.
These outcomes apply to the fixed earlier moves.

The selected replacement starts at column words
`[3,0,1,3,3,0,1,0,0,0]` with an exhausted bag. Its depth-seven
program ends at height at most six. Paired compiled Game replay
of all 5,040 orders keeps the first five decisions identical and
checks the full endpoint multiplicities of both versions. The
replacement reduces 812 exact endpoints to 436. It has 37
destinations with checked third-bag programs. All 399 newly
required programs pass compiled Bend, strict pressure checking
and independent replay of all 5,040 third-bag orders each.

Compiled Bend also accepts the replacement against the exact
436-board catalog. Removing a reached destination or changing
the terminal bag of the catalog causes rejection. The second-bag
policy can be selected immediately upon reaching the exact
first-bag board. Its choices depend on the current draw and the
remaining bag contents.

## Compose the revised coverage from empty

The checked first-bag policy reaches the selected board in 128
orders. It therefore has a full second- and third-bag continuation
over 3,251,404,800 ordered triples on this prefix. A census
checks all 930 first-bag boundaries in the revised menu. This
is the sole one with every second-bag exit covered for bag three.

A disk-backed overlay checks the original program's exact
histogram against the existing frontier and installs the
replacement's weighted histogram. The other 929 programs
retain their original edges. Every previously covered pair
retains third-bag coverage. The total is still 25,401,600 pairs.

| Quantity | Checked count |
|---|---:|
| Third-bag coverage under the previous policy | 2,323,376 ordered pairs |
| Previous policy with the expanded program bank | 2,518,019 ordered pairs |
| Revised policy with the expanded bank | 2,916,995 ordered pairs |
| Distinct second-bag endpoints of the revised policy | 487,983 |
| Those endpoints with a checked third-bag program | 823 |

The expanded closure menu adds the selected replacement and the
399 new programs to the [previous menu](COMPACT-PHASE-ZERO.md).
It has 5,134 distinct options at 4,171 starts. The exact
greatest-fixed-point iteration shrinks to 4 starts and then
to 0. The depth results here describe the revised opening
policy. The earlier later-bag results use their own opening
policies and exact weights.

## Evidence and resource bounds

The local plans and receipts live under `artifacts/complete-third/`.
`compare-second.mjs` checks the complete paired histograms.
`seal-third.py` audits coverage against the old frontier and the new
programs. `check-third-entry.mjs` runs the exact compiled Bend
check. `check-all-order-census.py` and `check-closure.py` audit
the complete first-bag boundary and the expanded option menu.

The 399 continuation checks took 67.1 seconds with four workers
and peaked at 82 MiB per observed command. The tail search took
9.6 seconds and peaked at 450 MiB per observed command. Each
producer uses the sixteen-million charged-operation, 8 MiB
output and 50-second wall limits. The SQLite overlay uses an
8 MiB page cache, disables memory mapping and uses file-backed
temporary storage.

The focused checks passed. The maintained Bend sources and build
gates are unchanged. The full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped.


[COMPACT-OPENING.md](COMPACT-OPENING.md) keeps this handoff,
reaches its first-bag board on 129 orders, and covers more
third-bag prefixes with a smaller opening frontier.
