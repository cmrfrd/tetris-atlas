# Three complete third-bag handoffs in the compact opening

The [compact opening](COMPACT-OPENING.md) now reaches four boards
with checked continuations for every second- and third-bag
order. They account for **411 of the 5,040 first-bag orders**.
The revised online policy preserves all **25,401,600** two-bag
orders from empty. It has a full third-bag continuation for
**4,467,628** two-bag prefixes, covering 22,516,845,120 ordered
triples. Universal third-bag coverage and safe closure remain open.

## Verify the three additional handoffs

Rank incomplete first-bag boundaries by incoming first-bag orders
per distinct unchecked second-bag destination. For six selected
programs, keep their first five moves fixed and try the two-move
fold at terminal heights four, six and eight. The fold prefers a
known continuation wherever possible and groups legal choices by
exact terminal board. It uses a 128-entry singleton cache and up
to 128 retained offers per draw obligation. Twelve alternatives
pass the compiled Bend checker, strict pressure checking and
independent replay. Six height-four alternatives have a draw
obligation with no legal offer under the fixed five-move prefix.

Select three alternatives by incoming weight per newly required
exact destination after accounting for destinations already
selected in the batch. All three use height six. The 1,010
unchecked destinations happen to be distinct across the three
selected sets.

| First-bag orders reaching the start | Original second-bag endpoints | Folded endpoints | New third-bag programs |
|---:|---:|---:|---:|
| 101 | 561 | 292 | 244 |
| 64 | 547 | 303 | 261 |
| 117 | 1,041 | 568 | 505 |

Every new program passes compiled Bend, strict pressure replay
and independent replay of all 5,040 third-bag orders. For each
second-bag replacement, paired replay matches the first five
moves and exact endpoint multiplicities for all orders.
Compiled Bend accepts each replacement against its exact
continuation catalog. Removing a reached leaf or changing the
terminal bag makes it reject.

## Rebuild the weighted frontier

Each replacement is chosen from the exact first-bag boundary.
The three replacements preserve third-bag coverage for every
previously covered pair through those boards. The other 641
second-bag programs and all their edges compare equal to the
previous frontier. Adding the new program bank increases
coverage by 381,833 two-bag prefixes before installing any
replacement. Installing the three replacements adds another
832,485. The rebuilt frontier has 367,255 distinct second-bag
boards, including 1,898 with checked full third-bag programs.

The prior 129-order handoff and the three additional handoffs
cover every continuation after 411 first-bag orders, accounting
for 10,440,057,600 ordered triples. The full 4,467,628-prefix
count also includes covered individual second-bag orders at
other first-bag boundaries.

The [previous closure menu](COMPACT-OPENING.md) plus the 1,010
new programs and three replacements has 6,212 options over
5,242 distinct starts. The greatest-fixed-point computation
shrinks to seven starts and then to zero. No phase-four or
phase-six option has all of its destinations in the initial
candidate. Among the recorded options, the fewest distinct
outside destinations is 429 for phase four and 241 for phase
six. These are counts for the recorded menu.

## Redirect the last three moves of bag one

Keep the first four moves of the compact opening fixed. When three
pieces remain, compare the legal placements for the drawn piece.
For each placement, check both possible next draws and their forced
last pieces. Each order must keep the original destination or reach
one of the four boards with checked second- and third-bag handoffs.
Choose the placement that sends more orders to the four boards.
This comparison is done when building the policy. At runtime the
policy uses the current draw and the remaining bag.

Independent paired replay of all 5,040 orders verifies the four
fixed moves and the exact terminal relation. Nine changed responses
redirect 48 orders. The first frontier falls from 644 to 642 boards
and the rebuilt second frontier falls from 367,255 to 366,726.
Compiled Bend accepts the 642-board atlas from actual init and
rejects a removed reached leaf and a wrong terminal bag.

All 25,401,600 two-bag orders and all previously covered third-bag
orders are preserved. The SQLite reconstruction independently
agrees with the weighted program census. **459 first-bag orders**
now have every second- and third-bag order covered, up from 411.
Third-bag coverage across the full policy rises from 4,467,628 to
**4,676,672 two-bag prefixes**, covering 23,570,426,880 triples.
The other first-bag orders still include uncovered third-bag exits.

### Run the bounded search

From the repository root, pass the compiled Bend Game module, a
JSON input and a fresh output path to
[redirect-opening-tail.mjs](research/redirect-opening-tail.mjs).
The input has `report`, `reportSHA256` and `targets` fields.
Each target is an exhausted board encoded as ten hexadecimal bytes.
The opening report also needs terminal column words that fit in one byte.
Supply a first-piece index in O, I, S, Z, T, L, J order, an offset
in its sorted rank-three node list and a chunk size from 1 through 16.

```sh
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/redirect-opening-tail.mjs \
  "$game_module" "$opening_plan" 0 0 16 "$output"
```

The result gives the total nodes for the selected opening piece,
the number processed and candidate replacements. A capped job
identifies its completed prefix for resumption at
`offset + complete`. Assemble the candidates only after checking
overlap and coverage of the intended slices. Replay the resulting
certificate and run the exact compiled Bend checker before use.

The initial first-piece jobs hit one work cap on the O branch.
Resuming its 13 remaining nodes completes the search. The maintained
script reproduces every replacement decision in 42 bounded jobs
covering all 635 branch-node visits. With four workers it takes
12.0 seconds on the frozen input. Peak observed command RSS is
230 MiB, compared with 779 MiB for the original first-piece jobs.
The two runs have approximately 71.7 million and 71.8 million
charged placement evaluations, respectively. The maintained script
rejects an incorrect program digest and an oversized chunk.

The new receipts and reconstruction scripts are under
`artifacts/compact-opening-rank-three/`. The rebuilt frontier digest
is `c15187b7f3c5abf08ac3e5cbbc7e1e6bcd5a6d9e10feb306328d592bb68799a0`.
Safe closure and universal third-bag coverage remain open.

## Choose three more handoffs by opening traffic

Replay the current opening and enumerate all 40 final placements at
each rank-one node ending outside the complete handoff set. Retain
the exact board keys already in the second-bag catalog. Count
opportunities by the number of first-bag orders reaching the node.
The scan takes 79,579 placement calls and covers all 5,040 orders.

Shortlist six incomplete handoffs by opportunity count per
unchecked second-bag endpoint. Fold the second-bag tails and
choose two with the best marginal opportunity per newly required
program. Also choose the handoff with the greatest gain over its
current first-bag traffic. That last handoff has 28 first-bag
orders under the current policy and 60 attainable by changing
only the final move of the affected orders.

| Current first-bag orders | Attainable by the final move | Original second-bag endpoints | Folded endpoints | Unchecked endpoints |
|---:|---:|---:|---:|---:|
| 64 | 64 | 624 | 343 | 287 |
| 32 | 32 | 325 | 199 | 157 |
| 28 | 60 | 1,041 | 568 | 305 |

The three unchecked sets share one board. All 748 distinct new
programs pass compiled Bend, pressure checks and independent
replay of all 5,040 orders. Compiled Bend accepts each folded
second-bag program against its exact continuation catalog.
The seven complete handoffs now cover 583 first-bag orders before
any opening redirection.

A final-move-only policy can reach these handoffs on 615 orders.
Rerunning the maintained last-three-move search across 42 slices
redirects 61 orders, for **644 first-bag orders** with guaranteed
second- and third-bag continuation. Paired replay confirms the
first four moves and preserves earlier coverage. Compiled Bend
accepts the resulting 639-board first-bag atlas and rejects
the removed-leaf and wrong-bag controls. All 25,401,600 two-bag
orders survive. The weighted census gives **5,518,884 two-bag
prefixes** with a complete third-bag continuation, covering
27,815,175,360 triples. Among first-bag orders, two beginning with
O have complete continuations and none beginning with Z do.

The inputs and receipts are under `artifacts/opportunity-opening/`.
The two continuation batches take 104.6 and 74.1 seconds with
four workers. They peak at 83 MiB per observed command. The
first-bag redirection peaks at 228 MiB per observed command.
The rebuilt frontier digest is
`74a5cff5d3f7f4a32a1626abfd18cf334a79b689cb4f5d4b9d3058dd817f3fe6`.
The focused checks pass. The full suite was skipped for this
documentation-only change. Guaranteed safe entry and closure remain open.

## Strengthen O-first and Z-first openings

The previous policy covered two O-first and zero Z-first opening
orders through every second- and third-bag order. Rank candidate
first-bag boundaries by the affected opening draw and the number
of distinct unchecked continuations. Keep the first five moves
of each selected second-bag program fixed and fold its last two.

| Priority opening draw | Original second-bag endpoints | Folded endpoints | Newly required third-bag programs |
|---|---:|---:|---:|
| O | 666 | 367 | 332 |
| Z | 660 | 382 | 308 |

All 640 distinct new programs pass compiled Bend, strict pressure
checking and independent replay of all 5,040 orders from each
start. Paired replay checks both second-bag replacements, and
compiled Bend accepts their exact continuation catalogs.
The nine complete first-bag handoffs cover 723 opening orders
at this stage.

The last-three-move search runs in 42 slices and redirects 28
opening orders. Paired replay checks all 5,040 orders, preserves
the first four moves and checks that every changed endpoint has
a complete handoff. Compiled Bend accepts all 637 reached
first-bag endpoints with their second-bag continuations and
rejects the removed-leaf and wrong-bag controls. The combined
policy preserves all **25,401,600** two-bag orders and all
previously covered third-bag continuations.

**751 of 5,040** opening orders now have complete second- and
third-bag continuation, including **38 of 720 O-first** and
**36 of 720 Z-first** orders. The weighted frontier has
**6,026,812 two-bag prefixes** with complete third-bag
continuation, covering 30,375,132,480 ordered triples.

The inputs and receipts are in `artifacts/weak-opening-draws/`
under source revision `570665b1`. The continuation batch took
120.2 seconds with four workers and peaked at 86 MiB per
observed command. The fold and opening-tail search peaked at
396 MiB and 226 MiB per observed command, respectively. The
final SQLite rebuild peaked at 103 MiB. These are individual
command peaks. The frontier digest is
`49c07464428e2016522fa7fef7c7ba2ec9a6ef8f59225a9a0277f4ac1e7a3f7d`.
The focused checks passed. The full Bend, optional and root Rust
suites were skipped for this documentation-only change.
Universal third-bag coverage, safe entry and closure remain open.

## Resource use and receipts

The raw table bytes for the 1,010 new programs total 386,629,984.
Streaming them into a gzip-compressed tar archive produces
58,866,907 bytes. Reading the archive sequentially verifies
the SHA-256 of every table against its accepted report. The
archive covers policy tables. The original reports and replay
receipts remain in their job directories.

The four-worker continuation run took 186.6 seconds and peaked
at 85 MiB per observed command. The tail search peaked at
416 MiB per observed command. The weighted SQLite rebuild took
2.7 seconds with peak RSS of 92 MiB. Its page caches are 8 MiB
per database, memory mapping is disabled and temporary storage
is file-backed.

The local inputs, scripts and receipts are under
`artifacts/shared-third/`. The rebuilt frontier SHA-256 is
`e3e6e0bb373cc74e033d5782f3bd40e9307796c791634e3aff6756f72fc8368b`.
The focused checks passed. This changes no maintained Bend code
or build gates. The full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped.


[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) uses this menu to
verify complete handoffs at the two absent phases and rechecks
closure.
