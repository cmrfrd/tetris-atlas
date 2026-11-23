# A compact fifth-to-sixth-bag continuation

One exhausted two-cell board reached after bag four has an online policy
through two more complete bags. All 5,040 fifth-bag orders land in 549
phase-zero boards, each with a checked full sixth-bag program. The
earlier checked policy reaches the selected fourth-bag board on
1,309,114,316 ordered quadruples from empty. This gives
**33,253,598,209,305,600 covered six-bag orders from empty**.

## Build and check the handoff

The [53-board exact target](PHASE-ZERO-TARGET.md) has no winning
full-bag root with two occupied cells. A broader search took the 28
reflection representatives of all 55 exact two-cell roots on the
[checked fourth frontier](FIVE-PHASE-RETURN.md). With an exhausted
height-two pressure target, all 28 searches returned UNKNOWN. At
height three, 25 direct programs and 22 distinct mirrors passed
compiled Bend and independent all-order replay. Three searches
remained UNKNOWN. The height bounds apply at the bag boundary. The
moves use the full 20 playable rows.

For eight programs with the fewest uncovered leaves, try sharing
exact endpoints over the last one or two moves. Prefer any legal
option into the 53 checked starts, then greedily share remaining
destinations across obligations. At each decision the program
uses the current piece and the remaining bag mask. Each of the
16 alternatives passed compiled Bend and independent replay.
The selected two-move fold reduces 914 distinct destinations to
549. Its start has column words `[0,0,3,0,0,0,0,0,0,0]` and an
exhausted bag. The greedy construction supplies an upper bound on
the number of destinations needed by this policy.

All 546 previously uncovered destinations passed full next-bag
checks into the exhausted height-eight pressure target. Three
destinations reuse already checked programs. The compiled Bend
exact-target check accepts the folded fifth-bag program against
the complete 549-board handoff set. Removing a reached leaf or
changing the terminal bag state makes it reject.

## Count complete continuations and check closure

Replay all 5,040 orders independently per sixth-bag root and match
each endpoint histogram against the policy DAG. This takes
2,766,960 local order replays and 40,801,131 compiled Game draw and
play calls. Multiply the sixth-bag counts by the corresponding
fifth-bag leaf counts, then by the incoming four-bag count.
The disk-backed join checks both directions of the exact endpoint
histogram. This avoids enumerating the Cartesian product of
orders from empty.

| Quantity | Count |
|---|---:|
| Fifth/sixth bag-order pairs from the selected root | 25,401,600 |
| Exact exhausted phase-eight endpoints | 734,275 |
| Sixth-bag root-to-endpoint edges | 939,420 |
| Endpoints with a previously checked seventh-bag program | 1,106 |
| Covered six-bag prefixes reaching those endpoints | 639,889,841,203,536 |

Every selected sixth-bag program reaches at least one phase-eight
board outside the old continuation bank. The expanded target has
3,350 boards, of which 599 are phase zero. For the closure check,
include all sources of the 62 programs from the earlier phase-zero
experiment and the selected folded fifth-bag program. The resulting
menu has 4,372 distinct options over 3,412 starts. A root survives
a round only if at least one complete checked program ends entirely
in the current set. The exact iteration leaves 2 starts after one
round and 0 after two. This applies to the recorded options.
Universal third-bag coverage, guaranteed safe entry and safe closure
remain open.

## Extend seventh-bag coverage

Rank uncovered sixth-bag endpoints by their exact incoming order
counts. Freeze the first 32 with a state-key tie break. Compiled
Bend, the pressure check and independent replay of all 5,040
orders accepted each root. The new programs cover another
289,527,649,469,508 six-bag prefixes. With the reused bank,
929,417,490,673,044 six-bag prefixes have a checked full next bag,
giving **4,684,264,152,992,141,760 covered seven-bag orders**.

With the 32 additions, every original sixth-bag program still has
an uncovered exit.
The one with the fewest distinct uncovered exits has 472 such
boards across 4,578 of its 5,040 orders. Adding the 32 new starts
and their checked programs gives 4,404 options over 3,444 starts.
That menu again shrinks to 2 starts, then 0.

## Complete a sixth-to-seventh-bag handoff

Take the eight original sixth-bag programs with the fewest unchecked
destinations. Hold their first five moves fixed and test replacement
tails at terminal heights four, five, six and eight. The search
retains up to 128 endpoints per draw obligation, preferring checked
continuation starts and then lower height. Eleven alternatives pass
compiled Bend, pressure checking and all-order replay. Eighteen
have an obligation with no offer at the requested height. Three
reach the retained-offer cap. The search fixes the first five moves
throughout, so these limitations leave other strategies open.

The selected height-six replacement starts on the exhausted board
with columns `[0,0,0,0,3,3,7,1,1,1]`. Independent paired replay
matches the original first five moves for all 5,040 orders. The
new tail reduces 490 destinations to 351 and raises orders
reaching a previously checked seventh-bag start from 462 to 740.
All 304 missing starts then pass full seventh-bag checking.
Another 47 reuse checked programs. The compiled Bend exact-target
check accepts the replacement against the 351-board catalog and
rejects removal of a reached leaf and a wrong terminal bag.

The checked fifth-bag policy reaches this board on ten local fifth-bag
orders. With the earlier prefix weight, the sixth- and seventh-bag
pair covers **332,535,982,093,056,000 seven-bag orders** from these
13,091,143,160 five-bag prefixes. Use the replacement at that
one exhausted board and keep the earlier policy elsewhere. This
adds 59,931,253,386,480 six-bag prefixes with a full seventh-bag
continuation for a total of **4,986,317,670,060,000,960 seven-bag
orders** on the checked frontier. The expanded menu of 4,709
programs over 3,748 starts eliminates to 3 starts and then to 0.

The tail search took 16.4 seconds and peaked at 625 MiB per observed
command. The 304 continuation checks took 71.8 seconds with four
workers and peaked at 80 MiB per observed command. The closure
rerun took about 11 seconds and peaked at 30 MiB. These are
per-command measurements.

## Measure the tail cache and check eighth-bag continuations

Repeat the selected sixth-bag fold in alternating 8,192, 128,
128 and 8,192 entry cache runs on the same frozen input. All four
produce byte-identical policy tables. One smaller-cache result
also passes a fresh compiled Bend check. The smaller cache needs
2,049,720 placements per run versus 1,956,880 with the larger
cache. Peak RSS is 397–424 MiB versus 457–655 MiB. The four runs
take 3.03–3.32 seconds and establish the memory result for this
input. A broader throughput comparison remains open.

Independently replay all 5,040 seventh-bag orders from each of
the 351 exact handoff boards. Match every per-board histogram
against the DAG counts. The replay uses 26,085,969 compiled Game
calls across four workers, with a peak of 87 MiB per observed
command. A separate paired replay checks the incoming sixth-bag
multiplicities. The disk-backed join gives 386,005 distinct
seventh-bag endpoints and 507,215 root-to-endpoint edges. Its
weights sum to 5,040 squared. It reuses full eighth-bag programs
at 380 exact endpoints.

Search the 32 highest-weight uncovered endpoints against an
exhausted height-four pressure target. Twenty-five programs pass
compiled Bend, independent replay of every order and the
pressure check. Seven capped searches remain UNKNOWN. The
additional programs cover 2,699,760,271,600,480 seven-bag
prefixes. With the reused programs, this gives
**103,333,577,054,571,360,000 covered eight-bag orders** within
the selected sixth-to-seventh-bag bridge. The expanded menu of
4,734 checked programs over 3,773 roots shrinks to 3 and then 0.
Guaranteed entry and safe closure remain open.

## Reproduce the checks

Receipts and scripts are local under `artifacts/compact-phase-zero/`.
`audit.py` binds the compiled acceptance and endpoint receipts to the
selected program, checks the weighted joins and writes the new
target database. `check-closure.py` streams the exact endpoint
receipts and checks the greatest fixed point of the recorded menu.
The seventh-bag run uses `run-seventh.py` and `audit-seventh.py`.
The complete handoff uses `fold-sixth.py`, `compare-sixth-fold.mjs`,
`complete-seventh.py`, `seal-seventh.py` and `check-seventh-entry.mjs`.
The closure reruns use `check-seventh-closure.py`,
`check-seventh-full-closure.py` and `check-eighth-closure.py`.
The memory comparison uses `compare-fold-cache.py`. The eighth
bag uses `prepare-seventh-tally.py`, `tally-seventh.py`,
`compare-sixth-histogram.mjs`, `compose-seventh.py`,
`run-eighth.py` and `audit-eighth.py`.
The sixth-frontier database SHA-256 is
`1e66262646606ba01d146a30eedc5da8e6b8d5c342203c4bfcb84033f1516335`.
The seventh-frontier database SHA-256 is
`f0a9c13141735e580d664c3d1e40e70d478ffabe091e6fd6bc75bf4678d21c73`.

Discovery uses at most four concurrent Game jobs, 16 million charged
operations per producer, a 16-bit memo table index, an 8 MiB output
cap and a 50-second per-command wall limit. The sixth-bag continuation
checks took about 140 seconds. Independent sixth-bag histograms took
about 8 seconds. The closure check took about 10 seconds and peaked
at about 28 MiB RSS. SQLite composition uses an 8 MiB page cache
with memory mapping disabled and temporary storage on disk.

The maintained Bend sources and build gates are unchanged. The full
Bend suite, optional BendTT and native/SQLite gates, and root Rust
gates were skipped in this research pass.
