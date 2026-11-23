# Admitting one-piece inverse programs

A rank-one return program selects a legal move for the only piece left in
the bag and ends in an exact target state with an exhausted bag. The target
for this run is R, the 1,333 exhausted boards in C and its reflection. A
state with bag zero starts a new bag on its next draw. It requires seven
responses to continue, so admission of a one-piece program does not certify
a continuing policy.

## Route, build and admit

From the worktree root:

```sh
python3 proofs-bend/research/inverse-programs.py route PLAN_JSON JOB_INDEX FRESH_OUT
python3 proofs-bend/research/inverse-programs.py source ROUTE_CATALOG_JSON BUCKET FRESH_OUT
python3 proofs-bend/research/check-suffix-root-bank.py SOURCE_REPORT GAME_JS EXACT_DAG_JS FRESH_OUT --workers 1 --batch-roots 1024
make -C proofs-bend test-inverse-programs
```

Route jobs use the frozen full R scan plan from
[INVERSE-TRAVERSAL.md](INVERSE-TRAVERSAL.md). Each job preserves every 60-byte
edge occurrence and adds the job start offset to its local query index. The
SHA-256 first byte, masked to five bits, assigns a bucket using all 44 bytes of
the parent state. Within a bucket, ordered `(query, slot, ordinal)` offers
let a SQLite insert with a unique full-state key select the first occurrence
deterministically. Sorted keys produce standard 104-byte rank-one program rows
with the selected move for the one available piece, move code 40 for the
unavailable pieces, and zero child references.

A route catalog has format `tetris-inverse-routes-v1`, 32 buckets, the total
query count, the frozen scan plan path and digest, and the ordered route report
paths and digests. It also carries the compiled engine digest and exact target
descriptor path, descriptor digest and database digest. The concrete catalog
is `artifacts/inverse-admission/routes.json`. A missing or mismatched route,
part, query or input identity prevents candidate publication.

A route job reads up to 65,536 occurrences, with six open output handles, one
input handle and 32 explicit buffers of 4,080 bytes each. Each source command
handles up to 262,144 raw occurrences, uses an 8 MiB SQLite page cache with
mmap off and disk temporary storage, and emits at most 65,536 rows or 8 MiB.
At 65,537 keys the source reports UNKNOWN and emits no program table. Routing
and source construction each have a 40-second elapsed time guard. These
bounds control retained data and work per command. They do not bound total
process RSS.

A generated source remains untrusted until full admission with the exact
compiled Bend checker. The admission wrapper replays every stored row and
legal current choice, verifies the full successor and SQL membership for every
terminal state, runs the canonical checker for every root with removed-leaf
and wrong-bag controls, and independently reconstructs the row index. An
index entry retains a source and physical row reference. New admissions go
into a separate index with the prior entries and source IDs preserved.

## Full R results

The independent routing audit reconstructs all 1,371,962 occurrences in both
directions across 146 route jobs and 32 buckets. The independent grouping audit
reconstructs all 1,179,937 distinct source rows and their selected offers. The
largest bucket contains 43,200 raw occurrences, and the largest candidate
source contains 37,136 rows. Full admission of all 32 sources took 77.36
observed seconds with at most four concurrent Game workers. The 1,171
range-verifier processes had maximum RSS measurements from 46,661,632 to
79,200,256 bytes each.

The separate index adds 1,016,865 states to the old 2,431,638 entries, including
241,659 collectively packed states and 775,206 globally gapped states. The
complete union audit checks the raw nodes and exact references on both sides.
The resulting SQLite index holds 3,448,503 keys across 1,851 sources and uses
215,973,888 bytes on disk. Packed rows satisfy a necessary condition on
actual-init histories. The globally gapped rows cannot occur on those
successful histories by the collective-row invariant. The new four MiB
prefilter covers every entry in the union audit, with exact SQL lookup
required on each possible hit.

Seven selected packed, newly added states each have an ordinary Bend proof
of `ReturnDag.Program` at depth one into a literal singleton Atlas. The
stripped statements received independent blind back-translation. Before
writing the proof bodies, a finite check bound all seven captured states and
moves to the accepted bytes and checked the whole actual successor.
It rejected the removed leaf, wrong bag and unavailable move code for each
case. These seven concrete proofs live under
`artifacts/inverse-admission/literal/`. The remaining bank entries have
compiled computational admission receipts.

## Actual initial responses

The new index was tried at a rank-one cutoff with 4,000,000 Game transitions,
32,768 memo slots and 65,536 positive rows per job. The seven independent
current-piece jobs took 17.55 observed seconds with at most four Game workers.
The T-first job reused the previously admitted T opening at move 24. Fresh
actual-init origin checking, replay of all 720 remaining orders, exact
membership of all 41 terminal boards and compiled exact Bend checks with
both leaf controls all pass. O, I, S, Z, L and J each stopped at the work limit.
A second O-only run assigned all nine distinct first successors to four
disjoint groups after independently enumerating the 40 move codes with
Game. Each group used its full 4,000,000-transition budget and remained
UNKNOWN. Peak observed RSS per search process was 144,293,888 bytes across
the seven-piece sweep and 131,842,048 bytes across the O shards. The
single-call, single-row and stale-prefilter controls also pass.

## Rank-two sizing

[RANK-TWO-SEARCH.md](RANK-TWO-SEARCH.md) reports the subsequent accelerated
cohort in the empty-game and T24-endpoint cell domains.

A parent with two pieces remaining must supply a successful response to both
draws. It is enough to enumerate predecessors for one draw, then test the
other draw's forty move codes against the full one-piece index. For
completeness in a fixed domain, the reverse enumeration must cover its whole
eligible one-piece slice, and the other slice must have complete exact
membership. A bounded sample can still find positive parents. Their two
moves and imported one-piece dependencies require full admission.

In the first bag, successful histories have collectively packed occupied
rows. Six placements add 24 cells and each cleared row removes ten, so the
only possible cell totals at rank one are 4, 14 and 24. At rank two the
corresponding totals are 0, 10 and 20. These conditions filter searches from
empty. The six-move census leaves 113,177 packed rank-one seeds across the
seven pieces. Reverse expansion from the smaller slice for each of the 21
pairs would take 227,295 complete queries before other pruning, compared with
679,062 queries for independent scans of both sides. These figures count
reverse queries and omit the forward membership tests, so they do not
measure a speedup.

The O/I pilot freezes 64 singleton-O seeds, including nine continuations from
the checked T opening. The complete requested reverse intervals for an I move
emit 11,552 occurrences. Independent scalar reconstruction and actual replay
check each occurrence. The first replay checker draft reconstructed the old
singleton bag value in one field. Its rejection is retained, and the
corrected checker validates the same scan with the full two-piece mask.
After deduplication and the packed first-bag cell filter, 432 parents receive
a forward O check. The resulting source contains 195 parents and 258 imported
rank-one dependencies. Full admission checks all 453 rows. Independent
comparison finds 63 new exact parents and recovers all nine T controls.
The scan, independent replay and forward join together use 2,264,105 charged
units. The pilot's scope is its 64 seeds. Its accepted source remains
separate from the main composite bank.

For the next opening searches, select rank-two masks that can remain after
the chosen first draw. O/I suffixes can help an S-, Z-, T-, L- or J-first
search. A search that starts with O or I needs different masks.

Safe continuation must still certify every first draw at each boundary of a
nonempty family. Both that closure and universal entry into a safe set from
the empty board remain open.

## Evidence

The route, source, bank, proof and search receipts are under
`artifacts/inverse-admission/`. The composite bank digest is
`4ff2f5387712e6ef42617e00ab6c5ebe50e185b9144f3805e3831814e932b6e1`.
The producer controls cover 16 synthetic cases including routing, order,
exact identity, duplicate aliases, full bag words and the real 65,537-row
boundary. Synthetic controls exercise the format; the full R admission was
checked separately. The full default `make -C proofs-bend test` passed in
615.33 observed seconds with 198 maintained declarations across 132 pure
files, 192 mutation cases and 58 negative controls.
Optional BendTT kernel checking and upstream lawcheck/statechart were unrun.
Native/SQLite and root Rust gates are outside this isolated host tooling
change. Universal host decoder, compiled backend and Rust correspondence
remain open.
