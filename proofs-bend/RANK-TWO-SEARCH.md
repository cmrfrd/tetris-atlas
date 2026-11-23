# Packed two-piece reverse search

A two-piece program chooses a move for either available current piece before
the second draw. In the previous pilot, it was enough to reverse one draw into
a checked singleton program and test the other draw forward against the same
exact bank. This run expands that construction on the fixed R target. R remains
a candidate family for eventual safe closure.

## Search domain and bounds

The two starting cases are empty init and the 41 checked T24 endpoints. The
latter have 8 or 18 occupied cells. After five placements, the possible
occupied cell counts are 0, 10 and 20 for init, and 8, 18, 28 and 38 for the
T24 endpoints. After six placements the respective counts are 4, 14 and 24,
and 2, 12, 22, 32 and 42. Each tetromino adds four cells and each cleared
row removes ten. Successful histories from empty also satisfy the
collective packed row invariant. These conditions restrict the input
domain without assuming the remaining boards are reachable.

For each of the 21 pairs, the plan takes the smaller singleton slice in
each cell domain. It enumerates every selected seed using 282,392 queries
across 1,124 disjoint jobs. The two groups have 227,295 and 55,097 queries,
respectively. This is a finite scan over the recorded admitted rank-one
tables.

The accelerated host producer reads canonical shapes from compiled
`Game.shape`. It caches inserted full rows per clear mask inside one query,
erases the shifted piece, tests the parent cell and packed conditions and
uses compiled Bend `Game.draw` and `Game.play` to check the complete
successor. Wall-invalid rotations and the inapplicable refill bag are skipped
for rank two. The host traversal is an untrusted way to find candidates.
A finite differential against the slower Bend carrier checks exact output
records for selected queries. Universal host algorithm correspondence remains
open.

Each scanner accepts at most 256 queries, 65,536 edge records, twelve
million charged work units, and forty internal or fifty external seconds.
The charge includes each visited bucket, restored parent proposal and
Game call. The full scan completed all 1,124 jobs and emitted 3,922,682
occurrences in 197.61 observed seconds with at most four Game workers.
The original O/I pilot supplies a matched output fixture of 864 eligible
occurrences. The original full carrier used 20.90 seconds and the first fast
run used 0.40 seconds on this fixture. The fast run filters a smaller
domain before replay. The wall times are observations from separate runs.

Parents are grouped by cell domain, bag and all 44 bytes of state using
SQLite with an 8 MiB page cache, mmap disabled and file temporary storage.
Every exact parent is assigned to one join job with at most 2,048 parents.
The join skips states already in the accepted bank, independently replays
the selected reverse edge for each remaining parent, and searches all
forty move codes for the other draw until it finds an exact rank-one hit.
Positive table rows include both imported dependencies. Full normal
admission includes per-row replay, exact R membership, the compiled
Bend checker and its removed-leaf and wrong-bag controls.

The finite differential passed 120 queries covering all seven reverse pieces
and both cell domains, with 2,346 eligible records compared in order. A one-row
cap and a five-unit work cap both return UNKNOWN. The exact scan input digest
and render of each grouped offer agree with the separate group projection
audit. The full scan measured 65,421,312 to 86,048,768 bytes RSS per process.
This observation does not bound runtime memory or total resident memory
across workers.

The T24-endpoint join completes all 1,731,537 distinct grouped parents in its
cell domain. The index already covers 426,157 of them and the other draw
finds no singleton hit for 1,305,380. This run adds zero phase-eight facts.
The result is evidence about the searched carrier and exact R index. It
does not give a losing-state judgment or rule out a different target, longer
return or certified safe family.

The empty-init cell domain has 1,507,652 grouped parents. It preserves
477,045 earlier exact keys, observes 671,885 with no opposing singleton
hit, and admits 358,722 new exact rank-two states across all 21 pairs.
The 744 admitted tables contain 811,850 physical rows including imported
dependencies. The two-domain join and full admission took 236.71 observed
seconds. Join processes peaked at 98,582,528 bytes RSS and the separate
1,168 range-verifier processes peaked at 85,508,096 bytes each.

## Actual empty-board responses

The old-first bank has 3,807,225 exact keys from 2,595 sources. It preserves
every old reference and includes all 63 additions from the earlier O/I pilot.
The independent prefilter audit covers all members plus 10,000 finite
differential cases. Exact SQL decides every possible hit. The database digest
is `19920ca3309c1f03142ee4380bb139d28c5d4d8ff0d28f25abbc731992814a6b`.

At cutoff rank two, with four million Game transitions, 32,768 memo entries
and 65,536 positive rows per job, the unchanged search gives the following
verified coverage into R. A move code is ten times the rotation index plus
the column.

| First piece | Move | Discovery transitions | Suffix nodes | R endpoints |
|---|---:|---:|---:|---:|
| I | 1 | 299,425 | 486 | 68 |
| T | 24 | 25 | 362 | 41 |
| L | 3 | 553,788 | 339 | 44 |
| J | 4 | 649,900 | 276 | 34 |

Each certificate checks the first move against actual `Game.init()` and
replays all 720 remaining orders. Independent exact R SQL checks every
actual endpoint. The compiled exact Bend checker accepts each DAG and
rejects the corresponding removed-leaf and wrong-bag controls. The four
components together cover 2,880 first-bag orders, with 177 distinct R
endpoints. Sixty have eight cells and 117 have eighteen. Ten occur under
more than one accepted opening. Selection depends only on the first
observed piece. Later moves depend only on each current draw and the online
program state.

O, S and Z each finished the selected fixed-cut search without a positive
and remain UNKNOWN for a general return or a larger target. An alternate
branch order using pair scarcity finds I, T and L and uses more work. It
reaches the cap on J, O, S and Z and establishes no additional opening. Retain the
ordinary ordering for this workload. These are compiled computational
certificate checks. The pure Bend theorem corpus and its trust boundary
are unchanged.

The phase-six singleton endpoint of the previously accepted J continuation
was also queried for all seven first draws. All remain UNKNOWN within this
search configuration. Those seven queries use the updated bank as-is. The
new rank-two expansion covers the initial and phase-eight cell domains.

Four additional phase-eight endpoints newly reached by the checked I, L and J
openings also received seven independent queries each. Three have eight cells
and one has eighteen. Each fixed-cut search finished without a positive.
These are 28 further UNKNOWNs. Selection and every actual input key are in
`new-endpoints-queries/input.json`. The full seven-choice obligation remains
open for every tested boundary.

## Evidence

The producer, frozen inputs, exact grouping, query receipts and audit live
under `artifacts/rank-two-accelerated/`. The proof and Game sources, build
targets and acceptance wrapper match the previous revision. The prior full
Bend suite passed on those sources. In this documentation and computation
turn, checks comprise the carrier differential, cap controls, complete
admission, exact index and filter audits, current-response replay and
documentation validation. BendTT, native/SQLite and root Rust gates were
skipped for this isolated research change. A certified nonempty closed family
and guaranteed initial entry remain open.
