# Exact frontier hints for entry and boundary search

The checked predecessor frontier is now usable by the bounded canonical-game
prefix search. Its full state-to-program index is merged with the older general
bank, yielding **1,501,615 distinct conditional states across 1,481 sources**.
This adds 1,378,777 eligible facts to the former 122,838-state general bank.
It establishes neither additional initial-piece coverage nor a closed safe set.

## Exact union and source eligibility

The prior bank and all 967 source identifiers remain unchanged. Its eligibility
restrictions are preserved: unused physical rows in legacy files are not made
eligible merely because their files occur in the catalog. The six separately
accepted frontier families contribute another 514 source entries, in rank order.
Every physical row in these new root-bank sources was independently accepted.

Construction checks all source/table/report/receipt identities, target and model
pins, complete contiguous range coverage, range output identities and source
file bounds. It reuses 5,828 complete range receipts covering 5,665,632 physical
rows, rather than rerunning those already checked Game programs. These physical
rows include repeated dependencies and duplicate sources; they are not distinct
states or new formal theorems.

Two disk constructions must agree on every full 44-byte state, source identifier
and row. The search index imports the accepted receipt indexes, preserving the
oldest eligible response. The independent expected index reconstructs the new
facts directly from raw rows. SQL differences in both directions are empty.
A separate frontier-only raw union exactly matches the earlier 1,409,068-state
census, including ranks. There is zero overlap with the same-target/current-bag
49,744 checked negative facts. No approximate key is used for membership.

The catalog is 1,104,192 bytes, below the two-MiB/4,096-source limits. Each
source remains at most 65,536 rows/eight MiB. SQL uses an eight-MiB page cache,
no mmap and disk temporary storage. These settings are resource controls, not a
hard bound on total or aggregate process memory.

An additional read-only audit accepts the real index and rejects a copied index
with one wrong source/row reference. The forged reference remains within source
and row bounds, and its database hash is rebound before rejection. Thus the
control tests exact binding rather than only hash or identifier-range failure.

## Search and storage controls

The artifact-local prefix producer retains the prior canonical Game and search
logic. It uses a local storage derivative that evicts a source descriptor before
hashing/opening the next source. A 24-source synthetic projection stress observes
the old transient peak of nine and the derivative's peak of eight; both produce
the identical 29-row projection. Synthetic controls are not admitted Game facts.
The public storage helper and all previous evidence remain unchanged.

Each query keeps four million discovery Game calls, 50 wall seconds, a 32,768
entry memo and 65,536 combined generated/imported/partial/unused positive rows.
Export replay also counts toward the existing 16-million-call command cap.
At most four actual Game workers run at once, including independent acceptance.
Search still tries all 40 actual actions at visited states. A missed fixed
suffix cut is UNKNOWN for the unrestricted return problem.

One-call and one-positive-row controls return UNKNOWN with no accepted root.
The latter retains one unused generated row and still charges it to the cap.

Empty-board queries use suffix cuts at ranks four, three and two. All find T24 and
leave O/I/S/Z/L/J UNKNOWN. The cut-four T program independently passes actual
`Game.init()` origin, all-row/all-720-order replay, complete exact C leaf
membership, compiled Bend acceptance and both missing-leaf/wrong-bag controls.
Its 362 rows, 757 edges and 41 terminal boards reproduce the existing T24 bytes
exactly. The cut-three and cut-two copies have the same bytes; they add no new
program.

All 25 ten-cell, phase-zero C boundaries are also queried for every current
piece at suffix ranks four and three. The boundary inputs are checked against the immutable C
database. No positive boundary response is accepted at this stage. A future
positive needs a concrete boundary-origin check rather than the empty-origin
checker; seven separately accepted responses must then be assembled and checked
before claiming an all-order full-bag return from that boundary.

All **371 queries** complete without a discovery work, positive-row or wall cap:

| Root cohort / suffix rank | Queries | Discovery Game calls | Observed cohort seconds |
|---|---:|---:|---:|
| Empty / four | 7 | 55,189 | 0.50 |
| Empty / three | 7 | 889,602 | 2.89 |
| Empty / two | 7 | 15,105,569 | 57.81 |
| Ten-cell C boundaries / four | 175 | 1,700,743 | 12.94 |
| Ten-cell C boundaries / three | 175 | 27,715,063 | 73.11 |

These sum to 45,466,166 discovery Game calls across separately capped commands;
each T export adds 758 replay calls. The three initial cohorts each have one
identical T24 positive and six UNKNOWN responses. Both boundary cohorts have
175 UNKNOWN responses. An uncapped fixed-cut miss is still not a proof that no
other online return exists. Cohort times include bounded scheduling and are not
paired throughput comparisons. Per-query observed RSS is 67,928,064–130,990,080
bytes, separate from coordination and any aggregate-memory bound.

## Identity and validation

Evidence is retained under ignored `artifacts/c-frontier-entry-and-closure/`.
The merged database has SHA-256
`e4dfd05f162619e6f5760aa3fe22b32bd894d475a79e6ae0c2d2ade19b865241`;
its catalog has SHA-256
`d23b00b2e9495088f52aceeb49e1f69d4f9ce6d069b9c834a25e72dde0a78cb0`.
The independently rebuilt expected index has SHA-256
`889ed0e71afa3cd4bd25fdf1451a68406af3b14e38e5daed66d6143120ebe957`.
`combined/report.json`, index/descriptor controls, cohort reports and T24's
complete acceptance receipt bind the remaining source and data identities.
The final `audit.json` has SHA-256
`5eab4f79cf603545329a60f268af1d06105bcd0be31a92335a6240aa5c1ce0bf`.
Its first host draft expected an `exit` field omitted by the existing successful
cohort schema and failed before validation. That log is preserved; the corrected
audit matches the frozen controller schema and passes all checks. No Game,
query result or checker contract was changed to fix that host-audit error.

The requested bend-over SQLite package remains locally vendored at the same
pin and passes a fresh eighteen-file identity check. Its native prepared target
adapter is unchanged; prior finite native runtime receipts are reused. There
is no backend substitution or measured throughput claim. See [SQLITE.md](SQLITE.md).

Game, public Bend laws/proofs, checker, vendor, adapter and toolchain are
unchanged from the preceding worktree revision `f17aeaf3`. No new ordinary-law
claim is made. The default suite, optional kernel/external/GPU/JS-Wasm/native
lanes and root Cargo/merge gates are not rerun for this data/documentation
increment. Fresh concrete checks are stated above; reused receipts retain their
original scope and remaining host/compiler/kernel correspondence gaps.

## Remaining survival obligation

C is still a candidate. The large frontier ends in cell phase eight, whereas a
following full bag from that phase ends in phase six. An exact hint index does
not remove that phase gap or supply closure. Initial responses for six other
pieces, a nonempty policy-closed family, and guaranteed entry from the actual
empty board remain open. The next useful work must construct missing complete
responses or compatible continuation families, rather than count additional
conditional states as survival progress.
