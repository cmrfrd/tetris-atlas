# Exact current-bag return obstructions

Two previously UNKNOWN prefixes now have separately checked finite obstructions
to reaching the unchanged 730-board C target by the end of their current bag:

| Actual prefix from empty init | Pieces left | Certificate rows | Bytes | First adversarial draw |
|---|---:|---:|---:|---|
| L7, Z18, T24 | 4 | 2,764 | 585,968 | O |
| L7, J0 | 5 | 46,980 | 9,959,760 | O |

These results rule out an online legal-placement policy that guarantees **exact
C return within the stated remaining bag**, from those particular boards and
bag masks. They do not rule out later return, another target, another earlier
placement, a complete initial-L policy or infinite Tetris play. C is still an
uncertified candidate, not a safe set. Earlier producer failures remain recorded
as UNKNOWN; the new evidence is a separate certificate and replay receipt.

## Quantifiers and the reviewed induction

At each stored state, the witness selects one **available environment piece**.
The player then chooses a rotation/column before seeing another draw. The
verifier checks **every one of the forty responses** to that selected piece:
all four canonical rotations and columns zero through nine. Other columns
cannot produce a legal placement: `Game.play_shape` rejects columns above
`10 - width`, and all catalog widths are between one and four.

An invalid placement is not a valid response; it is not called a game loss.
Top-out stops play. Every successful placement must either name an exact checked
successor of one smaller rank, or, at rank one, finish outside C with bag zero.
The adversary may select a later piece based on the observed successor. Every
resulting draw sequence respects the remaining bag; the witness is not a claim
about a single fixed order against an omniscient player.

The soundness argument is postorder induction. At rank one, the selected draw
has no successful move into C. At greater rank, every successful move leads to
an earlier node already carrying the same obstruction for the remaining pieces.
The root therefore has no strategy guaranteeing C at the end of this bag. This
argument has been reviewed against the executable verifier; **a machine-checked
Bend/kernel soundness theorem and host/backend correspondence remain open**.
The evidence class is complete finite compiled-Game/host verification, with
explicit trusted compiler, Bun, SQLite and filesystem bridges.

## Producer, encoding and independent verifier

`research/produce-return-obstruction.mjs` is an untrusted bounded AND/OR search.
An optional positive suffix index may stop attempted refutation of a state, but
the verifier never reads or trusts that index. No missing hint or exhausted search
is accepted as negative evidence. Work/row exhaustion returns
`UNKNOWN_NO_NEGATIVE_CERTIFICATE`; partial spools are retained.

Each little-endian record has **53 U32 words / 212 bytes**:

- Ten complete column words and the actual remaining-bag mask.
- Rank and the selected adversarial piece index in O/I/S/Z/T/L/J order.
- Forty predecessor references, indexed by `10 * rotationIndex + column`.

Rank is the population count of a nonzero seven-bit mask. Nonzero references
must point to earlier records of rank one smaller with the complete actual
successor state. Zero is permitted for failed placements, or successful
rank-one outcomes outside C. A successful higher-rank move cannot omit its child.
Generated spools count every provisional negative row against their cap. Root
projection exports only reachable postorder records, without treating spool IDs
as accepted certificate IDs.

`research/verify-return-obstruction.mjs` independently decodes every row and
uses nested rotation/column constructor loops to replay all forty obligations.
It imports no producer solver, memo, hint lookup or transition adapter. It checks
actual-init prefix binding, source-state normalization/liveness, bag/rank and
piece availability, record/reference/size bounds, every complete successor,
terminal nonmembership, the exact root and complete root reachability. Before
making compact SQL keys it checks bag zero and every full U32 column <=255.
The exact target database/descriptor and certificate bytes are digest-bound.

Both tools pin current `Game.bend` SHA `ad6aae79…` and the freshly reproducible
compiled engine SHA `b1c0fbcf…`, without changing the game or compiler. Inputs and
reports are capped at one MiB, descriptors at one MiB, target/hint databases at
256 MiB and target counts at two million. The producer permits at most sixteen
million Game calls, 32,768 memo entries and 65,536 provisional negative rows.
Each spool or projected certificate is below sixteen MiB. The verifier's own
Game-call cap is sixteen million; its root-reachability marks need one byte per
record. SQL uses eight-MiB caches, no mmap and file-backed temporary storage.
These data limits do not establish a hard process or aggregate RSS bound.

## Commands and semantic controls

From the repository root, run the self-contained optional gate with a fresh path:

```sh
make -C proofs-bend test-return-obstruction \
  OBSTRUCTION_OUT=../artifacts/return-obstruction-check-new
```

It compiles the actual pinned Game and uses reachable one-/two-piece fixtures.
It checks a valid obstruction, a real winning endpoint which produces no
negative certificate, and a target extension which invalidates the old witness.
Rebound mutations must reject a missing legal response, wrong complete successor,
forward reference, unavailable adversarial piece, incorrect rank and forged
actual prefix. An actual reachable high-column fixture verifies that a compact
SQL alias cannot bypass full-word guards. One-call/one-row limits stay UNKNOWN;
completed outputs cannot be overwritten. Every child command has a fifty-wall-
second cap. No dependency, prover or toolchain upgrade is needed.

The low-level CLI orders are:

```text
produce-return-obstruction.mjs REQUEST.json GAME.mjs NEW_OUTPUT_DIRECTORY
verify-return-obstruction.mjs REQUEST.json GAME.mjs PRODUCER_REPORT.json NEW_OUTPUT_DIRECTORY
```

Use pinned Bun flags as in the existing research commands, a separate external
fifty-wall-second cap per command, and at most four actual Game workers total,
including acceptance. A request has format
`tetris-current-bag-obstruction-request-v1`, complete eleven-word `start`, actual
`prefix` piece/move pairs, `targetDescriptor` plus its digest, and `work`, `memo`,
`rowCap`. Optional `hints` contains `database` and `databaseSha256`. Current origin admission requires `prefix.length = 7 - rank`, so these requests
cover first-bag prefixes. The local row obstruction depends on the complete state
and horizon, rather than on the particular history. The fixtures produced by the
optional gate provide small executable examples. Separate workers
can search different exact roots; their output alone is not accepted evidence.

## Checked real results and reusable negative index

Prototype and delivered tools reproduce identical certificate bytes. The final
real checks use the current public verifier and a fresh compiled engine. At most
three workers run, with acceptance sequential within each worker slot.

| Prefix | Producer calls / seconds | Independent calls | Played / failed responses | Terminal responses |
|---|---:|---:|---:|---:|
| L7, Z18, T24 | 110,563 / 0.92 | 110,563 | 93,978 / 16,582 | 88,434 |
| L7, J0 | 1,881,810 / 10.48 | 1,879,202 | 1,597,322 / 281,878 | 1,503,344 |

The terminal counts include respectively 17,968 / 326,514 full-word domain
misses and 70,466 / 1,176,830 exact SQL misses. No queried terminal belongs to C.
The independently checked artifacts are under
`artifacts/c-obstruction-public-delivery/negative-checked/` and
`negative-five-checked/`. Certificate SHA-256 values:

- Four-piece: `3f1344bd7daade8bf8344c858143ec2f31e5a84cb21a804a1a347ceb6acc9fb5`.
- Five-piece: `315fc0b6fb25d1d3ba803253ad5ecc0f6a846495cf5ae7059f8cf2eaea36feef`.

Every independently verified negative row is also indexed separately in
`artifacts/c-obstruction-negative-bank/negative.sqlite`: **49,744 exact states**
across two source tables. A separate complete reconstruction checks deterministic
source/row index equality and finds **zero overlap** with the unchanged 9,085
positive facts. Counts by remaining rank are 46,817 / 2,754 / 162 / 10 / 1 for
ranks one through five. The negative index database SHA-256 is
`a6df35b9493b522608d8e3b56642f6bee39d80008d1b14210ee1f90972dad81a`.

This is target- and horizon-specific information. It can guide subsequent exact
current-bag C searches only; it cannot prune later return horizons or larger
candidate targets. No search fast path is integrated or performance improvement
promoted here. New positives still require full actual/SQL/canonical acceptance;
new negative claims need complete independent obstruction acceptance.

[NEGATIVE-REUSE.md](NEGATIVE-REUSE.md) subsequently tests raw/filtered search
lookups, rejects the hot-path candidate and adds a whole-root batch planner.
Its focused semantic gate also checks planner context/origin binding and output
preservation; no new Game or formal checker law is introduced.

[OBSTRUCTION-FOREST.md](OBSTRUCTION-FOREST.md) subsequently adds checked
composition beyond the flat certificate row cap. Its ten branch nodes and 153
freshly rechecked components rule out a guaranteed first-bag C return after I3
for every response to the next adversarial O draw. S is selected next except
after O5, where Z is selected. Existing flat limits, the negative index and
planner remain unchanged. Formal soundness and longer-horizon/safe-entry claims
remain open; run the separate `make test-return-obstruction-forest` gate for
the new protocol's controls.

## Resources, decisions and remaining obligations

Delivered producer/verifier command peak RSS is 83.72/62.36 MiB for the four-piece
case and 121.50/137.83 MiB for the five-piece case. These are observations, not
hard memory bounds or a scaling/speed comparison. The certificates fit on disk;
discovery is separate from complete record-at-a-time replay with explicit data
caps.

The new result excludes J0 after L7 for a one-bag C-return policy. It leaves the
other J placements, earlier L placements and longer return horizons open. Next
use the negative facts to avoid repeating certified subgames under this exact
objective, or independently check the remaining alternatives before excluding
an entire initial opening. C closure and initial entry into a certified closed
family remain necessary for the original infinite-play objective.

Game, public Bend laws/proofs, the positive bank, C, native SQLite/vendor, pins
and the selected boundary checkpoint remain unchanged. `RULES.md` needs no edit.
The new semantic gate and full default `make test` suite pass. The latter includes
ordinary proof checking, negative/mutation controls, Game, solid/potential,
complete-bag/parallel return, bounded-return and return-budget checks. The
receipt is `artifacts/c-obstruction-default-check/report.json`.
Kernel/external/GPU, native adapter and root Cargo/merge gates
are not repeated for this isolated host-tool change. Formal negative-checker
soundness, Rust/codec/backend correspondence, hard total-memory bounds and
infinite play remain open.

| Local stage | Audit/receipt SHA-256 | Manifest: files / bytes / SHA-256 |
|---|---|---|
| `c-obstruction-pilot` | `ff0ef06311a4268b83c7669c42cd00f09dbae013f4782ef5587609caaff46f99` | 23 / 21,139,285 / `d3e87999d7bcad23bf009f2947ac7f2418298b68f9719713293149c94f1c1747` |
| `c-obstruction-public-check` | `decab9c4dbbcbc20234121a8f64e0bf2c1219061a0804042b9a41a2cd85df296` | 69 / 204,696 / `2896df081b09bcd4962aa3cc79a362ef2fdb35b0b489c511a33c6062047ba34e` |
| `c-obstruction-public-check-02` | `d5418692834ea25509260ae7da161982d9374133b5bb283c33e8c0d0c0735f4d` | 66 / 182,504 / `9d0aaa7a578ae8996d2dad56d9d70e3410284e17d90580772a00eed54ef0a1e6` |
| `c-obstruction-final-gate` | `4b290bb62233f8a736e6f3524b2c18617c7cd671b93aa312aab2f15f82c2d0d4` | 66 / 182,374 / `0c94220ef6608963cb541d29b9665dfd4bdd7c4f1f1ac66e884e7f99660b91fe` |
| `c-obstruction-public-delivery` | `1230b9165077ad0f73aa8ed4256297c6045ac1fcd4826c417ceaed6a11829566` | 20 / 21,130,073 / `69a8ea889053b6c047c4f098e12f80358b817bade4ca6ccc666fd4cb658ddb76` |
| `c-obstruction-negative-bank` | `f80ceac3eb6b25e08f857b23f9b05432a2d0b3325616c7e983956f6e1e4e815f` | 6 / 6,242,726 / `ae2ceaf2b82f1d30f83585ad05119c4d54ad6b8793b1f4d2a6d259c1ebc5f87e` |
| `c-obstruction-default-check` | `a12b04a125f12a2228314e67fcf80671f29c61c87048347c0e37cd5b197a0930` | 2 / 10,520 / `48b65d4b443bc2e5d8f96de6f7ff170da4a075a3702e393558540abc3aa5d422` |
