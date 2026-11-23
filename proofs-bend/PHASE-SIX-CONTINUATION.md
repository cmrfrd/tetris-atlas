# A literal J continuation after one T24 terminal board

[Examples/T24LeafJReturn.bend](Examples/T24LeafJReturn.bend) supplies two closed
ordinary-checker claims about a concrete next-bag response. They use the same
canonical Bend Game and generic online return-tree definitions as the existing
T24 proof. This is a conditional one-boundary/one-current-piece result; complete
seven-choice boundary coverage, target closure and infinite play remain open.

## Exact finite claim

The exhausted starting boundary has column words
`[0,0,0,0,3,7,7,7,15,7]` and bag zero. This eighteen-cell board is one literal
terminal state of the previously checked T24 program. Drawing **J** refills the
bag, then **R90 at zero-based column 2** clears zero rows and produces
`[0,0,1,7,3,7,7,7,15,7]`, with remaining mask **63**.

From that exact successor, a nonempty reusable online `ReturnTree`, structurally
bounded by six responses, reaches the single exhausted board
`[0,0,0,3,1,3,3,3,7,15]`. The environment chooses each currently available piece
before the tree chooses its move. All **720 residual O/I/S/Z/T/L orders** reach
that same sixteen-cell board. Neither the literal target name `Atlas` nor its
membership in candidate C establishes a continuing policy from it.

The first law proves actual refill/draw/play through `History.GameHistory`.
The second constructs `ReturnDag.Program` using 63 local compositional programs,
192 available edges and one literal terminal state. It imports no host IO,
SQLite effects, foreign definitions, admissions or second game model. The
default `make check` has a separate entry under the unchanged ten-CPU-second /
sixty-wall-second limit. The initial ordinary check passes in 2.55 observed wall
seconds, 2.92 user / 0.15 system seconds, with 249,970,688-byte observed RSS.

A clean reviewer, spawned without parent history, back-translates the frozen
claims before proof generation and finds no premise/empty-program vacuity. The
review confirms the exact literal states, online choice order, six-step bound,
singleton exhausted target and excluded stronger claims. An initial reviewer
with inherited context is stopped and supplies no approval. Frozen statements,
review bindings and actual transition extraction remain under ignored artifacts.
External lawcheck/falsify/statechart and optional kernel verdict are not run;
ordinary checking and the concrete controls do not replace those gates.

## Phase-compatible discovery

T24's 41 terminal boards have eight or eighteen cells. Adding a full bag changes
cell phase by eight modulo ten, by the existing four-cells-added / ten-per-clear
conservation laws. Continuation from either kind therefore requires terminal
phase six. The large preceding phase-eight hint family cannot supply that
current-bag continuation by itself.

The new source lane seeds all **82 phase-six C boards**, retaining C's unchanged
identity. It explores parent and pre-clear height eight with parent cell caps
`18 + 4*(7-rank)`, covering both T24 terminal cell counts. These are discovery
restrictions; the Game remains twenty rows, and omissions are UNKNOWN.

Each source keeps sixteen million actual Game calls, fifty wall seconds with a
forty-second internal stop, 65,536 combined generated/imported/partial/unused
positive rows, 262,144 offers, 64 million geometry proposals, eight source FDs
and eight-MiB SQL caches with no mmap and disk temporary storage. At most four
actual Game workers run across discovery and acceptance. These controls do not
prove a hard bound on aggregate process memory.

Every retained physical row passes fresh actual Game replay, per-root compiled
Bend acceptance, both complete leaf controls, independent exact terminal SQL
membership and raw-byte index reconstruction. Missing older compatible roots
are freshly compacted and rechecked before higher-rank propagation: 770 at rank
three and 59 at rank four; all 546 eligible old rank-five roots are already
present. Offer caps affect five rank-two, thirteen rank-three and nine rank-four
scans. Their incomplete enumeration remains UNKNOWN; no negative-game claim is
inferred from a capped or empty source.

The final phase-six source union has **415,956 distinct conditional states**:

| Remaining rank | Distinct states |
|---:|---:|
| 1 | 24,252 |
| 2 | 197,033 |
| 3 | 151,589 |
| 4 | 40,671 |
| 5 | 2,382 |
| 6 | 29 |

The raw union and receipt-index imports agree exactly on full state/source/row
bindings. With the unchanged earlier bank, the merged index has 1,881,713 facts
and 1,622 sources in a 1,210,844-byte catalog; 380,098 facts are newly eligible.
Negative overlap with the same-target/current-bag checked obstruction bank is
zero. All 141 source tables / 1,097,734 physical rows / 1,151 complete range
receipts pass their required checks. These physical rows include repeated
dependencies and are not distinct states or new universal theorems.

## Concrete origins and controls

A fresh actual-game census tries all 280 first-piece/action combinations at
each of C's 555 phase-eight boundaries: **155,400 Game calls**. Only two
boundary/current-piece pairs hit the new rank-six catalog. One is the T24/J
response proved above; none of these boundaries has all seven responses. Rank
seven is not produced because represented child mask 125 is absent. These
catalog misses do not rule out other programs or longer horizons.

The projected 63-row J component independently passes its requested concrete
exhausted-boundary origin, all-row/all-720-order actual replay, complete singleton
C membership, compiled exact Bend acceptance and both leaf controls. The empty
origin checker is not reused for this different starting state. A rebound
legal-but-wrong J move is rejected by actual complete-successor comparison.

The phase-eight compatibility control reproduces the prior 65,536-row table,
all 89,319 raw offers and 535,285 Game calls exactly under the prior cell/phase
settings. One-call and one-row controls return UNKNOWN with no parent; the row
control retains one charged imported row. A valid single-root mirror passes,
then a hash-rebound available move of 40 is rejected semantically. The exact
merged index also passes its independent raw-reference audit.

Three maintained ordinary mutations target the new literal prefix column,
terminal bag and first O response. The target-bag mutation is expected to fail
in the shared `leaf_1` helper, which diagnoses target dependence; it is not an
isolated law-section rejection. All three are rejected at their expected proof
sites after their unmodified entries pass. Final `make test` passes in **331.25
observed seconds**: 115 general / 31 example law declarations, 34 core and 81
specification/certificate mutation rejections, and 26 negative controls. The
unchanged finite game/solid/potential/return/bounded-return/budget checks also
pass. Its report is `default-check/report.json` under the evidence directory.

## Evidence and remaining work

Sources, frozen catalogs, logs, full acceptance receipts and rejected controls
are retained under ignored `artifacts/c-phase-six-continuations/`. The J table
has SHA-256 `31efa1093200eb2af4d9858dcbc96589484b342b9aad236347c8aa7c16210bb2`.
The merged database has SHA-256
`0658d53cdaf54370c7818302235a3f24e80e2c99c8ec388df5238727916a9da4`.
The catalog has SHA-256
`edf45233987607875cb9e0534d79ef3af772dcc846914e4c0293e0e75e1ec58b`.
The public literal source has SHA-256
`81dbf5cea45f00c6ee9674530b276c8ecd36837f6b04f066c5d5c4584ab5a676`;
`literal-audit.json` binds every state, edge, line count, reference and public
claim to the accepted bytes and frozen clean-reviewed statements. Byte-identical
proof reproduction is retained. The final source/task/origin audit has SHA-256
`fe8217b6ea299ba0dd21b1e2f3cf671225136b2ccfbd96c3ee329005e18c6ed8`.
Game, generic proofs, target C, the selected old checkpoint, toolchain and
SQLite vendor/adapter are unchanged from `17d6b0f1`. Native, JS/Wasm, GPU, Rust
workspace and root-main merge gates are not repeated for this proof/data work.
Formal Rust/host/file/compiler correspondence remains open.

This increment proves a concrete next-bag branch after a T24 terminal state.
Other first draws at that boundary, other T24 terminal boards, complete entry
for the other six initial pieces, and a nonempty certified closed set remain
unresolved. A safe set needs every allowed draw and continuing successors,
including all later bag phases; this single J continuation supplies neither
that closure nor an infinite-play theorem.
