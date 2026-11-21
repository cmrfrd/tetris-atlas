# Checked finite return graphs

`Laws.return_graph_sound` now passes the ordinary Bend checker. For any finite
postorder graph, target, requested root, complete starting state and depth, if
`ReturnDag.accepts` is true, it constructs a nonempty `ReturnTree` that passes
the existing return checker from exactly that state and has structural response
depth at most the requested bound. The existing `return_tree_sound` theorem then
gives admitted states, actual successful responses to every legal current piece
and target membership at every reached leaf. No target-closure or infinite-play
conclusion follows merely from a height bound or a supplied target list.

## Representation and checks

`Rules/ReturnDag.bend` contains the pure reference checker. A row stores its
positive ID, remaining depth, complete state and seven move/reference pairs in
O/I/S/Z/T/L/J order. Rows are a newest-first list, with consecutive IDs down to
one. Each reference searches only older rows. A move is `rotation * 10 + column`
for codes 0..39; unavailable pieces require code 40 and reference zero.

Each local check requires a normalized live board and seven-bit bag, then checks
all seven actual draws. Available draws must produce `Played` from the stored
move. A depth-one edge must have reference zero and reach a valid target state.
A deeper edge must name an older row with exactly the actual successor board,
remaining bag and depth one smaller. Missing references, invalid moves and
`TopOut` fail. Acceptance also checks the requested root's state and depth.
An exhausted mask reaches the next bag through actual `Game.draw` refill.

Targets retain the existing meanings: exact full-state membership in a supplied
`Atlas` list, or exhausted bag plus maximum board height for `Boundary`. `SolidBoundary`
additionally requires every column to be a contiguous occupied floor prefix.
Its exact bitwise/structural interpretation is proved separately. None of these
predicates means that a continuation is possible. The current-piece response is
fixed before the child sees any future draw; separate future-order plans cannot
satisfy the checker.

## Proof and its limits

`Proofs/ReturnDag.bend` builds accepted tree certificates for the finite list of
older nodes, retrieves the referenced certificate, transports it along exact
state/rank equalities, and assembles seven checked response edges. Terminal
edges use `Finish`. Unavailable edges receive harmless `Finish` children. Every
row yields a `Respond` root. The proof tracks the recursive `bounded` predicate
through child depths and the requested root's rank equality.

The conclusion gives an upper bound, rather than an exact-duration theorem or
an edge-by-edge identity between the graph and the existential tree. It proves
no stationary policy, reachability of arbitrary input states, concrete full-bag
certificate existence, target closure, infinite survival or Rust correspondence.
The mathematical witness can unfold shared descendants into a tree; this is not
a claim that a huge concrete proof term will fit the root checking budget.

The generic statement and two ground examples received separate blind literal
reviews before their proofs were written. The first draft lacked an explicit
depth guarantee; it was strengthened and reviewed again. Literal examples prove
acceptance of an O-only partial bag and both O/I remaining orders. They begin
with empty boards and masks 1/3, not a fresh full bag. The two-piece example uses
two distinct descendants, so it is not claimed as a sharing example.
Comment-stripped snapshots, hashes, review interpretations and development logs
are retained under `artifacts/dag-proof/`.

## Computational acceptance and storage boundary

The host's binary format stores ascending 104-byte rows; the typed model uses
reversed lists and explicit IDs. `research/check-dag-bend.mjs` validates metadata
and typed Nat/U32 ranges, replays binary references independently, constructs the
typed list and calls compiled pure Bend `ReturnDag.accepts`. This optional lane
materializes one graph, capped at 64 MiB of binary input; that cap is not an RSS
cap. The default parallel host verifier continues to use bounded row buffers and
disk lookups, as documented in `NATIVE-RETURN.md`. The reference list checker can
make quadratically many lookup steps; it is not the throughput lane.

The existing first-bag height-four graph and the two hardest height-six
continuations all pass compiled pure Bend graph checking: 5,561, 3,326 and 3,535
rows respectively, each covering 5,040 next-bag orders. Reports retain original
root/report hashes and checker SHA-256
`8effd0f52c56f7772f98afe7a860322ce296a5116b25e7c988394426e09cc0b2`.
These are computational large-instance acceptances, not imported literal
full-bag proof terms. File decoding, the fast disk lookup/parallel orchestration
and compiler-backend correspondence are not formally proved by the typed-core
soundness theorem. The optional BendTT kernel gate remains unrun.

From the worktree root:

```sh
./proofs-bend/scripts/bend proofs-bend/Rules/ReturnDag.bend \
  -o artifacts/dag-proof/checker.mjs
bun --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/check-dag-bend.mjs artifacts/parallel-return/game.mjs \
  artifacts/dag-proof/checker.mjs artifacts/dag-return/my-run/report.json \
  artifacts/dag-proof/my-acceptance.json
```

Use an accepted graph report from the native guide's fresh-run command. The
existing pinned Bun/compiler setup applies; no dependencies were added.

## Validation and next obligation

The full ordinary suite passes with 86 public laws, nineteen examples, 34 core
and 33 spec/certificate mutations. The updated negative suite rejects twelve
controls, including an empty graph claiming progress and a response claiming
zero depth. Nine new isolated mutations remove top-out, successor, rank, target,
J, older-node checking, missing-reference or root state/depth obligations; each
has a passing original control and fails the relevant generic proof.

The extended native suite passes full-bag typed graph acceptance, nine direct
semantic rejection cases, three raw-value rejection cases, fractional report
height/root rejection and structural-bound
controls, alongside all previous serial/parallel checks. Game.bend remains
byte-identical to `167ef832`. Optional BendTT/external audits, remote/GPU/native
exhaustive checks and unrelated Rust/performance merge gates remain unrun.
The next substantive search obligation is a closed family containing the real
empty initial state or guaranteeing its entry; none has been supplied yet.


`check-dag-bend.mjs` and the serial/parallel host verifier now use an explicit
report target kind: boundary by default for older reports, or solid. Both original
entry graphs and five continuation graphs pass directly under the proved
`SolidBoundary` interpretation, as documented in `SOLID-BOUNDARY.md`. The generic
graph theorem already quantifies over the target; its statement is unchanged.
Native producer headers bind the requested kind, and an unknown/null kind or
mismatched live header is rejected. Stronger-target derived manifests retain the
original report digest; rechecking a changed target asserts a new claim.


## Duration selection

The default graph lane remains exact. An explicit bounded lane now uses the same
104-byte rows with `termination: "bounded"` in generation/replay reports and live
headers. Missing duration means exact; unknown/null modes reject. Only bounded
mode permits a zero child reference above rank one, and its actual successor
must still be admitted and satisfy the target. Positive references remain exact
older successor/rank matches. The root always requires a real stored response.
`BOUNDED-RETURN.md` records four ordinary Bend laws, producer/replay integration
and the separately compiled checker. Bounded path counts are reported as null;
no decoder/backend or safe-family closure proof follows from mode support.


`VARIABLE-FRONTIER.md` adds full-replay endpoint extraction after a matching
compiled acceptance. A backwards disk-mark pass selects every requested-root
reachable edge, writing actual 44-byte successor states plus placement duration.
SQLite deduplication preserves state-duration pairs and distinct complete states.
Seven small fixtures agree with an independent DFS oracle; integrity and semantic
rejections pass. This supplies no graph/decoder theorem or safe-family closure.
