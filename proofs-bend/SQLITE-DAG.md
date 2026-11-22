# Native DAG search with an exact external SQL target

The native producer can now use the vendored SQLite library to search for exact
returns into a disk-backed family. This is a separate experimental runner:
existing accepted search/checkpoint backends retain their source identities.
The first empty-board full-bag pilot remains **UNKNOWN**, and the accepted
checkpoint remains at 717 programs with no selected closed subset. Infinite play
is still unproved.

The subsequent [NATIVE-PREFILTER.md](NATIVE-PREFILTER.md) adds a separately
measured conservative native bitset, preserving exact SQL and the raw runner.
It accepts one further full-root return in a larger five-phase experiment;
its separate checkpoint reaches 718 programs with selected closure still empty.

[SQLITE-BOUNDED.md](SQLITE-BOUNDED.md) subsequently adds a separate runner that
permits positive early returns. This exact-duration runner remains unchanged.

## Interface and choice order

`research/SqliteDag.bend` reuses the existing `NativeDag` machine, stopping before
each depth-zero target evaluation. `SqliteDagMain.bend` queries the read-only
prepared adapter from [SQLITE.md](SQLITE.md), then resumes with that exact
Boolean. No other task/choice transition is replaced. The environment chooses
an available current piece, the machine commits one move, and future draws branch
afterward. Every new machine/cache belongs to one fixed database throughout its
query lifetime.

The runner requires positive depth and exhausted-bag height-eight endpoints.
It uses exact duration; it never ends early merely because an intermediate
state is in the family. The twenty-row Game rules, current-piece visibility
and bag refill/consumption remain unchanged. Return does not certify family safety.

Example from the repository root, with a compiled pinned Game module:

```sh
proofs-bend/scripts/bend proofs-bend/research/SqliteDagMain.bend \
  -o artifacts/sqlite-dag/native
bun --smol --no-env-file --config=proofs-bend/scripts/bunfig.toml --no-install \
  proofs-bend/research/sqlite-dag.mjs \
  --native artifacts/sqlite-dag/native --engine path/to/pinned-game.mjs \
  --database artifacts/external-exact-return/target.sqlite \
  --out artifacts/sqlite-dag/fresh-query \
  --depth 7 --work 2000000 --cache 13 --wall 45
```

The default root is empty with full bag mask 127. `--start` accepts a validated
JSON array of ten full U32 columns followed by the bag. Native work units are
machine steps, **not the JS search's Game-call budget**. The footer separately
reports transitions, work, cache hits, emitted rows and remaining fuel.

## Bounded storage and certificate boundary

The runner retains a direct-mapped memo of at most 2^16 entries (zero disables
memo), an affine read-only SQLite connection/statement and bounded search frames.
It streams postorder rows instead of retaining the whole certificate. The native
row cap is 65,536. The controller separately caps ASCII trace and binary table
bytes at eight MiB each, line buffering at 2,048 bytes, retained stderr at 4,096
characters, and wall time at sixty seconds. Byte/wall/protocol failure kills the
producer process group. These are not proved process/aggregate memory bounds.

Full-word bag/column guards precede compact keys. Every in-domain terminal uses
exact SQL. Database failures remain errors. Producer negatives, work/row/byte/
wall exhaustion, malformed output and database errors become **UNKNOWN** with
no installable table; partial traces/tables and raw verdicts are retained.
Invalid CLI/state domains reject before creating output. At the native row cap,
the unperformed emit step is refunded so `work + left = budget` stays exact.

The driver binds binary, engine, database, nineteen declared source identities
including C/JS SQLite effects, and verifier/adapter hashes. Binary, database and
sources are checked again afterward. Streaming `GraphVerifier` checks all emitted
rows against actual Game and Boundary. A driver WIN still needs complete actual
replay, independent SQL inclusion, canonical compiled exact-leaf-Atlas acceptance
and both full rejection controls. Root-reachable projections are required when
backtracking emits unused rows. Host-derived exports cannot claim a fresh native
run. Source/binary hashes are provenance, not a compilation/backend theorem.

## Finite integration coverage

`make test-sqlite-dag SQLITE_DAG_OUT=../artifacts/fresh-sqlite-dag-check` runs the
self-contained tests. `artifacts/sqlite-dag/check-01/report.json` passes 34
commands and fourteen discovery attempts:

- Six fixture positives at cache powers 0, 1 and 13: one-piece O returns and
  both O/I orders. The two-piece family has all 204 actual endpoints.
- Separate all-row/all-order actual replay, independent Python SQL inclusion,
  canonical compiled Bend leaf-Atlas acceptance, and full removed-leaf/wrong-bag
  rejection controls for every positive.
- Empty/wrong-current-piece families yield raw LOSE but official UNKNOWN.
  Work exhaustion and a missing-schema database also stay UNKNOWN.
- Separate byte/wall protocol stubs exercise those caps; they are never treated
  as native source evidence or installed programs. Invalid depth/cache, fractional
  states and oversized byte limits reject before creating output.

The pure overlay passes ordinary source checking under unchanged limits, with
no search-correctness law claimed. The effectful main compiles as a runtime
application; no foreign-proof exception is enabled. Existing native exact,
bounded and frontier integration gates pass without producer/checker changes.
The six fixture graphs are not added to the 717-program worklist or called safe.

## Raw full-bag pilot and next optimization

The initial empty-board/full-bag query uses the unchanged 986,580-state SQL family,
cache power 13, two million machine-work units, eight-MiB trace/table caps, one
runtime thread, GPU off and a forty-five-second wall cap. It exhausts work and
remains UNKNOWN: **595,960 Game calls, 1,079 candidate rows and 500 cache hits**,
in **12.268 observed seconds**. Its 80,114-byte trace and 112,216-byte partial
table remain unaccepted. No losing-state, exclusion or closure conclusion follows.

One completed rank-six response is projected from that partial table: the actual
initial O hard drop at zero-based column eight, followed by six pieces. Its
931-row graph passes fresh full 720-order actual replay, independent full-word
SQL inclusion, canonical compiled exact-leaf-Atlas acceptance and both full
rejection controls, reaching 331 distinct leaves. The original full-root UNKNOWN
remains unchanged. This checked subgame is not installed as a complete root.
The captured candidate, exact source-row mapping, truthful projection export and
all receipts are under `artifacts/sqlite-dag/captured/`; checks take 3.29 seconds.

The timed command's maximum RSS is 58,048,512 bytes (55.36 MiB), a component
observation rather than a hard/aggregate bound. Its timing overlaps native
regression checks. Work/score/memo policies differ from JS; these measurements
are not a controlled backend speed or memory comparison.

Full project `make test`, `make test-native-return`, `make test-sqlite-dag` and
the pure overlay source check pass. The initial compile's missing reusable
depth binder is corrected without changing behavior/limits; its log remains.
Sources, fixed-work pilot, checked projection, native baseline snapshot and
regression logs are retained under ignored `artifacts/sqlite-dag/`.
The 286-file retained manifest (2,228,361 bytes) is
`artifacts/sqlite-dag/manifest.json`, SHA-256
`509ee76f188a95433e9edc8888dc49a321148472e83cb39ac7322249c6c48cea`.

Frequent SQL/IO calls are a performance lead. Next, evaluate the existing
conservative bitset before exact SQL, with full member/guard checks and equal-
work/identical-certificate comparisons. Existing accepted backends stay fixed.
Ordinary limits remain ten CPU / sixty wall seconds. Optional kernel/external/
GPU/root Cargo/merge gates, formal Rust correspondence and host/file/decoder/
backend/completeness proofs remain open. Certified closure and guaranteed safe
entry remain the full goal.
