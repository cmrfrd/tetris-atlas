# Vendored SQLite for native Bend research

At worktree revision `f17aeaf3`, all eighteen files still match the pinned vendor
manifest, including the recorded local compatibility patches. This fresh file
identity check is `artifacts/c-frontier-entry-and-closure/vendor-identities.json`.
The package requested by the user is already local; no recopy or dependency
change is needed. Native runtime receipts below are reused for the unchanged
adapter/vendor. The [merged hint index](FRONTIER-HINT-INDEX.md) is separate host
research storage; its larger fact count does not establish native throughput,
total-memory bounds, a backend replacement or target safety.

Native revalidation at recorded revision `72a16579` passes in
`artifacts/sqlite-vendor/recheck-72a16579/report.json`: all eighteen vendor
identities, 168 fixture queries, 568 finite queries against the unchanged
730-state target, transactions, typed values and missing-file/schema controls.
The package is already local and usable through `research/SqliteTarget.bend`;
no recopy, dependency installation or backend replacement is necessary.
This recheck does not establish a throughput improvement or target safety.
Default proof, kernel, JS/Wasm and root Cargo gates were not repeated because
the vendor, adapter and proof sources are unchanged.
Report SHA-256: `e651133480b8afc4bb119b7bf255d38089961a52f718e3d24095d69a8c61aaf9`.

The requested [bend-over SQLite package](https://github.com/subtleGradient/bend-over/tree/907817337700fd1b85c8afbede625b6fe1ed001a/packages/sqlite)
is copied locally under `vendor/bend-over-sqlite/`: version **0.1.0.1**, revision
`907817337700fd1b85c8afbede625b6fe1ed001a`. Its MIT-0 license and bundled
third-party notices/license texts are retained. The adjacent
`vendor/bend-over-sqlite.upstream.json` lists all eighteen original files,
upstream byte hashes, original toolchain and local modifications. No submodule,
Hub import, npm installation or compiler upgrade is needed for the native lane.

## Compatibility with the pinned compiler

Upstream targets Bend 2.0.29 and Bun 1.4.2. This project retains Bend 2.0.40 and
Bun 1.3.9. Two narrowly scoped compatibility changes are recorded by file/hash:

- Rename the SQL `Text` constructor to **`SqlText`** in the Bend source and its
  C/JS effect IDs. Current Base already defines the event constructor `Text`.
- Remove the obsolete third zero argument from nineteen C `io_eff` registrations;
  the pinned compiler accepts two arguments.

Other upstream files remain byte-identical. Upstream README examples referring
to `S.Text` need `S.SqlText` locally; its relative repository/tooling links refer
to the original upstream layout. Follow this document for project commands.

Initial unmodified checks fail on the constructor collision; after the rename,
the C compiler reports the effect-registration mismatch. Those logs are retained
under ignored `artifacts/sqlite-vendor/`. Initial local harness drafts also expose
and correct match-binder order, the IO/result boundary and pair-list quantity.
The subsequent native checks pass without changing the compiler or proof limits.

Upstream `PROOF.bend` is **not accepted by our ordinary checker**: its imported
`sqlite.bend` bundles 53 definitions depending on foreign effects. The current
checker rejects that dependency closure even though its diagnostic says no law
uses those effectful definitions. No unsafe/foreign exception is enabled, and no
upstream law is promoted to a project theorem. Separating upstream pure values
and effect wrappers, then rechecking their laws, remains future work.

## Direct native exact-target interface

[SQLITE-DAG.md](SQLITE-DAG.md) now connects this adapter to a separate native
exact-duration DAG runner. Its first full-bag pilot remains UNKNOWN; existing
accepted backends and the 717-program checkpoint are unchanged.

`research/SqliteTarget.bend` is a runtime IO module exposing:

| Operation | Result |
|---|---|
| `open(path)` | Read-only connection plus one prepared exact lookup, or an error |
| `contains(target, state)` | The returned target handle plus membership or an error |
| `close(target)` | Finalize the statement and dispose the connection |

The SQL schema is `states(key BLOB PRIMARY KEY)` with complete ten-byte keys.
The adapter checks **bag zero and all ten full U32 columns <=255 before making
the key**. It never truncates high bits or aliases a live/full bag to an exhausted
bag. Out-of-domain values return false. In-domain candidates execute the bound
`SELECT 1 FROM states WHERE key=?1`; SQL/open/bind/step failures remain errors.

One affine target owns its connection and statement. Each lookup resets and
rebinds that statement, retaining no membership cache or collected result set.
Opening configures an eight-MiB SQLite page cache, disk temporary storage, zero
mmap and query-only mode. This bounds those configured resources, not total
process memory or database size. Independent workers need independent targets.
Prefer prepared `step` over the library's collecting `query` for large scans;
do not import/export entire database images merely to perform membership tests.

Existing discovery and independent Python membership checks keep their current
backends and frozen identities. This adapter enables native Bend research access;
it has not been substituted into the accepted certificate pipeline. No search
speedup or worker-scaling improvement is claimed without an equal-workload
comparison and independent certificate rechecks.

## Checked runtime coverage and limitations

Run the self-contained optional native check with a fresh output path:

```sh
make test-sqlite SQLITE_OUT=../artifacts/sqlite-check-new
```

To compare finite queries against an existing external target from the repository
root, without changing it:

```sh
python3 proofs-bend/research/check-sqlite.py artifacts/sqlite-check-new \
  --target artifacts/external-exact-return/target.sqlite
```

The final recorded run `artifacts/sqlite-vendor/check-06/report.json` passes:

- All vendored file identities and the exact local patch identities.
- 168 fixture queries with repeated reset/rebind, present/absent keys, every
  column's overflow guard, U32 maximum and nonzero/full-bag rejection.
- 568 finite queries against the unchanged frozen 986,580-state SQL database,
  independently compared with Python SQLite. This does not enumerate that family.
- The original transaction/counter example, returning `Counter: 1`.
- Insert statistics, signed 64-bit minimum, renamed text values and blob round
  trips through bound native queries and scoped transaction/disposal.
- Missing-database and missing-schema controls fail explicitly, without creating
  the missing database or changing the schema fixture.

Each compile/run helper has a sixty-wall-second cap. This is executable native
compatibility evidence, not a law, kernel verdict, SQLite soundness theorem,
universal codec proof or survival certificate. SQLite C effects and the system
SQLite library remain trusted runtime dependencies outside every project proof
closure. Game, rule semantics and public law statements are unchanged.

The full project `make test` suite and the new `make test-sqlite` target pass.
Their logs and the final native report are retained under `artifacts/sqlite-vendor/`.
The 95-file manifest (2,271,722 bytes) is `artifacts/sqlite-vendor/manifest.json`,
SHA-256 `7aa771e242006390042ede871ab8cbebbb57a6f1e6f015dccc1da356ea48ebc1`.
The broad whitespace check flags the original Emscripten license's trailing
space/final blank line. That license remains byte-identical; the remaining
staged files pass the whitespace check.

A fresh recheck on worktree revision `12b0c1ae` also passes, using
`python3 proofs-bend/research/check-sqlite.py artifacts/sqlite-vendor/recheck-current --target artifacts/external-exact-return/target.sqlite`
from the repository root. It verifies all eighteen vendor files and repeats the
168 fixture queries, 568 external queries, transaction/typed-value checks and
explicit missing-file/schema failures. The external database retains SHA-256
`c8357b306b3fe6c313d6747b311333370e8131b7aa854269c6f2fcf9f76de2d2`.
The new `recheck-current/report.json` has SHA-256
`2998d01354e1fd1fb96dac2b450c08e98cba01a689182b560e346436c3d8cd1d`.
No vendor, adapter, Game, proof or toolchain changes were needed. Default proof,
kernel and root workspace gates were not repeated for this documentation-only
revalidation; the runtime evidence retains the limitations above.

The copied JS host uses SQLite Wasm, with an additional pinned upstream npm
dependency. Its Bun lane rejects persistent filesystem paths. Wasm assets and
browser tooling are not installed or run here; the JS effect-name change alone
does not establish JS/backend compatibility. Native Linux and alternate SQLite
libraries also remain untested. Optional kernel/external/GPU/root Cargo/merge
gates are not run for this isolated integration.

The latest recheck on `83f495bb` passes in
`artifacts/sqlite-vendor/recheck-83f495bb/report.json` (SHA-256
`7bf9c3d29956c628dc3ef1e2327f858414453230e345d7a58146ab30c34fc359`). It again verifies the eighteen local vendor
files, 168 fixture and 568 external queries, transactions, typed values and
explicit missing-file/schema errors. The frozen target keeps its original
`c8357b30…` digest. This confirms that the requested package is already present
and usable by native Bend; no recopy, dependency upgrade or backend replacement
was needed. The ordinary proof suite and alternate backends were not repeated
for this documentation-only recheck; no new throughput or memory claim follows.


The stricter 730-state supported-root candidate in [READY-TARGET.md](READY-TARGET.md)
also passes the unchanged native gate: eighteen vendor identities, 168 fixture
and 568 finite target queries, transaction/typed-value/reset/rebind checks and
explicit missing-file/schema controls. Its target remains SHA
`c42611222eb76a4985bdbc0d5b4e4dc088b117f0eafdb5986802f090c1d7efba`;
`artifacts/ready-target-730/native-check/report.json` has SHA
`422335bcf94dc98b5d06760ad1066eecef44053ef591d023cfdfad0a2c5d42ed`.
No adapter/vendor or toolchain change is made. This is finite native compatibility
for new data, with separate complete host source-set checks; it does not certify
target safety, enumerate all native target queries or prove the foreign backend.

The first-T milestone recheck also passes using the unchanged native adapter:
`python3 proofs-bend/research/check-sqlite.py artifacts/sqlite-vendor/recheck-first-t --target artifacts/ready-target-730/target.sqlite`.
It verifies all eighteen vendor identities, repeats 168 fixture and 568 external
queries plus transaction/typed-value and missing-file/schema controls, and leaves
the C database unchanged at `c4261122…`. The report SHA-256 is
`d779b327b76146fe5ade271deebb44a77562bf7784f86497c2111b57211ad368`.
The requested library is already vendored and usable; no recopy or toolchain
change is needed. This rerun establishes finite native compatibility, with no
new throughput or total-memory guarantee. JS/Wasm and kernel/default/root
workspace checks are not repeated for this documentation-only revalidation.
