# Variable-duration return frontiers

Bounded return graphs can stop after different numbers of placements on different
branches. `research/dag-frontier.mjs` and `research/dag-frontier.py` collect their
actual reachable endpoint states using disk-backed reachability and a bounded
SQLite page cache. They support the exact lane too. This is computational
certificate plumbing, not a new Bend theorem or a closed safe-family witness.

## Acceptance chain and coverage

The extractor requires an identified WIN graph report, its previously recorded
compiled-Bend acceptance, and the matching engine/checker libraries. It checks
report/receipt/library identities and duration mode, then independently replays
every stored graph row with actual Game transitions and target admission. It
checks the table digest, exact requested root and recorded counts. Unreachable
stored rows still have to be valid; they do not become endpoint obligations for
the selected root.

After full replay, a one-byte-per-node disk file marks the requested root.
Scanning IDs backwards visits each marked row and marks every positive child.
Postorder references always point to smaller IDs, so no child can have already
been passed over. A final scan rejects unresolved marks. The actual successor
of each reachable terminal edge is written as eleven U32 words followed by its
placement duration: **48 bytes** per physical edge. States retain all ten column
words and the complete remaining-bag word.

Positive references lower rank by one, so a terminal edge at rank `r` has duration
`requestedDepth - r + 1`. The extractor also checks actual successful plays,
state admission, target membership, positive bounded duration, exhausted bag,
legal bag-completion length and occupied-cell phase. The independent test oracle
computes duration by traversed edges rather than this rank subtraction.

These records represent reachable physical terminal edges, not expanded draw
orders or multiplicities. Shared graph nodes are visited once. Exact endpoint
membership needs every reachable edge, rather than a count of all paths leading
to it. `logicalPaths` stays null for bounded reports; no exact order count is
inferred from the number of extracted records.

## Census and memory

The Python stage checks the extraction receipt and stream digest/count, then
independently checks raw ceiling/height, normalization, exhausted bag, solid
columns when requested, legal completion duration and cell phase. It stores an
exact `(44-byte state, duration)` primary key in SQLite, reporting both unique
complete states and unique state-duration pairs. States reached at two different
durations remain one game state but retain both durations for auditing.

Extraction buffers hold 512 graph rows (53,248 bytes), one mark byte and one
48-byte output record. Reachability lives on disk; no graph array, endpoint set,
expanded tree or order-weight map is kept by the production extractor. The
census reads 4,096 records (196,608 bytes) per batch, uses an 8 MiB SQLite page
cache, disk temporary storage and streaming hashes, including for the database.
These are component buffer/cache settings, not a proved process or pipeline RSS
cap. On the retained 8,447-row mixed fixture, one sequential `/usr/bin/time -l`
measurement reports 77,234,176 bytes maximum RSS / 0.27 seconds wall for the Bun
extractor, and 23,822,336 bytes / 0.06 seconds for the Python census. These are
separate process observations on a small fixture, not a scaling or pipeline bound. Imported libraries, runtime heaps and optional earlier compiled-Bend replay
have their own memory costs. The compiled replay still materializes its graph.

Inputs retain the compiled checker's 64 MiB graph limit and metadata limit of
1 MiB. A fresh output directory/path is required. Failed extraction/census leaves
partial artifacts and supplies no successful receipt. The database is renamed
from `.partial` only after all record checks pass.

From the positive example in `BOUNDED-RETURN.md`, after its compiled acceptance:

```sh
bun --smol --no-env-file --config=scripts/bunfig.toml --no-install research/dag-frontier.mjs \
  ../artifacts/bounded-return/game.mjs ../artifacts/bounded-return/checker.mjs \
  ../artifacts/bounded-return/query/report.json ../artifacts/bounded-return/acceptance.json \
  ../artifacts/bounded-return/frontier
python3 research/dag-frontier.py ../artifacts/bounded-return/frontier/report.json \
  ../artifacts/bounded-return/frontier.sqlite
```

The receipt binds exact input/table/library/decoder hashes, the reachability-file
hash, output-stream hash, duration histogram and resource settings. Consumers
must retain and check this provenance; a self-supplied receipt or hash alone is
not a proof that a stream came from the graph. The extractor, decoder, receipt
chain, Python checks and compiler backends have no formal correspondence theorem.
No producer-supplied leaf export is trusted instead of actual replay.

## Finite controls

The native integration gate includes seven extraction/census fixtures: early O,
O/I, solid O, full-bag bounded, full-bag exact, a mixed-duration graph, and a
valid unreachable-node control. An independent in-memory DFS oracle, used only
for these small tests, agrees on reachable rows, physical terminal edges,
state-duration pairs and durations. The valid unreachable row is globally
checked but excluded from the root's frontier. An invalid unreachable row with
renewed input hashes is rejected by actual replay.

The script runs 31 commands, including nine rejecting controls: invalid
unreachable data, stale/mismatched receipts, reused outputs, altered endpoint
phase, bag, ceiling and truncation. Altered streams carry updated digests where
appropriate, so checks exercise semantics as well as integrity.

The retained mixed fixture has 8,447 reachable rows, 4,041 physical terminal
edges and 2,783 distinct complete states. Its durations are seven/fourteen:
2,742/1,299 physical edges and 1,890/893 distinct state-duration pairs. The two
endpoint cell phases are eight and six modulo ten. These are finite counts of
this test graph, not a new initial-entry result or a safe family. Source/log and
artifact identities are recorded in `artifacts/bounded-frontier/manifest.json`
(SHA-256 `f46cfac41402e15139649841a092bd06f0439bd5781f6211021533ccd3280494`).
Both `make test` and `make test-native-return` pass after the final source changes.

## Next obligation

`SURFACE-CLOSURE.md` now records shorter-first probes and integration into a
fresh H=18 candidate worklist. It has 251 checked finite roots and 85,357 open
states, with every reused positive freshly replayed and no inherited exclusions.
Continue on the actual reachable unchecked frontier and retain unresolved cases. A parent may advance by one or two bags on different branches;
its cell phase follows the actual placement count. Keep all five phases, exact
state identity, fresh target/duration cache lifetimes, UNKNOWN obligations and
independent positive replay. A finite endpoint census has no closure guarantee.
The active goal remains a certified safe family with actual new-game membership
or all-order online entry. Optional BendTT/kernel, additional skill tools,
backend/GPU and root Cargo merge gates remain unrun.
