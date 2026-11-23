# Composing finite return obstructions on disk

The forest checker extends [RETURN-OBSTRUCTION.md](RETURN-OBSTRUCTION.md) with
rank-decreasing links between independently rechecked component certificates.
It addresses certificate size: a large flat negative DAG can exceed the existing
65,536-row cap even when each smaller component fits. It does not change the
goal from infinite play to bounded return. A rejected finite target/opening can
guide the next search; certification of a safe family and guaranteed initial
entry remain necessary.

## Quantifiers and acceptance

Each branch node selects one available environment piece, then covers every
rotation/column response. Every successful move must lead to the exact complete
state and remaining bag of a lower-rank branch or a checked flat component.
Invalid placements and top-out are distinguished; neither supplies a successful
response. Components use the existing terminal nonmembership checks against
the exact frozen target. No future draw is inspected before a player response.

Soundness is rank induction. Flat component acceptance supplies its finite
obstruction; a branch whose every successful response reaches a lower-rank
obstruction also has one. Strict bag-rank decrease excludes circular assumptions.
The target, full state, current-bag horizon and actual-prefix admission must
agree. Component histories can differ from an incoming action's history when
complete successors agree: future Game transitions depend on that exact board
and bag, not on a hidden history. This is a reviewed host argument; formal Bend/
kernel soundness and host/serialized/backend correspondence remain open.

`research/check-return-obstruction-forest.py` is the complete checker. It creates
fresh output and invokes the current independent flat verifier on **every**
component. Supplied receipts cannot replace this replay. After all components
pass, it invokes `verify-return-obstruction-branches.mjs` to check actual origins,
all forty branch responses, exact successors, rank decrease, references and
complete root reachability. Unused components/nodes reject. The wrapper binds
manifest, source, engine, target, component requests/reports/certificates and
fresh receipts. Its internal branch helper alone deliberately reports only
`PASS_OBSTRUCTION_FOREST_BRANCH_EDGES_ONLY`; that is not complete acceptance.

The checker reads component certificates record by record through the existing
flat verifier. It holds manifest metadata and bounded per-component marks, not
the expanded strategy tree or all certificate rows simultaneously. It requires
no dependency or toolchain installation and keeps foreign IO outside Bend proof
closures. Game and its canonical orientation catalog are unchanged.

## Interface and bounds

From the repository root, using absolute paths in manifest file references:

```text
python3 proofs-bend/research/check-return-obstruction-forest.py \
  FOREST.json GAME.mjs NEW_OUTPUT_DIRECTORY --workers 4
```

The manifest format is `tetris-current-bag-obstruction-forest-v1`, horizon
`current-bag-exact`. It contains a branch `root` ID, `nodes`, `components`, pinned
`engineSha256`, and exact `targetDescriptor`/digest. Each item has a unique ID,
eleven full U32 `start` words and an actual first-bag `prefix`. Branches have
`piece` and exactly forty `children`: an item ID for success, null for failure.
Components bind `request`, `requestSha256`, `report` and `reportSha256` for the
existing flat format. Rank is computed from the actual nonzero bag mask.

JSON files are limited to one MiB; total branch/component items to 4,096.
Each flat certificate retains its 65,536-row/sixteen-MiB limits. The forest adds
an explicit one-GiB bound on combined component certificate bytes; it does not
increase any component's row/work cap. This bounds stored input, not total
process RSS or total retained experiment output. Target files retain the
256-MiB/two-million-state caps. Hashing streams 64-KiB blocks. Each SQL connection
uses an eight-MiB page cache and zero mmap. Each component and branch command
retains a fifty-wall-second ceiling and sixteen-million-call verifier ceiling.
The overall batch can take longer. One through four workers are supported;
count overlapping discovery and acceptance cohorts toward the project-wide
maximum of four actual Game workers. Timeouts and failed checks are UNKNOWN.

The self-contained optional semantic gate is:

```sh
make -C proofs-bend test-return-obstruction-forest \
  OBSTRUCTION_FOREST_OUT=../artifacts/obstruction-forest-check-new
```

It compiles pinned Game and generates a reachable two-piece fixture against an
empty exact target. Controls cover missing/wrong children, cycles, unavailable
draws, forged origins, unused components, duplicate IDs, missing responses,
changed horizon, fully rebound target extension, a forged component receipt
with a semantically bad certificate, and preservation of completed output.
Passing this finite gate does not establish a formal soundness theorem.

## Checked I3 result

The complete forest in `artifacts/c-i3-obstruction-forest/forest.json` passes
fresh independent acceptance. It proves, under the reviewed host-checker rank
argument, that **after I3 from actual empty init, no online policy guarantees
C membership at the end of the first bag**. C is the unchanged 730-state target,
not a certified safe family. Other first I placements, later entry and other
targets remain open; this is not an unrestricted Tetris loss theorem.

The environment draws O after I3. Every one of the forty player responses is
checked, covering nine distinct successful O successors. At eight successors
the next adversarial draw is S; after O5 it is Z. Those nine branch nodes cover
all forty responses again, referencing 153 four-piece components. Their actual
three-drop origins and all transitive rows are checked. The complete witness
contains ten branch nodes and **3,097,865 stored component-row occurrences**;
that count is not a count of distinct states across components.

Each component remains below the existing row cap. The combined certificates
are **656,747,380 bytes (626.32 MiB)** on disk. The independent verifier makes
123,915,059 component Game calls plus 897 branch/origin calls. It checks
102,225,284 terminal responses: 36,464,870 fail the full-word compact-target
domain guard and 65,760,414 are exact SQL nonmembers. No terminal query hits C.
An additional streaming comparison of every stored row and branch against the
9,259 checked positive facts finds zero overlap. This separate consistency
check cannot substitute for negative replay.

Acceptance report SHA-256:
`d969fb4e5291763cda1b0b965099582ec90f9b77cde0874ff2675c71f66f31e5`.
Forest manifest SHA-256:
`b141ad81223340eb3d3e1113662f1d4a824fb273769effc8dd777267e6642dcd`.
Full audit SHA-256:
`43a302676be7d4982ec3f56361ccf8ece8314202c684f130003faf42ec5dc793`.

### Discovery and retained failed decomposition

The experiment starts at `c1b93795`, using unchanged Game/engine, pinned Bend
2.0.40, Bun 1.3.9 and the 962-table positive bank from
[C-I3-RESPONSES.md](C-I3-RESPONSES.md). It first proposes S at all nine O
successors. The 153-component batch produces 151 negative candidates and two
UNKNOWNs; neither UNKNOWN reaches its work or row cap. One is already a positive bank root;
the other finds no negative certificate after 1,995,782 calls. Neither is treated
as a negative. Their requests, reports and spools remain unchanged.

A fresh finite profile of the O5 parent finds a positive S interface and no
direct positive-bank hit for Z/T/L/J. It chooses Z as the smaller zero-hit split;
these are discovery hints only. Seventeen new Z components all produce negative
candidates. Replacing the O5 decomposition removes all seventeen original S
components from the accepted forest, including the fifteen negative candidates
that no longer serve that forest. They remain retained as unaccepted historical
artifacts; only the final 153 selected components count in its acceptance.

| Production stage | Negative candidates / UNKNOWNs | Calls | Overall seconds |
|---|---|---:|---:|
| Original S decomposition | 151 / 2 | 124,484,247 | 364.74 |
| Replacement Z decomposition | 17 / 0 | 14,408,663 | 39.29 |

All production commands use four million calls, 32,768 memo entries, 65,536
provisional negative rows and fifty wall seconds each, with four workers total.
The initial decomposition and alternate profile use 401 and 242 actual calls
respectively. A first component also receives a separate pilot replay. Batch
times exclude that earlier pilot and are not a paired throughput comparison.

The final full verifier uses two workers while the default suite can use two,
respecting four actual Game workers across cohorts. Full forest acceptance takes
359.74 seconds in that contended run. Component-command peak RSS ranges from
123.06 to 132.52 MiB. Controller/aggregate RSS and hard total-memory bounds are
not measured or proved. Low retained certificate data and bounded component
marks do not establish a runtime garbage-collection or process-memory theorem.

The old 49,744-fact negative index and whole-root planner format are unchanged;
forest acceptance is not automatically imported into either. The positive bank,
target C and selected 730-program boundary checkpoint are unchanged. This result
settles the finite I3 opening claim separately from the original UNKNOWN attempt
records. The complete T response remains valid; all other complete initial-piece
responses and entry into a certified closed family remain open. Further one-bag
C search using I3 cannot supply that missing entry policy. Next use a different
I placement, a longer entry horizon, or a different exact candidate.

### Validation and provenance

The final forest semantic gate passes in `artifacts/c-obstruction-forest-gate-02/`:
nine valid components and fifteen rejection controls, including the fully rebound
target extension and bad-certificate/forged-receipt case. An earlier gate fails
because the fixture writes a manifest over its extended-target descriptor; the
retained failing inputs/logs identify this filename collision. Distinct fixture
filenames fix it before the fresh complete gate. No checker bypass is added.

The existing flat-obstruction semantic gate and complete default `make test`
suite also pass. Default coverage includes ordinary 114-law checking, negative
and mutation controls, Game rules, solid/potential checks, complete-bag/parallel
return, bounded-return and return-budget checks. Public Bend laws/proofs and Game
are unchanged. Native adapter/search, kernel, external/GPU, root Cargo and merge
gates are not repeated for this isolated host-checker change. `RULES.md` and
`PERFORMANCE.md` need no edit: no semantics or validated optimization is delivered.
Formal negative-checker soundness, Rust/codec/backend correspondence, safe-family
closure and the original infinite-play objective remain open.

| Artifact directory | Files / bytes | `files-manifest.json` SHA-256 |
|---|---|---|
| `c-i3-obstruction-forest` | 1,349 / 1,459,132,257 | `724406d7cb888fdf8d5554677703e9f02c09d748d73e507cfa0b55a608a53c66` |
| `c-obstruction-forest-gate` (failed fixture) | 277 / 582,495 | `d75b496417af8603756bee2ad7d7088a367a2eedf071503344f94c636d67498a` |
| `c-obstruction-forest-gate-02` | 346 / 748,942 | `230ae8d9b4474a57082a22e0e56d54d6a1a083de7ab6ea868e60ff0d62ffe750` |
| `c-obstruction-forest-flat-gate` | 75 / 194,196 | `626d8e09bca326cdfaf135c2c3d4ef8e0faf8e15a807c1e9f225a4a0e98c4e0f` |
| `c-obstruction-forest-default-check` | 2 / 9,969 | `e06cc47ce27242fe6b4c259611afdc84690b4f7beb751e4096362261f911dab0` |

The full wrapper/branch checker source hashes are respectively
`402dbcd67ea595facd6b2285722fd0e0e98f3fbdbb92e2b5af200e32b801a026`
and `d78167b695a8defb402b1b0a658d64d03cd63a5b30820e29ba3eb63cd00ec33f`.
The unchanged flat verifier is bound by the aggregate receipt. Generated data,
logs and raw certificates stay under ignored `artifacts/`; they are not committed.
