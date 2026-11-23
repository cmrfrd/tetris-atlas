# Isolating literal proof checks from the general entry

This is the maintenance-two record at `13c4e892`. Subsequent constructor
folding is recorded in [PROOF-CONSTRUCTORS.md](PROOF-CONSTRUCTORS.md). The
source counts, declaration counts, bodies, timings and identities below refer
to this increment; the later corpus adds two helper laws and one source file.

Maintenance turn two moves twelve unreferenced example imports from
`PROOF.bend` into `Examples/ALL.bend`. Every existing law, hypothesis and proof
body is unchanged. The Game and all search/certificate data remain unchanged.
The purpose is more headroom under the fixed proof-checker CPU limit and less
repeated literal checking during general-proof mutations. This does not add a
Tetris strategy or settle safe-set closure or universal initial entry.

`Examples/FiveBag.bend` remains in the main entry because two public proofs use
its actual witnesses. The twelve other example aliases have no use in the
main proof bodies. `Examples/ALL.bend` checks those modules separately. The
large T24 and T24-leaf-J fixtures retain their own existing bounded entries.

| Default entry | Reachable non-Base files | Law declarations |
|---|---:|---:|
| `PROOF.bend` | 101 | 139: 135 public plus four FiveBag examples |
| `Examples/ALL.bend` | 66 | 25 example laws |
| `Examples/T24Return.bend` | 13 | Two example laws |
| `Examples/T24LeafJReturn.bend` | 13 | Two example laws |

Files shared between entries are counted in each row. The union is 116 pure
Bend source files and 168 law declarations: the original 115 files / 168 laws
plus the import-only aggregator. The main entry previously reached 113 files
and 164 declarations. Twelve modules and 25 literal claims leave that entry,
and remain checked through the new one. All 135 public and 33 example laws
remain in the default gate.

## One entry list and a coverage guard

`./scripts/proof_entries.py` owns the four entry paths and finite import-graph
traversal. `./scripts/check-proof-entries.py` checks that their union reaches
every source in the pure corpus: `Tetris/Game.bend`, `LAWS.bend`, `PROOF.bend`
and all Bend files under `Rules/`, `Proofs/` and `Examples/`. Base is separately
pinned with the compiler. Native/effectful research and vendor sources are not
part of this pure corpus. The shared import reader is in `proof_cases.py`.

Unknown or duplicate entries, unresolved imports and orphan source files fail
before a proof process starts. A new pure formal module must be imported by a
checked entry, directly or transitively. Experimental unfinished sources belong
under ignored artifacts until ready for this gate. Coverage is reachability,
not proof validity: every entry still has to pass the actual limited Bend
checker. Graph cycles terminate traversal; Bend validates the program itself.

`make check` runs that driver. `make verdict` uses the same complete list with
`--verdict`, expanding the optional kernel target from the earlier main-only
entry to all default proof entries. The kernel target remains unrun; no prover
or other dependency is installed. Each entry retains ten CPU / sixty wall
seconds, and resource failure leaves its obligation open. Source and checker
edits during the run invalidate it.

`make test-proof-entries` supplies eight control groups: complete-corpus
coverage, missing aggregator, orphan example, duplicate entry, unknown entry,
broken transitive import, finite cyclic graph traversal, and an actual false
literal example. Its unmodified aggregator first passes Bend. Changing one
height-envelope expected value from twelve to thirteen still passes graph
coverage and is rejected by Bend at `seven_drop_height_envelopes`. This
explicitly demonstrates the distinction between import coverage and checking.
The eight earlier snapshot/baseline controls remain in `make test` too.

The first negative-control run expected the imported alias in the diagnostic;
Bend reports the declaration's unqualified name. `entry-controls-v1.log` and
its source/log tree are retained. Correcting that exact expected name yields
the final passing control, without changing the law, mutant or checker limits.

## Measured effect

The private prototype freezes all original source hashes and makes full copied
baseline and candidate trees. Sequential A–B–B–A checks use the unchanged
limited checker; no Game search or replay overlaps them. Child CPU includes
the wrapper and its waited descendants.

| Trial | Entry | Wall seconds | Child CPU seconds |
|---|---|---:|---:|
| A1 | Original main | 7.719055 | 9.158384 |
| B1 | Reduced main | 6.586186 | 8.136610 |
| B2 | Reduced main | 6.712861 | 8.194399 |
| A2 | Original main | 7.654556 | 9.414380 |
| Additional | Example aggregator | 2.438181 | 3.255971 |

Mean main-entry wall time falls from 7.686805 to 6.649523 seconds in this small
comparison; mean child CPU falls from 9.286382 to 8.165505. The extra aggregator
check costs time once per complete gate. Checking both entries together is
more work than the old main check alone; the benefit is a cheaper main entry
for repeated general-law mutations and additional per-entry CPU headroom.
This is scoped host evidence, not a universal speedup or a Game-throughput
result. Total source text grows by an import-only module; no smaller proof
term or state representation is claimed.

Prototype sources, logs and parameters are retained under
`artifacts/proof-imports/`. The eight entry controls and eight existing snapshot
controls pass. The final `make -C proofs-bend test` passes in 327.468613 seconds:
all 135 public / 33 example laws, 48 positive baselines, 140 isolated mutants,
36 negative controls, sixteen tooling-control groups and all existing finite
integrations. The previous maintenance-one run took 351.900299 seconds; this
whole-suite timing difference is an observation, not a controlled benchmark.
Maximum observed child RSS is 634,617,856 bytes, not an aggregate or hard bound.

The independent audit uses its own import traversal and checks every original
source, all unchanged proof bodies and exact before/after claim identity. It
verifies complete coverage, all positive baseline trees, every mutant tree/log,
both control reports and the shared ordinary/kernel entry configuration. No
existing claim is dropped or weakened. The final audit is
`artifacts/proof-imports/audit.json`, SHA-256
`b2842536655d701cab31c5383cb94315dd82efb764c1642507c8f206439bdea4`. Its manifest binds
246 files / 3,270,343 bytes, SHA-256
`ce17adbef2a6f1091a8a199d5e0b80ec951038972f93b864242346ec41a75ac8`.
The full default log SHA-256 is
`50501ab734a8fd51b4f297277a45a6e1fb3e084309a015aa26f60534839bb8c5`.
All generated sources, failed/corrected controls and reports remain ignored.

| Delivered source | SHA-256 |
|---|---|
| `PROOF.bend` | `0fa012fa54a590c9b46f5418894f8477fdfcf972e7d6296f1cb44bdf5c20d274` |
| `Examples/ALL.bend` | `1e9785efa97067b703d54f14a8b467e000a5cbdac0ec941b6ef4800289a049de` |
| `LAWS.bend` | `6151f68abc30710138508999c05eaf8026b3a20087a0a9523f004d5494caca7d` |
| `scripts/proof_entries.py` | `28a3d20ccbb4acc25479f9ae70a54c4e4417d5cba6fa8362e05bb798acbd8dd8` |
| `scripts/check-proof-entries.py` | `27847c6a9a8058255d7410f40b95df7b988ee143e5e23a8cd0c374eb1d64112c` |
| `scripts/check-proof-entry-controls.py` | `964f359863fe93e8bff8848c8dd073638881325150bdb9ca44d64ef466faa2e5` |
| `scripts/proof_cases.py` | `384538e8095a0de2b10c497b3dbb8a32bc1ddb35d826451261017fc89ada56e0` |


Optional kernel verdict and external uninstalled lawcheck/bend-falsify/statechart
remain unrun. Native/SQLite and root Rust gates are skipped for unchanged
sources in this isolated worktree, without a root-main merge. Inverse host
insertion/mask/action/window completeness, safe closure and universal entry
remain open. A third maintenance turn may simplify repeated proof terms before
returning to the inverse-completeness obligations.
