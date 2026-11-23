# Frozen proof controls and fewer repeated checks

This is the first of the user's requested two–three maintenance turns for
proof compression, optimization and reusable tooling. It improves proof
iteration without changing any Bend law, proof term, game operation, mutation
or resource limit. The full safe-set/empty-board-entry goal remains open.
Next maintenance work will target repeated proof structure; a third turn is
available if another useful abstraction is justified by the evidence.

## Ordinary mutation gate

This is the maintenance-one record. Subsequent entry isolation is documented in
[PROOF-IMPORTS.md](PROOF-IMPORTS.md). The measurements and hashes below identify
the original increment. [PROOF-CONSTRUCTORS.md](PROOF-CONSTRUCTORS.md) adds
two helper laws and three contract mutants later; the current suite has 143
mutants and 49 positive entries.

The maintenance-one `make test` checked all 140 isolated mutants. There were
48 distinct unmodified entry files. Previously each mutation ran an identical
positive check again, for 280 checker invocations. That increment checks
48 positive baselines and all 140 mutants: 188 invocations, saving 92 repeated
positive checks. Every run starts with an empty baseline map. No positive
verdict is imported from a previous run or from an on-disk cache.

`./scripts/proof_cases.py` owns the common source snapshot, verdict classifiers
and mutation execution. `./scripts/check-mutations.py` retains the unchanged
mutation table and absent-piece control. The change is host-side tooling;
ordinary Bend remains the checker.

1. Freeze the project's pure Bend files plus the generated `Control.bend` as
   exact bytes (115 files at maintenance one, 116 after entry isolation, and
   117 after constructor folding).
   Validate local source paths and require every non-Base import
   to resolve inside this snapshot. Preflight every registered selector before proofs.
2. For each new entry, write and verify a separate complete unmodified tree.
   Run the same limited `check.py`, require exit zero and an exact
   `ALL PROOFS CHECK` line, and retain its positive log and digest.
3. Before reusing that result, verify that its source tree still matches the
   snapshot. Each mutant gets a fresh independent tree, checked byte-for-byte
   before and after its single intended replacement. Verify the final mutated
   tree after the checker too.
4. Every mutant must exit nonzero, print an exact `SOME PROOFS FAIL` line and
   fail at the specified function. Root `PROOF.bend` functions use
   `Laws.<name>`; other entries use the table's exact name. The earlier weaker
   substring test is no longer sufficient. All 140 previous rejection logs
   already satisfy this stricter location requirement.
5. Recheck every retained baseline and the current project/checker source
   identities before reporting success. Edits during the suite invalidate it.
   The pinned wrapper continues checking the Bun version and clean compiler
   revision on every invocation. Ten CPU / sixty wall seconds remain unchanged.

The snapshot check catches ordinary missing, added or changed source files;
it is not a hostile-filesystem isolation mechanism. Every case retains its
own source files and logs under ignored `artifacts/bend-mutations-*`. The final
`report.json` binds each mutation to its entry, target, exact failure location,
mutated source digest, baseline and rejection log digest. It also records
all frozen source/checker identities, timings and PASS/FAILED status. A failed
baseline stops before any mutant may reuse it.

Separate immutable baseline copies increase retained source-tree count from
140 to 188 for this suite. The optimization trades some ignored disk space
for fewer checker processes; it is not a source-compression or Game-throughput
claim. Baselines and mutants remain serial, without adding Game workers.

## Commands and controls

```sh
make test-proof-cases
python3 scripts/check-mutations.py
python3 scripts/check-mutations.py --positive-per-mutation
make test
```

Run these from `proofs-bend/`. The explicit comparison mode checks a fresh
positive for each mutant, still using frozen independent trees and strict
locations. At maintenance one it performed 140 positives and 140 negatives; the current
143-mutant suite performs 143 of each in that comparison mode. The default mode
has no filtering option: it always covers the complete mutation table.

`check-proof-cases.py` supplies eight control groups. It rejects changed,
missing and extra sources, an import outside the frozen tree, malformed
positive verdicts and false rejection receipts (wrong exit, banner or function).
A tiny real Bend identity core has two independently rejected mutants. Cached
and repeated-positive modes accept the same two rejections with one and two
positive checks respectively. A second cached-mode run checks a fresh positive,
showing no cross-run reuse. An invalid unmodified proof stops with FAILED,
zero admitted baselines and zero mutant verdicts. The fixture adapter delegates
to the real unchanged limited checker; it never synthesizes a Bend verdict.

These controls are part of default `make test` and also have the focused
`make test-proof-cases` target. All generated fixtures and diagnostics remain
ignored. No dependency is added.

## Validation and scope

The eight focused control groups pass. The 140-row mutation data, selectors,
expected names, prefix definitions and absent-piece fixture are unchanged.
The maintenance-one complete frozen source tree agrees exactly with the prior
row-restoration suite, accounting for that retained case's one recorded defect.
The final full default suite passes: 135 general laws, 33 example laws,
48 fresh positive baselines, all 140 isolated mutants, 36 negatives, eight
new tooling-control groups and every existing finite integration suite.

The previous recorded full default gate took 580.524299 seconds; the new gate
took 351.900299 seconds, about 228.6 seconds less in these two observations.
This is not a controlled benchmark or a universal speedup claim. Maximum
observed child RSS was 666,779,648 bytes, a component observation rather than
an aggregate or hard memory bound. The completed cohort retains 21,997 files
and 303,956,128 logical bytes under ignored artifacts. Python's ordinary local
module bytecode cache is ignored separately; proof evidence stays in artifacts.

The final independent audit verifies all 48 immutable baseline trees and all
140 mutated trees against the exact source bytes, all referenced logs, strict
failure locations, unchanged table data and the complete prior source/defect
cohort. It also checks the three fixture mode runs and failed positive control.
The audit is `artifacts/proof-tooling/audit.json`, SHA-256
`da943e188a07da58b08d725e7a0d82f83b601cfde7a115984e141bbaf3dce07d`. Its manifest SHA-256 is
`eb7239db868a11ef01fce8723b7d4991c714fb60ea09911caeedc9bfcd28c1b7`.
The full default log SHA-256 is
`87e16df7bfbce6badac05a678031b3e063da5182f4c1b3a85a637c289f81ff5e`.
The audit records final host-tool identities and the retained source/cohort
receipts. All generated artifacts remain ignored. Compiler/kernel, Game runtime,
search banks, targets and selected checkpoints are unchanged. Optional BendTT
kernel verdict and uninstalled external lawcheck/bend-falsify/statechart remain
unrun. Native/SQLite and root Rust checks are skipped for unchanged sources in
this isolated worktree, without a root-main merge.

Tooling success neither adds a safe response nor supplies closure or initial
membership. Host sparse-insertion correspondence, inverse mask/action/window
completeness, safe closure and universal empty-board entry remain open.
