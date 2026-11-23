# Reconstructing deleted full rows

Three universal ordinary Bend laws establish exact reconstruction after stable
row deletion. They apply to all raw 32-bit columns and ten-column boards,
including holes and overflow rows 20–31. The executable `Tetris/Game.bend`
remains unchanged.

| Law | Premise and guarantee |
|---|---|
| `restore_filtered_column` | Every bit selected by `removed` is one in `column`. Filtering those original row positions and restoring ones there recovers the exact original column. |
| `restore_filtered_board` | Every selected row is full across all ten columns. Filtering that subset of full rows and restoring it recovers the exact original board. |
| `restore_actual_clear` | Fuel is at least the number of original full rows. Actual `Game.clear`, initialized with that full-row mask, count zero and the corresponding done flag, can be reversed using the retained original mask. |

These are conditional reconstruction theorems. The mask uses original row
coordinates, with bit zero at the floor. It may be empty, nonadjacent or all
32 bits. The board premise allows a subset of its full rows. Neither liveness,
normalization, collective packedness nor initial reachability is required.
For arbitrary raw boards, sufficient fuel may be 32; the production four-step
budget has a separate existing normalized-placement proof.

`Rules/RowRestore.bend` is a small pure proof-facing module. `column(child,
removed)` and `board(child,removed)` insert ones at the selected original
positions. Unselected positions consume compacted child bits in their original
order. Structural `trim` retains low bits and drops the highest bit; a selected
row consumes no low child bit. Restoration discards child bits that do not fit
in the fixed-width parent. This module is outside the game runtime, and no
throughput improvement or producer adoption is claimed.

`Proofs/RowRestore.bend` proves trimming reverses the high-zero padding used by
`Cells.filter`. Induction on word width then handles an unselected row, a
selected occupied row, or the impossible selected empty row. An intersection
inclusion lemma supplies each column's premise from `Game.full_rows`. The
board result preserves all ten column positions. Finally, the existing
`FullClear.exact` theorem identifies the actual cleared board with the filter;
composition establishes actual-clear reconstruction.

A fresh blind reviewer read only the three stripped statements and their pure
imports, including relevant pinned Base primitives. Its translation agrees
with the exact premises and raw-word scope, with no vacuity or bit-order issue.
Exact normalized binding is retained in `artifacts/row-restore/review/`.
The closed literal example in `Examples/RowRestore.bend` separately checks row
31, all/empty masks, separated rows and ten distinct column values.

Finite compiled checks compare the new functions with an independent coordinate
model on all 65,536 eight-bit column/mask pairs, 81 boundary pairs and 10,000
seeded covered 32-bit pairs. There are 16,593 covered cases and 59,024 cases
outside the premise; in every latter case reconstruction differs from the
original, as expected. Another 10,000 arbitrary-child cases compare the
restoration definition only. One thousand raw boards check filtering and
restoration, and one thousand actual clears check sufficient-fuel reconstruction.
The fixed seed is `0x239ab12`; 166,236 probe entry calls finish in 0.483264 seconds,
below forty internal / fifty external wall seconds. This is finite evidence,
not a backend-correctness theorem or a throughput comparison.

Focused controls reject four well-typed definition defects: zeroing a retained
low bit, restoring an empty row, consuming a child bit at a removed row and
swapping board columns. Three public-statement mutations remove the column,
board and fuel premises. Each retained default mutation also has a fresh
unmodified positive baseline. Four literal negatives demonstrate why occupied
selected bits, full selected rows and sufficient fuel are needed, and why
filtering a restored arbitrary child need not recover that child. Typed Bend
canaries instantiate the universal proofs with nonempty masks, all bits, an
overflow board, actual overflow clearing, all 32 full rows and the empty
zero-fuel case.

Final `make -C proofs-bend test` passes in 580.524299 seconds: 135 general
laws, 33 example laws, 34 Game / 106 specification-certificate mutations,
36 negatives and all existing finite integration suites. Focused ordinary
proofs, seven typed canaries, finite checks, exact review binding and all seven
targeted mutations also pass. Observed maximum child RSS is 795,607,040 bytes;
this is a component observation, not an aggregate or hard memory bound. The
unchanged checker limits remain ten CPU / sixty wall seconds per entry.
Optional BendTT kernel verdict, uninstalled external lawcheck/bend-falsify and
statechart tooling remain unrun; this adds no state-machine core. Native/SQLite
and root Rust gates are skipped because their sources are unchanged and this
is isolated work, without a root-main merge.

The first rejected core/proof drafts and compiler diagnostics remain under
`artifacts/row-restore/`. They concern affinity, zero-width word constructors,
computed pair matching and an affine tuple binder; no theorem premise was
weakened and no budget was raised. The targeted-control script's first AST
reader attempted to evaluate unrelated variable-based table rows; its corrected
reader selects only the seven literal rows. No proof verdict was inferred from
that failed harness run. The first evidence manifest captured its redirected
audit log before output finished; its metadata is retained as `audit-v1.json`
and `manifest-v1.json`. The final audit runs without that changing output and
an independent pass verifies every manifest entry's size and digest. This
metadata correction changes no source or proof verdict.

## Evidence identities

The final local audit is `artifacts/row-restore/audit.json`, SHA-256
`56b93de2075ab332ec7c7f411032ff3898e7327088f75710f4cf041811dc60de`. Its independently checked
manifest binds 972 files / 13,216,328 bytes, SHA-256
`8baf4c523d69525e91a224ff09f3c3282812e3bc383835058599f3fe6d404c5b`.
The default log SHA-256 is
`43786621971d1987c596794ad5c8e36a8488274edecc07b7fc4891de72062f4b`.
These generated reports, diagnostics, probes and isolated mutants remain
ignored. The audit records all covered source identities, reviewed statements,
non-Base pure project closure, pinned Base digest and unrun gates.

| Delivered source | SHA-256 |
|---|---|
| `Rules/RowRestore.bend` | `f0f9e7b4b54510c6c56c26720738add771ecb2ec57622cfc449aff32a8b73d63` |
| `Proofs/RowRestore.bend` | `7222401d1c3be5f33bf41c0800e497680a91f7a6cb6aeb33f3860fb04a5b4080` |
| `Examples/RowRestore.bend` | `09b82bb6ad9a3c648ae42ea1635435d7fbfe52ba804f7327745bbc3246c9b922` |
| `LAWS.bend` | `6151f68abc30710138508999c05eaf8026b3a20087a0a9523f004d5494caca7d` |
| `PROOF.bend` | `889abd3cc0165e9bb5056e99ec791e0adb313420359fc59cfa9711b0be647a1a` |

## Remaining inverse-search obligations

Reconstruction requires the original mask and is not recovery of an unknown
predecessor from its child alone. It does not prove the opposite composition
on arbitrary children, legal placement existence, a host sparse-insertion
bridge, removed-mask/action/window enumeration completeness or exact inverse
search coverage. These remain separate obligations before treating an inverse
miss as an impossibility result. The retained search bank, targets and selected
checkpoint are unchanged. Safe-set closure and guaranteed empty-board entry
for every legal bag ordering remain open.
