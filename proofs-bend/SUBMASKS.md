# Complete bounded clear-mask enumeration

Five universal ordinary Bend laws close clear-mask coverage for fixed placement
metadata. `Rules/Submasks.bend` structurally enumerates masks and exposes a game
entry `actual(board,shape,column)`. Its support is the intersection of the
four-row placement band and the actual landed sprite's occupied rows.

| Law | Guarantee |
|---|---|
| `submask_enumeration_complete` | Every mask whose set bits lie in the supplied U32 support occurs in `masks(allowed)`. |
| `submask_enumeration_sound` | Every structural list member uses only supplied support bits. |
| `submask_enumeration_size` | General output length equals two raised to the structural set-bit count. |
| `actual_clear_mask_enumerated` | For a parent with no full rows, the actual merged full-row mask occurs in the game list. |
| `actual_clear_mask_candidates_bound` | The game list has at most sixteen entries on every raw board/canonical piece/rotation/Nat column. |

The general `masks` helper can produce exponentially many entries, up to 2^32
for an all-one support. It is not the bounded search entry and must not be called
on arbitrary dense imported masks. The game-facing `actual` entry always limits
support to at most four bits before enumeration. This is an output-cardinality
bound for each fixed placement, not an aggregate process-memory or runtime bound.
The structural recursion has width 32; internal prefix/expansion work depends on
that width and output size. No throughput comparison or producer adoption is
claimed. The runtime Game module and board representation remain unchanged.

`Member` is equality with a list head or membership in its tail, ending in
`Empty`. It refers to the actual generated list rather than a second Boolean
lookup implementation. General membership is both sound and complete. The
length theorem counts entries; a universal no-duplicates/sorting theorem is not
separately supplied. Closed literals pin their displayed orders, and finite
controls additionally check distinctness.

All 32 stored bits participate, including overflow rows 20–31. Bit zero is the
floor, and masks retain original coordinates before clearing. Zero is always
enumerated, including the singleton list `[0]` for empty support. The actual
mask-membership theorem needs only parent normalization, with no live, packed,
fit, valid-bag or reachability premise. The size bound needs none of those.
Raw clipping and columns at least ten remain covered. These candidate masks
are necessary support patterns; they need not each be achievable full-row masks.

`Proofs/Submasks.bend` transports structural membership through prefixing,
two-branch expansion and U32 wrapping. An independently assembled all-supported
predicate establishes soundness. List-length induction proves the exact count.
A word-wise intersection lemma combines `Budget.new_rows_supported` with the
actual sprite-support theorem. Projection into the band, structural subset
counts and the existing four-row band bound give the sixteen-entry bound.
No axiom or admitted obligation is added. All old laws and proof bodies remain
unchanged. The first proof draft omitted a reusable marker on the normalization
witness; its diagnostic is retained, and only that proof binder was corrected.
No public premise or checker limit changed.

A fresh blind reviewer read the five stripped statements, the closed literal
and permitted pure dependencies before proof construction. Its interpretation
matches the general-versus-game distinction, explicit premises, raw coordinate
scope and unproved broader obligations. Exact bindings remain under
`artifacts/submasks/review/`. The new literal pins empty, separated/high-bit
supports, a horizontal I's two masks `[0,16]`, and the empty sprite at column10.

Finite compiled controls enumerate all 41,449 supports with at most four set
bits across all 32 positions, all 256 low-eight-bit supports and 100 seeded
supports with up to ten bits. All 41,805 calls agree with an independent scalar
submask loop, including 677,026 generated entries, exact lengths and no duplicate
entries in that finite sample. Another 354,064 canonical placement cases include
353,415 normalized parents and 316 nonzero actual full masks; every applicable
full mask is retained and every output list obeys the bound. Seed is
`0x5ab9128f`. The 1,850,802 total probe calls finish in 1.580544 seconds, within
forty internal/fifty external wall seconds and sixteen million calls. Output
masks are processed per case, not retained as Atlas facts. These are finite
falsification results, not backend soundness or infinite-play evidence.

Eight typed canaries cover zero/high-bit completeness, high-bit soundness and
size, a real nonzero clear mask, the tight sixteen-mask vertical I case and an
invalid-column empty support. Ten mutants remove inclusion/membership premises,
change the count exponent, omit normalization, lower sixteen to fifteen, drop
zero, prefix a forbidden bit, duplicate an expansion branch, complement wrapping
or ignore actual sprite support. Four persistent negatives demonstrate an
unsupported candidate, missing zero, missing normalization and the tight bound.

The final `make -C proofs-bend test` passes in 470.149847 seconds: 148 public,
36 example and two helper declarations across 126 pure files; 53 fresh positive
baselines; all 171 mutants (34 Game / 137 specification); all 48 negatives;
sixteen tooling-control groups; and every existing finite integration. Eight
separate typed canaries also pass with exit zero and the exact ordinary banner.
Observed maximum child RSS is 683,114,496 bytes, a component observation rather
than an aggregate or enforced bound. The independent audit preserves all 143
prior public statements, prior pure implementations/examples and all 161 old
mutation rows. It binds reviewed statements/literal, full source closure, final
guides, fresh proof-control receipts and every mutated target/log hash.

The source/evidence binding is `artifacts/submasks/audit.json` and its companion
manifest. A draft audit inherited the previous proof-import path while changing
its alias, so its reconstruction check failed; the audit path was corrected.
No theorem or checker budget changed. Ordinary checker caps remain ten CPU / sixty wall seconds per
entry, with at most four actual Game workers. Optional BendTT kernel checking
and uninstalled upstream lawcheck/statechart tools remain unrun; no new state
machine is added. Root Rust/native/SQLite gates are skipped because their source
and dependency closures are unchanged. Root guide, kernel PERFORMANCE and
SQLite docs need no edits. No installation, root-main merge or push is performed.

Mask coverage is now established for fixed placement metadata.
[INVERSE-GRID.md](INVERSE-GRID.md) subsequently combines action/shift coverage
with parent reconstruction into a complete factored geometric candidate carrier.
[INVERSE-STATE.md](INVERSE-STATE.md) adds full-state bag coverage and an exact
pure predecessor admission/replay filter. Host traversal correspondence remains
a separate obligation.
A nonempty certified safe closed family and guaranteed entry from the actual
empty board remain unproved.
