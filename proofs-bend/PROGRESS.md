# Sequential survival-proof development

Work is explicitly authorized in the primary `tetris-proofs-bend` worktree on
`feat/tetris-proofs-bend`, starting at `8a6dd1dc`. Each proved increment is checked,
documented and committed before the next. No runtime change or new axiom is
authorized by a proof failure. The pinned community Bend skill and repository
proof-building workflow apply. Statements with helpers/premises receive blind
back-translation review against the already approved game semantics.

## Requested milestones

1. Exact hard-drop/clearing and four-step fuel: **established in Bend** (clear path, next-step local contact, exact clearing).
2. Step/history conservation and arithmetic: **established** (four-cell addition, ten-cell clears, parity and five-bag return constraint).
3. Valid-state/seven-bag histories: **established in Bend**, including actual-history projection and automatic complete/partial bag partition.
4. Online controllable predecessor and exactness: **established**, with all 40 candidate actions represented.
5. Closed-policy soundness and arbitrary-prefix safety: **established conditionally on checker acceptance and membership**; no all-order accepting Atlas witness.
6. Five-phase research: **two checked return traces and unbounded fixed-stream repetitions; the 70-state all-order seed is formally rejected**. A larger all-order family remains open.

A generic conditional theorem does not supply an Atlas witness. The concrete
periodic-stream theorem covers two fixed orders held constant through the run;
it does not cover arbitrary switching/permutations. Open or rejected obligations
retain their precise statements and evidence below.

## Established increments

### Paused-goal library compression, second pass

The infinite-play goal remains paused. This pass starts at `1d8c35d0` and
retains the original public laws, proof wiring and game implementation byte for
byte. Four focused cleanups were checked before integration:

1. `548df677`: separate catalog contact implications from the generic limiting-
   column selector. One four-way selector replaces 25 copies; the catalog lemma
   works at any shift bounded by 31, and `at_window` keeps its exact statement.
2. `0e3cadcf`: share the fixed-board list view in `Rules/Cells` and the pair type,
   projections and paired-board construction in `Rules/ColumnPairs`. Occupancy
   and potential proofs now use the same definitions. The runtime still stores
   ten fixed columns.
3. `ac9bdfdb`: replace expanded OR-with-zero chains in sparse row placement with
   general zero-padding and zero-start fold lemmas. All eleven column cases,
   including the three partial right-wall windows and off-board case, retain
   their exact hypotheses. Remove the obsolete local OR congruence helper.
4. `d051e630`: remove four unused imports from BoardHeight, Capacity,
   OccupancyDrop and ReflectionPolicy. Example aggregator imports are retained
   because they provide check coverage.

Across 186 non-vendored Bend files, source decreases by **26,076 bytes**.
Line count increases by six because named, readable lemmas replace long single-
line terms; sorted-concatenation gzip decreases by 822 bytes. The new shared
module adds one file. These are source-size measurements, not runtime speedup
claims. `LAWS.bend`, `PROOF.bend`, `Tetris/Game.bend`, the checker and pin are
unchanged. Six new mutation controls protect selection, column projections,
column order and the right-wall premise. All 222 previous controls remain;
`08d1a3e6` retargets two selectors to the moved definitions without changing the
defects or expected rejection locations.

**The complete `make test` gate passes on source revision `08d1a3e6`.**
The four entries cover all 164 pure Bend files; 58 negative controls and all
228 isolated mutations pass with 70 fresh positive baselines. Tooling/index/
inverse controls and all six finite game/return integration suites pass. This
closes the first pass's missing aggregate-control results for the final source
without raising the limits. It does not establish a general checking speedup.
The first full run stopped at stale selectors after its earlier checks passed;
that failure and the subsequent selector repair remain recorded.

The final source/receipt audit checks current source and checker hashes against
the mutation snapshot, every positive/rejection log, and all mutant hashes.
Its SHA-256 is
`e0b4738910c0a972b03c23cb5cc2c27b562a935e4e107d7490802371ceb80b99`;
see `artifacts/proof-slim-second/final-validation-audit.json` and
`full-test-final.log`. Plain Bend checking is not optional BendTT kernel checking.

A diagnostic compiler copy helped identify repeated contact work; its results
are not proof evidence. A candidate replacing predecessor helpers with Base
subtraction failed definitional reduction and was completely reverted. Failed
attempts and source hashes are retained under `artifacts/proof-slim-second/`.
The original ten-CPU/sixty-wall limits remain unchanged. Optional BendTT/kernel,
external lawcheck/statechart, native/SQLite and root Rust gates are unrun for
this isolated pure-proof pass. No root-main merge or push was performed.

State-list membership, predecessor sharing across layers and catalog-property
factoring remain review candidates. They have not been declared dead or removed.
README now locates the shared views and fold/contact lemmas. RULES, PERFORMANCE,
AGENTS, setup and compiler-pin docs need no edits: semantics, native performance
claims and development gates have not changed. The unrelated OBLIGATIONS rewrite
remains intact.

### Paused-goal library compression, first pass

The infinite-play goal remains paused. A structural scan of all 185
non-vendored Bend files found duplicate recursive helpers, unused imports,
repeated reply decomposition and an enumerated bag-count proof. Seven focused
changes were checked and committed in order:

1. Remove the unused recursive word comparator. `column_same` and its native
   comparator correspondence remain intact (`beedffbb`).
2. Share additive cancellation and predecessor in Arithmetic. Bag exhaustion
   now cancels seven directly, and cycle/row-address proofs reuse the helpers
   (`cb12566c`).
3. Share AND-with-ones and right-zero identities in Bits. Collision no longer
   depends on bag-count proofs for elementary bit algebra (`351d15e0`).
4. Replace 254 bag-mask cases with generic singleton removal. Count now proves
   intersection bounds, positivity and complementary-mask partition for any
   word width. Seven concrete cases check the actual piece selectors; the
   original unrestricted U32 statement remains unchanged (`69422ae5`).
5. Derive guarded target splitting/joining from the existing Reply lemmas.
   Remaining-draw evidence stays attached without a second move/outcome
   decomposition (`d6569dcc`).
6. Reuse the existing rule-level OR/AND folds in occupancy, height and reflection,
   and remove three unused imports (`4263793e`).
7. Share the repeated preservation argument for the 42 unequal-piece history
   cases. All 49 piece pairs and the transition statement remain (`962c663f`).

Relative to `06a358ec`, the resulting 185 files contain 787 fewer lines and
184,080 fewer bytes. Gzip of the sorted concatenation (fixed timestamp) decreases
from 235,432 to 230,244 bytes. No Game throughput or checking-speed improvement
is established. Public `LAWS.bend`, its `PROOF.bend` wiring, `Tetris/Game.bend`,
toolchain, checker limits and mutation table are byte-identical to the baseline.
Focused checks passed after each change, including fresh expected-rejection
checks for extra bag consumption and the two target-partition defects.

Final validation of source revision `962c663f`: all four ordinary entries have
passing checks, and the import-coverage audit accounts for all 163 pure Bend
files. Tooling/index/inverse controls, all 58 negative controls and all six
finite game/integration suites pass. Fresh frozen cohorts pass 169 module
mutations plus one distinct aggregate mutation (170/222 total); the source and
log audit checks every passing baseline and mutant against the final bytes.

**The complete `make test` gate has not passed.** Aggregate checks intermittently
exit without a verdict near the unchanged ten-CPU-second budget. The same
row-restoration case also failed without a verdict on untouched `06a358ec`,
while a final-source rerun rejected it correctly. There is a frozen passing
main-entry baseline, but 52 aggregate-entry mutation controls still lack final
results. Missing verdicts are unresolved, never accepted as negative controls.
The next validation priority is reliable aggregate-check headroom without
weakening claims, coverage or limits. The example-splitting experiment passed
coverage but showed no timing gain, so its layout change was rejected.

Evidence is under `artifacts/proof-slim-first/`; the final validation audit
SHA-256 is `8e9c9ffec941330c11d54d8e298913406d99a45b0ffddd690100a863b8d5fb5a`.
Optional BendTT/kernel and external lawcheck/statechart gates are unrun.
Native/SQLite and root Rust gates are skipped for unchanged sources in this
isolated worktree; no root-main merge or push was performed. The pre-existing
OBLIGATIONS rewrite is preserved separately from the staged task appendices.

The scan also identified shared board-column extraction, ColumnPair projections,
state-list membership and predecessor logic across rule/proof layers as future
candidates. They need dependency and interface review before consolidation.
Example aggregator imports provide coverage; an apparently uncalled research
export alone is insufficient evidence for deletion. Native/SQLite runner
similarities are outside this proof-library pass. README documents the new
shared counting argument; rules, setup and development gates need no changes.

### Proof maintenance 3: shared word-constructor congruence

[PROOF-CONSTRUCTORS.md](PROOF-CONSTRUCTORS.md) adds two internal reusable
Bend lemmas and folds 110 matching prefixes across twenty proof modules. Exact
expansion restores the original terms; every existing statement, induction and
witness remains. Net source reduction is 2,747 bytes, with a 252-byte gzip
increase and no established checking-time speedup. Fresh blind statement review,
seven typed canaries, three false-equation controls and three focused mutations
pass. The final full gate and independent expansion/claim/mutation audit pass:
170 declarations, 143 mutants, 49 positive baselines, 36 negatives and sixteen
tooling controls plus finite integrations. All 54 latest literal Program claims
also pass a fresh 34-entry recheck with their four semantic controls. All prior 140
mutants remain alongside three new helper mutants. This is the final requested
maintenance pass before returning to inverse completeness and the full safe-set/
initial-entry objective.

### Proof maintenance 2: smaller main entry and complete coverage

[PROOF-IMPORTS.md](PROOF-IMPORTS.md) moves twelve unused example imports to
`Examples/ALL.bend` without changing a law, hypothesis or proof body. The main
entry reaches 101 files / 139 declarations; the complete four-entry union
retains all 135 public and 33 example laws. A shared ordinary/kernel entry list
and orphan-source guard prevent dropped coverage. Eight new control groups,
including a real false example after a passing baseline, and the eight existing
snapshot controls pass. The full final suite passes in 327.468613 seconds with
all 140 mutants and 36 negatives; independent source/body/claim-union audit
passes. An A–B–B–A comparison
reduces mean main wall time from 7.686805 to 6.649523 seconds; the separate
example gate adds one-time work. This improves per-entry CPU headroom without
a Game speedup or survival claim. A third maintenance turn can target repeated
proof structure, with the full safe-set/entry goal still open.

### Proof maintenance 1: frozen mutation baselines

[PROOF-TOOLING.md](PROOF-TOOLING.md) replaces 140 repeated positive checks
with 48 fresh per-entry baselines, retaining all 140 independent mutations.
Exact frozen copies, strict verdict/function checks, source-drift detection,
retained receipts and an explicit per-mutation-positive comparison mode guard
reuse. Eight focused controls and the full final default suite pass. Observed
total time is 351.900299 seconds against the prior 580.524299-second record; the exact
reduction is 92 checker invocations, without a controlled speedup claim. All
Bend sources, table entries, game rules and limits are unchanged. This is the
first requested maintenance turn; proof abstractions/compression follow while
the full safe-set and initial-entry goal remains open.

### Exact full-row reconstruction

[ROW-RESTORE.md](ROW-RESTORE.md) establishes three universal ordinary Bend
reconstruction laws for raw columns, arbitrary subsets of full board rows and
actual correctly initialized clearing with sufficient fuel. Pure definitions,
structural proofs and a boundary example remain outside the unchanged Game.
Blind review, exact binding, coordinate falsification, typed canaries and seven
focused mutations pass. The final default suite passes: 135 general / 33
example laws, 140 mutations and 36 negatives plus finite integrations. The
linked document records source/audit identities and unrun gates. This closes the
row-reconstruction lemma only. Host insertion correspondence and inverse
mask/action/window completeness remain open, as do safe closure and universal
entry. Search banks, targets and checkpoint remain unchanged.

### Bounded mixed windows and direct ordinary Bend witnesses

[MIXED-WINDOW-JOINS.md](MIXED-WINDOW-JOINS.md) closes retained-input coverage
for the nine remaining two-piece masks: 190 independently audited windows route
9,942,912 records into 144 bounded joins. Every input/retained cap holds and
independent full-tuple/group reconstruction passes. Fifty-four new parents pass
actual child/line binding plus full all-row actual/SQL/compiled-Bend acceptance
in 34 sources / 159 physical rows. All old index choices are preserved.

All 54 also have ordinary pure Bend literal Program witnesses, checked under
the unchanged per-entry limits after blind statement review and exact binding.
Ordinary mutations reject a missing available response, wrong target bag and
wrong root rank. These are conditional finite existence facts, without initial
reachability or safe-closure claims. Eight raw starts are collectively gapped.
The bank has 2,431,638 facts / 1,819 sources; a full 287-query T24-boundary sweep
still accepts only J12 and has no resource cutoff. Final audits and controls
pass; public sources/targets/checkpoint are unchanged. The next gap is inverse/
action completeness or unrestricted obstruction evidence, not further unchanged-
cut counts. The full infinite-play goal remains open.

### Separate reflection target and mixed two-piece responses

[REFLECTION-TARGET.md](REFLECTION-TARGET.md) tests R = C union mirror(C), with
1,333 exhausted boards and a fresh target/cache lifetime. Every transformed
physical row in 84 reflected sources receives fresh actual Game, exact SQL and
per-root canonical compiled Bend acceptance, including both full controls.
Exact raw/receipt unions add 359,448 facts. The first 287-query boundary sweep
finishes without cutoffs and reproduces only the known J response; misses remain
UNKNOWN for unrestricted R return.

Twelve retained-offer masks fit the unchanged input cap and yield fifty new
mixed parent groups. All fifty pass fresh acceptance in 106 physical rows.
The new old-first bank has 2,431,584 facts / 1,785 sources.
`MIXED-WINDOW-JOINS.md` subsequently completes the nine masks needing bounded
windows. The subsequent 287-query sweep also finishes without cutoffs and
finds only the existing J response. Final source/census/cohort audits, origin/720-order
acceptance and rebound response controls pass. The linked document records
exact digests and unrun gates. No checkpoint is installed, old negative facts are not reused, and no safe closure,
universal initial entry, general reflection or inverse-completeness claim is
made. Public Game/proof/toolchain/vendor sources remain unchanged.

### Height envelopes along actual successful histories

[HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md) adds four general ordinary Bend laws
and one arithmetic example. Exact successful merged height equals successor
height plus actual lines. Either endpoint of an actual successful history lies
within four rows per placement of the other. Parent and current temporary merge
heights obey both capped-endpoint bounds and the 20/24-row ceilings. The temporary
remaining count includes the current placement. These are necessary bounds on
supplied histories, with valid packed start, rather than existence guarantees.

Comparison-based minimum is proved equal to `Nat.min`; Game is unchanged.
Fresh blind statement/helper review, exact binding, typed empty/one-drop/four-
clear canaries and finite compiled falsification pass. Final `make test` passes
in 511.026 seconds: 132 general / 32 example laws, 34 core / 99
specification-certificate mutations, 32 negatives and existing finite integrations.
The final audit passes; exact identities are in the linked document. Six new
mutations and two negative controls protect the comparison, packed premise and counts.
No producer/bank/checkpoint changes or throughput claim are made. Complete
inverse/action/join coverage, all-seven continuation, safe closure and universal
initial entry remain open. Optional kernel/external/native/root gates are unrun.

### Exact local height transitions

[HEIGHT-TRANSITIONS.md](HEIGHT-TRANSITIONS.md) adds six general ordinary Bend laws
connecting collective OR height to maximum column height, prefix height to count,
full-row collapse to an exact one-height decrease, and actual correctly initialized
clear to exact height/line balance for every fuel. Fitting canonical merge preserves
old height and grows by at most four. A successful live/packed play has successor
height plus reported lines between old height and four more. Game is unchanged.

Fresh blind review and exact binding pass. Finite compiled controls cover 4,096
clear cases, 143,360 plays and 122,880 fitting merges. Typed canaries cover all
33 prefix words, overflow row 31, partial/complete clearing and an exact actual
four-line clear. Five new mutations protect premises and bound arithmetic; three
negative fixtures cover floating rows, a tight vertical I and ignored lines. The
first two suites' ambiguous full-row and existing fit selectors are scoped to
their original laws, with full-table preflight before proofs. Both failures are
retained and no claim or checker limit is weakened. Final `make test` passes in
458.533 seconds: 128 general / 31 example laws, 34 core / 93 specification-
certificate mutations, 30 negatives and existing finite integrations. Final audit
and typed canaries pass; optional kernel/external/native/root gates remain unrun.
`HEIGHT-ENVELOPES.md` subsequently establishes accumulated history/envelope
bounds. Inverse completeness, safe closure and infinite play remain open; current
data and producers are unchanged.

### Collective row coverage along actual histories

[OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md) adds three general ordinary Bend laws:
canonical merge preserves collective prefix coverage with live/packed/fit inputs;
every successful play from live/packed inputs returns a packed board; every
finite actual successful history from actual init ends packed. The proof derives
the landing overlap from complete-board height bounds, checks canonical row
intervals and horizontal support, composes actual clearing, and inducts through
actual draws and connected play records. Game and all old certificate/search
data are unchanged.

Blind statement review and exact binding pass. Finite falsification covers
286,720 plays on 1,024 raw live packed boards, including 293 with full rows;
a typed S-history canary preserves collective coverage while allowing individual
holes. A clipped-Z negative and three additional default mutations protect
horizontal fit, canonical span and the actual history origin. Final `make test`
passes in 381.793 seconds: 122 general / 31 example laws, 34 core / 88 specification-
certificate mutations, 27 negatives and existing finite integrations. Final audit
and typed history canary pass; optional kernel/external/native/root gates remain
unrun. `HEIGHT-ENVELOPES.md` subsequently establishes the history envelopes;
inverse completeness, move availability, safe closure and infinite play remain
open.


### Collective occupied rows through clearing

[OCCUPIED-ROWS.md](OCCUPIED-ROWS.md) records four new general ordinary Bend laws
and their full domain. The OR of all ten columns exactly observes whether a row
contains any cell; common row deletion commutes with that OR. Given collective
prefix-one coverage, arbitrary row deletion and actual clearing preserve it.
Individual columns may contain holes. Structural bit/deletion/prefix induction
and the existing collapse bridge supply the proofs; Game is unchanged.

Fresh blind statement review, exact binding, 696 literal instances, five boundary
assertions and a planted missing-column falsifier control pass. The default suite
includes four additional semantic mutations. This is the clearing half of a
proposed invariant. The following `OCCUPIED-HISTORY.md` increment discharges
hard-drop preservation and actual-init history induction. `HEIGHT-ENVELOPES.md`
subsequently establishes necessary search-height envelopes; their application,
safe closure and infinite play remain open.
Final `make test` passes in 346.515 seconds: 119 general / 31 example laws,
34 core / 85 specification-certificate mutations, 26 negatives and existing
finite integrations. Source-bound evidence is in the linked document; optional
kernel/external/native/root gates remain unrun. A finite next-placement check
finds no counterexample in 286,720 actual plays, without discharging that law.

### Full-row mask correspondence

Committed as `2ecda333`.

`Laws.full_rows_exact` proves, for every raw board and every row index, that the
mask returned by `Game.full_rows` has a bit exactly when all ten physical cells
are occupied. `Rules/Cells.bend` observes bits structurally without calling that
mask function; `Proofs/Rows.bend` proves distribution through word AND by
induction. No reachability, normalization or live-board premise is used.

Blind statement review agreed with this scope and explicitly excluded removal,
shifting, counts, placement and survival. Seven literal boundary controls cover
empty/full rows, rows 19/20/31/32 and a missing tenth cell. They pass; a mutation
replacing the outermost full-row AND with OR is rejected. `make test` passes:
23 public laws, three original rejection controls, twelve core mutations, 896
bag cases, 32,599 placements and 10,000 trace steps. Git whitespace checks pass.
Development diagnostics are retained in ignored `artifacts/theorem-development/`.

The kernel digest remains
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
This task does not change Rust, merge branches, or alter the toolchain, so root
Cargo and performance checks are not rerun. The optional BendTT recheck and
external lawcheck/falsify/statechart tools remain unavailable/unrun as documented
in `OBLIGATIONS.md`; targeted controls do not replace those gates. Root/scoped
agent guides and `PERFORMANCE.md` were reviewed; their workflow and historical
timing descriptions need no change for this proof-only increment.

### Exact single-row deletion

Committed as `a93fb384`.

`collapse_column_exact` equates the actual bitwise splice using
`(1 << row) - 1` to structural deletion of that row from any 32-bit column.
`collapse_board_exact` lifts the result to all ten physical columns. Both laws
cover every natural row index; indices >=32 are identity. The independent
structural model keeps lower cells, drops the selected cell, shifts higher
cells down once, and pads the top with zero. No full-row/live-board premise is
needed. The proof inducts over word width and deletion index, with a finite
32-bit mask bridge; it does not enumerate boards.

Blind statement review agreed, including its limits: this proves one deletion,
not selection of full rows, fuel adequacy or line counts. Thirty-five boundary
and seeded-word cases check the implementation and structural model separately
against host-computed expected words, including rows 0/1/19/20/31/32/40.
Mutations shifting by two and swapping physical columns are rejected. An initial
column-copy mutation violated affinity before reaching the law; it was replaced
with the well-typed swap so a type error cannot masquerade as proof coverage.
`make test` passes with 25 public laws, three original rejection controls,
fourteen core mutations and the unchanged cell oracle. Runtime source/digest,
toolchain and skipped optional gates remain unchanged. These additions are
proof-only and do not replace the fixed ten-field runtime board with lists.

### Exact cell cost of one deletion

Committed as `d30262f8`.

`collapse_column_count` proves that the actual splice loses exactly the original
selected bit's weight (zero or one), for all columns and row indices.
`collapse_full_row_count` proves that, given all ten physical cells are occupied,
actual board collapse removes exactly ten occupied cells. These use a structural
bit count, `Cells.count` / `column_count` / `total`, and do not assume Base's SWAR
`U32.popcount` is correct on arbitrary words. The previous `Rules.board_cells`
observation remains unchanged; no unproved equality between these two counters
is asserted. `Cells.total` is a fixed sum of the ten physical columns.

The proof follows structural deletion, proves top-zero padding adds no cells,
and lifts each column's exact equation through natural-number addition. The
full-row premise is decomposed into ten occupied-cell equations, so it cannot
be satisfied by a missing cell. Blind review confirmed the domains/premise and
the distinction between cell count and position. Forty host-computed boundary
cases pass, including full overflow rows and out-of-range empty observations.
All 27 public laws, fourteen existing core mutations, three original rejection
controls and the unchanged JS oracle pass in `make test`. Existing collapse
mutations reject through the shared collapse bridge; they are not represented
as independent count-only mutation coverage. Runtime/toolchain are unchanged;
the previously recorded optional and unrelated gates remain unrun.

This is one-row conservation. Total clearing conservation, exact line counts,
four-step adequacy, maximal landing and whole-play conservation remain open.

### Exact lowest-row scan

Committed as `deedc1cd`.

`clear_row_index` proves that Base's actual `U32.ctz` equals a structural scan
of all 32 bits, including result 32 for zero. `clear_row_selected` proves the
selected bit is occupied for every nonzero mask. `clear_rows_below` proves all
lower bits are absent. The proof establishes `~word & (word - 1)` as a low-one
prefix by induction over subtraction carry and word width, then checks the
SWAR popcount on the 33 possible prefix lengths. It does not assume general
SWAR correctness or enumerate arbitrary masks.

Blind review confirmed the exact domains, nonzero/below premises, and that the
actual clearing-loop invariant is still a separate obligation. Ninety-eight
literal controls cover zero, all ones, every one-bit mask and 64 seeded words.
They pass. All 30 public laws, fourteen existing runtime mutations, the three
original rejection controls and the unchanged JS oracle pass in `make test`.
No mutation to the pinned compiler/Base checkout is made. These bit-scan facts
alone do not assert that `Game.clear` maintains mask/board synchronization; that
is the next proof. Runtime, toolchain and previously skipped gates are unchanged.

### Full-row mask synchronization through a deletion

Committed as `114a22d7`.

`clear_mask_synchronized` proves that recomputing full rows after board collapse
equals applying the same collapse to the previous full-row mask. The law has
no premises and covers all boards/row indices. The proof establishes structural
deletion's distributivity through word AND, lifts it to the executable splice,
and then through all ten columns. Combined with `full_rows_exact`, this relates
the cached mask update to physical complete rows.

Blind review agreed and separated this one-step fact from a whole-loop theorem.
Thirty-five literal checks compare collapsed boards' masks with independently
computed expected words. All 31 public laws, fourteen existing core mutations,
three original rejection controls and the unchanged JS oracle pass. There is
no new count-only or mask-only mutation claim beyond the shared bridge controls.
The loop's initial synchronization, repeated preservation, exact count and
sufficient-fuel obligations are next. Runtime/toolchain and skipped gates remain
unchanged; proof-only list folds do not enter the fixed-size game kernel.

### Complete clearing with sufficient fuel

Committed as `bf2cf639`.

`clear_exact` proves that actual `Game.clear`, initialized with the real full-row
mask and zero count, equals an independent stable row filter, leaves no full
rows, reports exactly the initial number of full rows, and obeys
`cells_after + 10 * removed_rows = cells_before`. The premise is that fuel is at
least that structural full-row count. Arbitrary raw boards, all 32 stored rows,
and arbitrary natural fuel are covered; no reachability/normalization premise
is hidden. The internal induction also permits arbitrary initial counter offsets
and carries explicit mask/board and zero-flag consistency proofs.

The specification scans each original bit once, deleting marked rows and
preserving the order of all remaining rows. It uses no `Game.clear`, `ctz` or
splice helper. Filter/lowest-deletion compatibility, mask synchronization,
selected-row occupancy and the exact ten-cell cost compose in the induction.
Blind review confirmed all four postconditions and the fuel boundary.

Seven boundary boards, including an empty board, nonadjacent overflow clears,
five full rows and all 32 full rows, match independently computed expected boards
and line counts. A false claim that four steps clear five existing full rows is
rejected at its intended law and retained as a fourth checker control. Mutations
selecting the wrong row, failing to update the cached mask and incrementing the
line counter by two are rejected in the actual loop proof. All 32 public laws,
seventeen core mutations, four rejection controls and the unchanged JS oracle
pass. Shell/Python syntax and Git whitespace checks pass.

This does not yet discharge `Game.play`'s four-step premise: proving that a
tetromino creates at most four full rows from a normalized board is next, along
with maximal/nonoverlapping landing. Whole-play four-cell conservation remains
open until those obligations are discharged. No runtime/toolchain change;
previously skipped optional and unrelated gates remain unchanged.

### Placement preserves cells outside a four-row band

Committed as `227cd07f`.

`merge_changes_only_band` proves that actual merge preserves every bit outside
the common shifted spawn band, for every board, raw shape and column index.
No live-board, shape-validity, width or normalization premise is used. The band
is the high four-bit mask shifted by the actual common landing shift. This does
not yet bound the count of new full rows or prove collision avoidance/addition
of exactly four cells. The blind review confirmed that distinction, including
clipped/out-of-bounds columns and arbitrary shape metadata.

Generic word algebra proves the complement-band frame, and shifts preserve its
mask relation. Fixed-window read/write masking commutes; the existing complete
window round-trip proof moves to a reusable typed lemma in `Proofs/Window.bend`,
with the original public law unchanged. The window mutation now checks that
helper directly. The same round-trip control still rejects the same defect.
Proof-only `mask_board` remains an explicit ten-field operation; no runtime list
or abstraction is introduced.

Twenty-one boundary/raw-shape cases compare the band and framed actual board
with host-computed expected words. Core mutations changing packed AND to OR and
shifting a placed column outside the band are rejected in the shared scalar and
window lemmas. All 33 public laws, nineteen core mutations, four rejection
controls and the unchanged cell oracle pass. Runtime source/digest, toolchain
and previously skipped gates are unchanged. The normalized-board four-row count
bound is the next dependency for actual-play fuel adequacy.

### Four-step fuel adequacy after placement

Committed as `ad8adf12`.

`merge_line_budget` proves that any merge into a board with no existing full row
produces at most four full rows. This covers arbitrary raw shapes, indices and
overflow boards. The proof applies the placement frame to physical full rows,
shows their mask is supported in the shifted spawn band, proves by word
induction that subset masks have no greater occupied-bit count, and bounds all
shifted four-bit bands by four. No reported-line bound or landing/cell-addition
assumption is used to establish the budget.

`placement_clearing_exact` supplies this proved bound to `clear_exact`, so the
actual four-step call used in the play pipeline stably removes exactly all full
rows, counts them, leaves none and conserves unremoved cells. Its conservation
equation starts from the **merged** board. It does not yet assert four added
cells or successful/non-losing play. Blind review confirmed this distinction
and the sole no-prior-full-row premise.

Twenty-one normalized-input boundary/raw-shape cases check both the row-count
bound and all four exact-clearing postconditions, including a live four-line
clear and out-of-bounds columns. A mutation reducing actual play fuel from four
to three is rejected by the existing pipeline-order bridge. All 35 public laws,
twenty core mutations, four rejection controls and the unchanged JS oracle pass.
The earlier insufficient-fuel counterexample remains necessary for arbitrary
unnormalized input. Runtime/toolchain and previously skipped gates are unchanged.
Next are correct landing/exact four-cell addition and successful-state invariant
preservation; no Atlas or survival witness is supplied by this increment.

### Physical column-height correspondence

Committed as `c1131adf`.

`height_exact` proves that actual `Game.height` equals a structural scan of the
32 cell bits: zero for empty, otherwise one plus the highest occupied row.
It includes overflow, holes beneath the highest cell and arbitrary raw words.
There is no live-board premise or cap at 20. Blind review confirmed this is a
height fact, not an occupied-cell count or a landing/maximality theorem.

The proof inspects highest bits first in 33 disjoint cases, leaving every lower
bit arbitrary. An initial low-bit-first nested-pattern formulation failed the
bounded gate without an accepted verdict; that source remains in artifacts.
Reordering the inspection makes the case tree linear and passes the unchanged
10-CPU/60-wall-second checker. No budget was raised or claim weakened.

Ninety-eight literal words compare both engine/model heights to host-computed
bit lengths. Mutations giving empty columns height one and omitting the
nonempty height's final increment are rejected. All 36 public laws, twenty-two
core mutations, four rejection controls and the unchanged JS oracle pass.
Runtime source/digest, toolchain and skipped gates remain unchanged. Distance,
floor/collision and exact four-cell landing are still separate obligations.

### Live-board height bounds

Committed as `1ef82dd2`.

`live_column_heights` derives all ten `height <= 20` facts from the actual
`Game.is_lost(board) == False` premise. No normalization, reachability or move
existence premise is added. A per-column bridge equates the height bound to
absence of overflow; the established loss/ceiling theorem and an OR-false
decomposition supply each column's condition. `Limits.window_of_live` also
derives the four window bounds for every index, including zero-padded windows.

Blind review confirmed the domain, including full rows on live raw boards.
Twenty-one literal live boards, including height-20 columns, check all bounds.
A loss mutation omitting the last column is rejected through the shared ceiling
bridge. All 37 public laws, twenty-three core mutations, four rejection controls
and the unchanged JS oracle pass. Runtime/toolchain and previously skipped
gates are unchanged; distance, nonoverlap and maximality remain next.

The user's command-batching preference is recorded in the root agent guide:
batch independent operations and parse combined outcomes, while keeping dependent
edits, proof gates and commits sequential. This changes execution guidance only.

### Exact common-shift mapping and bounds

Committed as `67edd6dd`.

`placement_uses_common_shift` connects actual `Game.place_window` to the old
window OR a translated sprite. `landing_shift_upper` proves that its common
shift is at most the same shape's empty-window shift, for all raw windows and
shapes. `live_landing_shift_bounds` derives the lower bound eight and that upper
bound from the actual non-loss premise, using the established window heights.
The proof uses natural subtraction/minimum lemmas, not enumeration of boards.

Blind review confirmed the physical/model bridge and its limits. Raw shapes may
have invalid bottom metadata, so these bounds alone do not prove floor-safe
translation, four cells, nonoverlap or maximality. Those facts still require the
verified canonical catalog and horizontal fit. Forty-two literal windows check
the mapping/upper bound; twenty-one live cases additionally check both bounds.
Mutations choosing a larger shift, adding rather than subtracting height, and
treating inactive shape columns as zero distance are rejected. All 40 public
laws, twenty-six core mutations, four rejection controls and the unchanged JS
oracle pass. Runtime/toolchain, direct game API and previously skipped gates
remain unchanged. Documentation/setup and agent workflow need no further change
for these proof-only helpers; command/check results are batched as requested.

### Four cells survive canonical vertical translation

`translated_piece_cells` proves that, for every input window and canonical
piece/rotation, the translated sprite has exactly four occupied cells. It counts
the sprite alone in all four window columns, not the merged board. No live-board
premise is needed: the actual shift's empty-window upper bound suffices to avoid
vertical clipping when combined with the canonical encoded geometry.

Seven scalar geometric-column lemmas cover every shift up to each column's
lowest cell, with out-of-range branches excluded by their explicit bounds. The
canonical catalog cases compose these lemmas through the empty-window bound.
Inactive columns are proved zero for every shift. Blind review confirmed that
horizontal board clipping, overlap with old cells, maximality and successful
play remain separate obligations. All 28 piece/rotation combinations pass six
literal window cases each (168 total), including empty, live and overflow inputs.

A metadata mutation that shifts the O sprite through the floor is rejected.
The existing changed-cell control now targets the scalar physical-count lemma;
the same defect remains rejected. The original independent geometry case proof
moves unchanged to `Proofs/Geometry.bend`, and its original public law delegates
there. Its shape-identity mutation now checks that bridge directly so a shared
count lemma does not mask geometry-specific evidence. The same width defect is
now checked against the independent geometry/width bridge too: an initial
aggregate control correctly rejected it there before reaching the older width
law, so the harness entry was updated to identify the actual intended rejection.
No law is weakened.
All 41 public laws, twenty-seven core mutations, four rejection controls and
the unchanged JS oracle pass. Runtime source/digest, toolchain and previously
skipped gates are unchanged. Horizontal fit and disjoint placement are next.

### Legal horizontal insertion preserves four cells

`sparse_piece_cells` proves that the vertically translated canonical sprite,
written at any legal starting column into an empty physical board, has exactly
four occupied cells. `FitsWindow` explicitly identifies the slots clipped at
columns seven through nine (and beyond); reusable count and canonical-width
lemmas show those clipped slots are zero. The arbitrary input window supplies
the actual landing shift. No live/normalized/reachable premise is needed.

Blind review confirmed the legal-column premise is nonvacuous and that all 320
stored bits are counted, including overflow. This is sprite support, not old-board
nonoverlap, four-cell addition, loss safety or maximality. All 280 literal boundary
cases pass (every piece/rotation, left/right extremes and five height patterns).
A new mutation dropping the final physical destination column is rejected.
All 42 public laws/imports, 28 runtime mutations, four rejection controls and the
unchanged JS oracle pass. Runtime digest/toolchain are unchanged; no performance
rerun or Cargo checks are needed for this isolated proof-only change. Previously
unrun optional kernel/external-tool/remote gates remain unrun. README and agent
instructions need no changes: setup, interface and workflow are unchanged.

### Executable merge is a whole-board union

`merge_union` connects `Game.merge` exactly to the old board OR the sparse
sprite at the actual common shift. It applies to arbitrary raw shapes, boards
and natural starting columns (including clipped/out-of-range writing). Reusable
window-write distribution, empty-board union identity and the existing read/write
round trip establish this without assuming horizontal fit or canonical geometry.
Seventy-two literal cases cover edge/out-of-range columns, raw shapes and overflow.
Blind review confirmed that it is an algebraic bridge, including actual clipping
behavior, with no vacuous premises. The public law still does not assert
nonoverlap or four-cell addition.

All 43 public laws/imports, existing 28 core mutations, four rejection controls
and unchanged JS oracle pass. Existing write/shift controls cover the shared
primitives; no redundant runtime mutation was added. The byte-identical game,
interface, toolchain, README and agent workflow remain unchanged. The optional
kernel/external-tool/remote gates remain unrun, and no Rust/performance rerun is
needed for this proof-only increment.

### Successful moves preserve the physical board contract

`initial_board_valid` checks the real empty board is normalized and not lost.
`successful_board_preserved` combines exact four-step clearing with the actual
post-clear loss test: a `Played` successor has no full rows and is not lost,
provided the input board has no full rows. It needs no input live premise and
covers all pieces, rotations, columns and raw remaining masks. Invalid and
TopOut outcomes have no successful successor, so those branches assert no new
board. Existing opening witnesses provide concrete successful cases.

Blind review confirmed the success-conditional meaning: universal rejection
would satisfy this postcondition, so the opening witnesses and future policy
move-existence obligations remain distinct. This does not guarantee that a move
succeeds, nor preserve bag masks yet. The
existing insufficient-fuel, full-row, fuel/counter and ceiling mutation controls
exercise its dependencies. All 45 public laws/imports, 28 core mutations, four
negative controls and the unchanged JS oracle pass. Runtime source/digest,
interface, toolchain and workflow are unchanged; README/agent guides need no
edit. No isolated proof-only Cargo/performance rerun was needed. Optional
kernel/external-tool/remote checks remain unrun.

### Seven-bit bag subsets survive the executable transitions

`initial_bag_valid`, `draw_bag_preserved` and `play_bag_preserved` establish that
no bag bits beyond the seven canonical piece bits occur initially or in a
successful draw/play successor supplied a valid input bag. `BagValid` includes
the exhausted zero mask; draw's actual refill is covered. The proofs use generic
word shift/AND algebra, not enumeration of masks. No board, reachability or
move-success premise is smuggled into the statement.

Blind review confirmed these are subset-range facts only. Exact consumption and
other-piece membership are covered by earlier single-draw laws, but the explicit
whole-history exactly-once-per-bag result remains open. As with board preservation,
failed/terminal branches carry no successful successor. New isolated mutations
introducing bit seven during draw or play are rejected. All 48 public laws/imports,
30 core mutations, four negative controls and the unchanged JS oracle pass.
The game digest/toolchain/interface are unchanged. README/agent guides require
no update; previously unrun optional gates remain unrun. No Rust or performance
rerun is needed for this isolated proof-only increment.

### Accepted draws consume exactly one physical bag bit

`draw_removes_one` proves that every accepted `Game.draw` leaves a mask with
exactly one fewer structural set bit than the effective input mask. Zero refills
to the actual full mask before counting. The proof covers all raw masks, including
invalid high bits, without assuming general correctness of optimized popcount.
Piece-constructor and low-prefix cases reduce the selected bit; generic word
lemmas preserve the arbitrary high tail. A separate lemma establishes that the
actual refill is nonempty, so its repeated availability check does not re-refill.

Blind review confirmed the success-conditional statement and exact effective-bag
meaning. It does not alone identify the removed bit or guarantee acceptance;
earlier laws cover selected/other membership and acceptance. A new mutation
consuming an extra piece bit is rejected. All 49 public laws/imports, 31 core
mutations, four negative controls and the unchanged JS oracle pass. Whole-history
accounting is next. Runtime, digest, toolchain, interface, README and agent workflow
are unchanged. Optional kernel/external/remote gates remain unrun; no Rust or
performance rerun is needed for this isolated proof-only change.

### Whole-epoch physical count and seven-draw exhaustion

`Rules/History.bend` defines a finite epoch by exact equalities to accepted
`Game.draw` calls, with a nonempty incoming mask at each recorded step. Refilling
belongs between epochs. The board is empty for these bag-only observations;
this is not yet a whole game trace. `bag_epoch_count` inductively relates total
draws and remaining physical bits. `bag_epoch_bound` limits a full-bag epoch to
seven draws; `seven_draws_exhaust_bag` proves its final mask is zero at length
seven. The arbitrary-mask count theorem includes all 32 bits.

Blind review confirmed these are conditional on actual epoch witnesses; they do
not yet explicitly count each named piece once or prove inter-epoch composition.
A concrete O/I/S/Z/T/L/J epoch witness checks independently, preventing empty-only
coverage. A repeated O draw is rejected at its intended false history law.
All 52 public laws/imports, 31 runtime mutations, five negative controls and the
unchanged JS oracle pass. No runtime or toolchain changes occurred. README adds
the proof-only history module; agent workflow requires no change. Optional
kernel/external/remote checks remain unrun; isolated Rust/performance reruns are
not needed. Exact per-piece whole-history accounting remains open.

### Canonical landing sprites do not overlap live boards

`landing_sprite_disjoint` proves ten physical AND-equals-zero facts between a
non-losing board and the canonical sprite at its actual common shift. Generic
height support confines old cells below column height; natural subtraction
bounds put each sprite above it. Word separation then composes those supports.
Canonical packed columns are checked at every possible shift; the minimum
calculation supplies each active column's bound. Fixed-field window insertion
lifts local disjointness to all ten board columns.

Blind review confirmed this covers arbitrary live boards (not just reachable or
normalized ones), including overflow storage, but permits clipped columns and
out-of-range starts. It does not ensure four-cell retention, maximality, path
clearance, loss safety or move success. Legal horizontal support is a separate
established law. All 168 literal examples pass, including holes, live row 19,
towers and clipped writes. A wrong bottom-offset mutation is rejected. The older single-cell offset fault
now targets the reusable collision-distance bridge: the stronger imported helper
rejected that same defect before the old root law during the first aggregate
run. The original public offset-validity claim remains unchanged; only the
isolated diagnostic entry moved.
All 53 public laws/imports, 32 runtime mutations, five rejection controls and the
unchanged JS oracle pass. No runtime, digest, toolchain, interface or agent-workflow
change occurred. README structure remains applicable; no edit is needed. Optional
kernel/external/remote gates remain unrun; isolated Cargo/performance checks are
not needed for proof-only helpers. Exact four-cell addition is next.

### Legal merging adds exactly four physical cells

`legal_merge_adds_four` composes executable whole-board union, live-board
nonoverlap and legal horizontal four-cell retention. Structural word induction
proves disjoint union adds column counts; a proof-only sum lemma regroups all
ten columns. The actual `Game.merge` therefore increases the physical stored
count by exactly four for every canonical piece/rotation on any live board at
any legal starting column. Normalization and reachability are not assumed.

Blind review confirmed the live and horizontal premises are satisfiable and
that normalization/reachability are not required. This is before clearing and
includes overflow; it does not guarantee successful
play or maximal landing. Existing catalog, clipping, collision, shift and window
mutations exercise its dependencies, and the existing independent oracle covers
32,599 placements. No redundant runtime mutation was added. All 54 public laws/
imports, 32 runtime mutations, five rejection controls and the unchanged JS oracle
pass. Runtime digest, toolchain, interface, README and agent instructions are
unchanged. Optional kernel/external/remote gates remain unrun; proof-only helpers
need no Rust or performance rerun. Whole-play and whole-history conservation are
next.

### Successful play conserves physical cells through actual clearing

`successful_play_conserves_cells` proves `cells_after + 10 * lines =
cells_before + 4` for a returned `Played` outcome from a live normalized input.
It composes canonical four-cell addition, exact clearing at fuel four, the
reported count and actual post-clear outcome classification. The input may be
unreachable or carry a raw bag; invalid columns return no successful successor.

Blind review confirmed post-clear physical counting, including overflow, and the
success-conditional meaning. Invalid/TopOut branches impose no balance claim;
this law neither constructs a safe move nor identifies cell positions by itself.
Earlier geometry/clearing laws and concrete opening witnesses remain intact.
All 55 public laws/imports, 32 core mutations, five rejection controls and the
unchanged JS oracle pass. Runtime/digest/toolchain/interface/workflow are unchanged;
README and agent guides need no edit. Optional kernel/external/remote gates
remain unrun. No proof-only Cargo/performance rerun is needed. Whole-history
balance and its arithmetic consequences are next.

### Actual successful game histories preserve validity and total cells

`GameHistory` records the exact result of executable draw followed by play at
each step, including returned state and line count. Rejected/invalid/top-out
steps cannot inhabit it. `game_history_conserves_cells` inducts over those records
from an initially live normalized board, derives each next board's validity,
and proves final validity plus `end_cells + 10*total_lines = start_cells +
4*number_of_plays`. Per-step validity is a derived fact, not a history premise.
Generic natural arithmetic distributes accumulated line counts and piece counts.

Blind review confirmed arbitrary finite histories/start states are covered,
without assuming initial bag validity or new-game reachability. Empty histories
are allowed; no successful future or policy is constructed. An actual two-piece
O/I history checks independently, and a forged reported line count is rejected
at the intended history claim. All 56 public laws/imports, 32 runtime mutations,
six rejection controls and the unchanged JS oracle pass. Runtime/digest/toolchain
are unchanged. README identifies game-history scope; agent workflow is unchanged.
Optional kernel/external/remote gates remain unrun. Proof-only changes need no
Rust/performance rerun. Parity and same-board bag-cycle arithmetic follow next.

### New-game reachable cell counts are even

`new_game_cells_even` applies the actual whole-game history equation to the empty
initial board. Structural parity, addition/XOR and even-factor multiplication
lemmas prove that four-cell additions and ten-cell line removals leave an even
physical count. It counts stored cells independently of optimized popcount.

Blind review confirmed that this is occupied-cell count parity, not spatial
checkerboard-color parity. This is a necessary reachability condition, not a characterization of reachable
boards or a move-existence theorem. Empty histories satisfy it too; earlier
nonempty executable history witnesses remain checked. All 57 public laws/imports,
32 core mutations, six rejection controls and the unchanged JS oracle pass.
The game/digest/toolchain/interface/workflow remain unchanged. README and agent
guides need no update for arithmetic-only proof helpers. Optional kernel/external/
remote gates remain unrun; no proof-only Rust/performance rerun is needed.

### Same-board return lengths obey the five-bag counting constraint

`same_board_bag_cycle_multiple_five` combines whole-history conservation with
exact board equality and `plays = 7*bags`. Cancelling the old board count gives
`10*lines = 28*bags`; structural remainder arithmetic proves `bags mod 5 = 0`.
Multiplication associativity and generic cancellation are explicit proof terms.
The arithmetic permits 5 bags/14 lines and 10 bags/28 lines, checked independently.

Blind review confirmed no bag-boundary premise is supplied by the name `bags`:
it is the supplied seven-piece grouping of history length. Starting masks need
not be valid/full, ending masks need not match, and zero-length histories qualify.
This is a necessary condition for a supplied successful same-board trace, not a
nonempty cycle witness or repeatable online strategy. A concrete closed policy
and its entry argument remain open.

All 58 public laws/imports, 32 runtime mutations, six rejection controls and the
unchanged JS oracle pass. No runtime/digest/toolchain/interface/workflow changes
occurred. README/agent guides require no update for these arithmetic helpers.
Optional kernel/external/remote gates remain unrun; isolated Rust/performance
checks are not needed. The five-phase search must still find and verify a witness.

### Exact state equality for finite certificate tables

`state_equality_exact` proves both directions between the proof-only Boolean
comparator and actual `Game.State` equality. Structural word comparison covers
all 32 bits, fixed-field board comparison covers every column and state comparison
includes the remaining bag mask. It applies to all raw states without validity,
reachability or normalization assumptions. Reflection and reflexivity are proved
by structural induction and fixed-field congruence, not trusted native equality.

Blind review confirmed all 352 state bits participate, with zero and full bags
remaining distinct. All 352 one-bit difference fixtures are rejected by the
comparator as expected. This is a dependency for finite membership/lookup closure, not a policy or
certificate itself. All 59 public laws/imports, 32 runtime mutations, six rejection
controls and the unchanged JS oracle pass. No runtime/digest/toolchain/interface
changes occurred. README identifies the comparator; agent workflow is unchanged.
Optional kernel/external/remote gates remain unrun; no proof-only Rust or
performance rerun is needed.

### Finite online-policy checker and conditional prefix safety

`Rules/Policy.bend` stores a finite first-match table keyed only by the visible
turn (board, remaining mask, current piece). Missing entries choose invalid column
ten. A selected-policy predecessor checks all seven current-piece draws through
actual `Game.draw` and `Game.play`. Its exactness theorem reflects the Boolean
check into those seven obligations and back; this is the supplied policy's
predecessor, not existential move search across all possible policies.

`closed_check` validates every node's board and bag and checks every selected
response returns `Played` with its complete successor state in the finite list.
Exact whole-state equality supplies membership soundness. The admitted-member
and response laws establish that contract for any member. `closed_policy_all_prefixes`
then inducts over arbitrary finite piece lists under one fixed table; the new-game
corollary explicitly requires checked initial membership. An unavailable draw
marks an illegal supplied prefix and ends `run` successfully; for legal prefixes,
every step must actually be Played. No strategy can inspect future draws.

Blind review confirmed quantifier order and vacuity boundaries. Empty node lists
pass the universal checker but fail membership, including init membership. Node
validity rejects malformed high-bit bags. Extra/shadowed policy rules are governed
by actual first-match behavior. The concrete seven-piece opening example passes
local response checking and fails global closure; no nonempty accepting closed
set or Atlas witness is supplied. Its initial T board fixture was corrected from
the R180 layout to the actual R0 layout after the independent literal check
rejected it; no engine or law changed. A false closure claim is rejected at its
intended negative control. Five certificate-spec mutations reject accepted
Invalid, forgotten successor membership, skipped bag validation, omitted J and
ignored state bag bits. Runtime mutation inputs remain unchanged; the harness
also copies Examples and supports explicit certificate source targets.

All 64 public laws/imports (plus four checked example laws), 32 runtime mutations,
five certificate mutations, seven negative controls and the unchanged JS oracle
pass. Runtime source/digest/toolchain and direct game interface are unchanged.
README describes the checker and examples. The scoped agent guide now states
the established preservation facts and remaining obligations. Earlier status
paragraphs/tables were reconciled with current results; historical evidence remains
labeled as such. Shared agent workflow is unchanged. Optional
kernel/external/statechart/lawcheck/remote gates remain unrun; this is ordinary
Bend checking, not kernel certification. No proof-only Cargo/performance rerun
is needed. Existential controllable-predecessor search, exact per-piece whole-bag
accounting, hard-drop maximality and concrete closed-family search remain open.

### Exact existential online controllable predecessor

`controllable_predecessor_exact` checks `for every available current piece,
there exists a responding move` through actual draw/play. All four rotations and
columns zero through nine form the fixed 40-action catalog. `action_catalog_complete`
proves every such pair occurs; invalid right-edge candidates are rejected by
actual play, and the existing right-wall theorem excludes columns beyond shape
bounds. A structural existential-choice sum carries a successful catalog member;
Boolean soundness and completeness are proved in both directions. No fixed
policy or future-piece knowledge is supplied to this checker.

Blind review confirmed the forall-piece/exists-response order and the rectangular
catalog domain. Raw invalid masks can make this local predecessor vacuous;
node validity remains the responsibility of the separate closed-certificate
checker. This does not itself assemble a policy or prove closure. The opening
family passes the existential local check while the singleton initial set fails.
Three new certificate mutations reject empty-choice acceptance, omitted J and a
dropped catalog column. All 66 public laws/imports plus six example laws, 32 core
mutations, eight certificate mutations, seven negative controls and the unchanged
JS oracle pass. Runtime/digest/toolchain/interface remain unchanged. README and
current obligations identify existential search; scoped agent semantics/workflow
need no edit. Optional kernel/external/remote gates remain unrun; no proof-only
Rust/performance rerun is needed. Concrete family search and remaining geometric/
whole-bag obligations remain open.

### Every discrete descent position is clear and retains four cells

`hard_drop_descent_clear` covers every integer shift from zero through the
actual common landing shift, on any live board at a legal starting column. At
every such position the canonical board sprite has four physical cells and is
disjoint from old cells. Scalar distance bounds propagate from the actual minimum
to all earlier shifts; canonical floor/width lemmas preserve support throughout.

Blind review confirmed this starts at the encoded staging rows 28–31, includes
all overflow storage and does not require the falling sprite to remain below
the playable ceiling. It is a straight fixed-column/fixed-rotation descent, not a
wall-kick/spawn-motion model. It does not yet prove blocking contact at the next
step. Existing scalar/collision/translation/width controls cover dependencies.
All 67 public laws/imports plus six example laws, 32 runtime mutations, eight
certificate mutations, seven rejection controls and the unchanged JS oracle
pass. Runtime/digest/toolchain/interface/workflow are unchanged. README/agent
guides need no change for this geometric proof helper. Optional kernel/external/
remote gates remain unrun; proof-only Rust/performance reruns are not needed.

### Blocking contact fixes the hard-drop stopping point

`hard_drop_blocked_below` supplies a selected local window column whose next
one-bit downward shift either loses exactly one floor cell (old height zero) or
hits an old cell at `height-1`. These are direct structural count/bit witnesses.
Minimum attainment selects a limiting distance; inactive columns are ruled out
by the canonical shift's strict bound below 32. Canonical scalar proofs inspect
highest occupied bits while leaving all lower bits arbitrary.

Blind review confirmed this is a local read-window witness. The public legal
column premise and established canonical support/width bridge interpret active
columns physically; it does not literally return a global board collision.
Together with `hard_drop_descent_clear`, it supplies clear four-cell positions
through landing and obstruction at the immediately next step. It does not assert
all still-lower positions collide (holes can lie below a stack), or provide
rotation/spawn-motion, ceiling, successful-play or survival guarantees.

A false premature floor-contact claim is rejected. A contact-spec mutation using
a two-step instead of one-step floor count is rejected; existing runtime distance,
metadata and geometry controls remain unchanged. All 68 public laws/imports plus
six examples, 32 runtime mutations, nine certificate/spec mutations, eight negative
controls and the unchanged JS oracle pass. Runtime/digest/toolchain/interface are
unchanged. README and scoped agent status are updated for the now-established
path/contact facts; shared workflow is unchanged. Optional kernel/external/remote
gates remain unrun, and no proof-only Rust/performance rerun is needed.

### Named tetromino accounting within prefixes and complete bags

`bag_prefix_no_repeat` proves each queried piece occurs at most once in every
accepted non-refilling prefix from a full mask. `full_bag_exactly_once` proves
that any accepted full-to-empty epoch has seven records and exactly one of each
queried piece, without a length/permutation premise. A joint induction tracks
physical bit count and named membership simultaneously, deriving valid before/
after draw masks from actual accepted calls. `all_bags_exactly_once` lifts the
summary to every supplied complete fresh epoch in a finite batch list.

Blind review confirmed these are bag-only histories and that Batches independently
restart at 127; the three new laws do not themselves concatenate epochs through
a continuous zero-to-full boundary or extract them from a complete game trace.
The established draw-refill equality justifies that boundary behavior, but an
explicit concatenation bridge is the next increment. An independent two-bag
forward/reverse-order witness checks. A mutation conflating named pieces is
rejected. The first mutation draft duplicated an affine piece and was rejected
by quantity checking; it was replaced by the well-typed constant-true comparison
so the retained control reaches the intended named-transition claim.
All 71 public laws/imports plus six examples, 32 runtime mutations, ten
certificate/spec mutations, eight rejection controls and the unchanged JS oracle
pass. No runtime/digest/toolchain/interface changes occurred. README and scoped
agent status distinguish named bag accounting from the pending concatenation
bridge. Optional kernel/external/remote gates remain unrun; proof-only changes
need no Rust/performance rerun.

### Complete bag batches concatenate through actual automatic refill

`bag_batches_are_continuous` proves that flattening supplied full-to-empty
epochs yields a continuous accepted `Game.draw` trace. `BagRun.Run` permits
incoming zero masks and links every recorded successor to the next actual draw.
The empty batch list performs no draw and ends at 127; every nonempty list ends
at zero, since refill happens only on the next draw. Generic epoch append and
zero/fresh draw equality compose the boundary without a reset operation.

Blind review confirmed the direction: supplied complete batches become a continuous
run. It does not partition every arbitrary run, handle incomplete final bags in
this theorem or extract bags from a board-evolving game trace. The independent
14-draw forward/reverse witness checks across its actual exhausted boundary.
All 72 public laws/imports plus six examples, 32 runtime mutations, ten spec/
certificate mutations, eight rejection controls and the unchanged JS oracle pass.
Existing refill/consumption controls cover its core dependencies. Runtime/digest/
toolchain/interface are unchanged. README and scoped agent status distinguish
established concatenation from remaining game-trace extraction. Optional kernel/
external/remote gates remain unrun; no proof-only Rust/performance rerun is needed.

### Complete valid-state preservation along actual game histories

`initial_state_valid` states the real initial board/bag contract together.
`game_history_state_valid` composes board preservation with actual draw/play bag
preservation over arbitrary successful board-evolving histories. A valid starting
state therefore ends with no full rows, no overflow and only seven bag bits.
Zero remains a valid exhausted mask. The start need not be reachable or new.

Blind review confirmed this is range/board validity, not per-piece counting or
bag partition, and that the history already assumes every move succeeds. It
constructs no successful extension. Existing board/consumption/high-bag-bit
mutations cover the composed dependencies. All 74 public laws/imports plus six
example laws, 32 runtime mutations, ten spec/certificate mutations, eight rejection
controls and the unchanged JS oracle pass. Runtime/digest/toolchain/interface are
unchanged. README and scoped agent status now state full successful-history
validity. Optional kernel/external/remote gates remain unrun; no proof-only Rust/
performance rerun is needed.

### Exact placement bag preservation and game-to-bag trace projection

`play_preserves_remaining` proves successful placement preserves the turn's
entire remaining mask exactly, including raw high bits. Consumption happens only
at draw. `game_history_bag_trace` projects each actual successful play record to
its piece and actual successor bag, producing an exact continuous `BagRun.Run`
with the game's start/end masks. A conditional draw/play step establishes the
post-play mask is precisely the draw's result, independently of board evolution.

Blind review confirmed this is forward projection for arbitrary successful
histories, without a starting validity premise. It does not lift bag traces to
successful games or automatically partition complete/incomplete epochs. Those
limits are distinct from the now-proved full-bag summaries and refill concatenation.
A new runtime mutation consuming an extra low bit during placement is rejected.
All 76 public laws/imports plus six currently imported examples, 33 runtime
mutations, ten spec/certificate mutations, eight negative controls and the unchanged
JS oracle pass. Runtime source/digest/toolchain/interface are unchanged. README
and scoped agent status now identify game-to-bag projection as established.
Optional kernel/external/remote gates remain unrun; proof-only changes need no
Rust/performance rerun.

### Concrete five-bag return witnesses and a rejected seed family

The bounded offline beam search found two actual 35-piece empty-board returns:
canonical O/I/S/Z/T/L/J repeated five times, and its reverse repeated five times.
Both clear 14 lines and end exhausted at `State{empty(), 0}`, rather than init's
full mask. Literal `Rules/FiveBag.bend` records and `Examples/FiveBag.bend` proof
terms check every draw, move, successor and returned line count. The public
`five_bag_return_exists` supplies the canonical existential witness. The proof
closure contains no JS controller or foreign witness acceptance.

The two traces seed 70 complete states and 70 visible-turn/action entries.
`five_phase_seed_not_controllable` proves even the existential predecessor fails
at init; a separate example rejects the actual table's closure. Initial I leaves
mask 125, missing from this exact family. Blind review confirmed the positive
claims are finite fixed-order histories, and the negative concerns this precise
family, not safe I play outside it or all larger families. The final exhausted
state is not falsely equated with init.

`research/five-bag-search.mjs` and `make research-cycle` reproduce the offline
search using the compiled Bend game, pinned Bun and board/mask deduplication.
Width 600 canonical and width 5,000 reordered attempts retain 10 cells; width
5,000 canonical/reverse attempts return empty after 3,796,980/3,580,256 transitions.
Their inputs, weights, source identities, logs and reports stay in ignored
artifacts; new pinned reproductions match both witness traces exactly. These are
not general search-impossibility or standalone throughput results. `FIVE-BAG.md`
records the five boundary phases and exact scope.

A forged witness move is rejected, as is the false claim this table is universally
closed. All 78 public laws/imports plus ten example laws, 33 runtime mutations,
eleven spec/certificate mutations, nine rejection controls and the unchanged JS
oracle pass. Runtime/digest/toolchain/interface remain unchanged. README and agent
guidance cover research evidence and fixed-order/all-order distinctions. Optional
kernel/external/remote gates remain unrun; no proof-only Rust/performance rerun is
needed. No M2/M3 certificate has been found.

### Unbounded fixed-order play with one visible-turn policy

`fixed_order_unbounded_play` proves actual policy execution of any natural number
of repetitions of either checked five-bag record block, with exactly 35n plays
and 14n lines. Mode stays fixed for the entire run. One constant 70-entry table
handles both streams using only visible turns. `Policy.Follows` requires every
advance to equal Some(Played); unavailable/invalid/top-out shortcuts are excluded.
Zero repetitions end at init, while positive repetitions end empty/exhausted.
The next block proceeds through actual refill, without a reset.

Blind review confirmed unbounded compatible executions for two periodic streams,
not arbitrary bag switching/permutations. Follows checks actual policy outcomes;
stored move fields are separately checked by the finite GameHistory witnesses.
The 70-state family remains formally rejected as an all-order Atlas.

The first combined check exhausted the unchanged ten-CPU-second budget despite
individual module passes. Factoring repeated direct proofs and testing comparator
order/lazy fallback did not solve it. A temporary compiler copy added timing logs
only; the trusted pinned compiler was untouched. Per-definition timing identified
repeated expansion of the same concrete trace types. Experimental comparator/
dispatch/lookup changes were discarded. The final proof stores the checked period
and nonempty fact in reusable data (`AtlasCycle`), then inducts over abstract
periods. This preserves the complete statement and progress counts. The original
full-closure gate passes at about 7.82 CPU seconds in the retained measurement,
within its original 10 CPU / 60 wall limits. Profiles and rejected snapshots stay
in ignored artifacts; this is checker-budget work, not game throughput evidence.

Controls reject a wrong fixed-policy move, dropped repetitions and an unavailable
step substituted for Played. All 79 public laws/imports plus ten example laws,
33 runtime mutations, fourteen spec/certificate mutations, nine negative controls
and the unchanged JS oracle pass. Game source/digest/toolchain are unchanged.
README, current obligations and scoped agent guidance describe the exact fixed-
stream scope and reusable certificate method. Optional kernel/external/remote
checks remain unrun; no proof-only Rust/performance rerun is needed. No standard
all-order M2/M3 certificate is claimed.

### Automatic ordered partition of every successful new-game bag trace

`continuous_bag_partition` constructs complete fresh-to-empty epochs and a final
prefix for every finite accepted trace beginning at mask 127. The exact ordered
cover equation preserves every draw. `game_history_bag_partition` applies it to
the previously established actual-game projection. A structural accumulator
carries the open epoch; exhaustion closes it, and the next draw uses the actual
zero-mask refill. Affine continuations pass the remaining trace proof into only
the selected branch. Runtime `Game.bend` is unchanged.

The remainder ends at the effective pre-draw mask: zero normalizes to 127,
represented by an empty next-bag prefix, without another draw. Blind statement
review confirmed this one-way scope and noted that the partition alone cannot
distinguish endpoint zero from 127; the exact trace premise excludes a mismatch.
It asserts neither uniqueness, successful extension nor an Atlas. Existing
full-epoch theorems establish seven draws and exactly-once named pieces; prefix
laws establish no repeats. The empty trace is intentionally admitted.

Three checked examples inspect the actual partition output for empty input,
an exhausted full bag and a complete bag followed by a refilled two-draw prefix.
An isolated well-typed mutation replacing the effective partial mask with 127
is rejected by `refill_false`, after its unchanged positive entry passes. All
81 public laws/imports and thirteen examples pass the full root closure within
the unchanged 10-CPU/60-wall-second guard. `make test` passes with 33 core and
fifteen spec/certificate mutations, nine rejection controls and the unchanged
896-bag/32,599-placement/10,000-step JS oracle. Logs and statement review snapshots are retained under
`artifacts/theorem-development/`. No extra prover/dependency or runtime change
was introduced; optional BendTT/external skill tools, remote CI, GPU/native
exhaustive checks and unrelated root Cargo/performance reruns remain unrun.
The all-order closed-policy witness and formal Rust bridge remain open.

### Bounded-memory parallel online return search and checker soundness

The active objective remains an all-order safe return from the actual empty
board, with finite/low retained memory and high parallel computation. No safe
family or infinite-play witness has been substituted by the first-bag result.
`PARALLEL-RETURN.md` records the precise AND/OR quantifiers and open obligations.

The host producer now searches exact actual-game successors depth first, with
bounded exact-key memo storage and zero-memo recomputation supported. CPU workers
split the seven opening draws. Each chosen move is fixed before all future-draw
obligations are explored. Decision-only certificates stream to bounded files;
the default verifier recomputes every successor/leaf with a small DFS stack.
Work/output exhaustion is UNKNOWN. Complete bounded LOSE is distinct from global
unwinnability. New output directories retain prior evidence.

A first-bag height-three return was found for all 5,040 legal orders: four CPU
workers, 8,192 memo entries/worker and 10,000,000 work units/worker. Streamed replay
checks 8,659 internal decision rows; seven shards occupy 193,679 bytes and require
at most 16 pending states during replay. There are 1,638 distinct endpoints
(322 eight-cell and 1,316 eighteen-cell boards), not a proved safe family.
A height-four return also succeeds with no memo. A four-worker run used about
279.5 MiB total RSS despite zero memo; runtime/GC overhead remains material.
One `--smol` trial did not establish a clear reduction; its rejected evidence is
retained and the default mode is unchanged. The height-two first-bag and
35-piece empty-return probes remain UNKNOWN at their recorded budgets.

The pure Bend `Return.check` independently accepts the generated three-row
shards. Generic `return_tree_sound` is proved in the ordinary checker after blind
back-translation confirmed all seven choices, actual complete-state successors,
admission, target semantics, finite history memory and lack of a closure claim.
The generated large certificate has computational acceptance evidence only; it
is not a literal root proof theorem, a proved JSON decoder or a BendTT result.

`make test` passes with 82 public laws/imports, seventeen example laws, 33 core
and twenty spec/certificate mutations, nine original rejection controls and the
unchanged game oracle. Added controls exercise an online-choice trap that
clairvoyant plans pass, exact bounded LOSE, cache/no-cache agreement, work/output
UNKNOWN, all 5,040 first-bag paths without memo, truncated/missing/invalid/extra
rows, duplicate initial pieces, two real worker threads and compiled Bend replay.
The complete import closure remains within the unchanged 10-CPU/60-wall-second
guard. Runtime Game.bend and toolchain pins are unchanged; Rust/performance,
optional BendTT/external-skill/remote/GPU/native-exhaustive gates remain unrun.
All logs, reports, statement snapshots and initial proof-layout failure are
retained under ignored `artifacts/parallel-return/`. Next work is a certified
continuation for the entry family and ranked/shared return graphs that avoid
unfolding `5040^5` paths; the ultimate all-order goal stays active.

### Nonempty return programs transport through actual bag refill

`return_tree_refills` proves equality of checker results for the same Respond
root, board, target and seven edges at masks zero and 127. It covers every raw
board, not only reachable/live boards, and does not assume or conclude accepting
checks. The proof uses the actual draw/refill behavior and equal root admission
checks. It does not identify the two states or transport a Finish target test.

A fresh context-free blind statement review confirmed this exact scope before
writing the proof. The false extension to Finish is rejected at its intended
claim, and an isolated well-typed core mutation returning zero instead of a
fresh full mask fails the new `refills` proof. All 83 public laws/imports and
seventeen examples pass within the unchanged checker guard; `make test` passes
with 34 core mutations, twenty spec/certificate mutations, ten negative controls
and the established game/parallel-return suites. Logs and the review snapshot
are retained under `artifacts/native-return/`. Game.bend, toolchain pins and
previously unrun optional gates remain unchanged. No accepting all-order return
or infinite-play claim follows from this bridge; the active goal remains open.

### Native bounded producers, complete two-bag entry and on-disk endpoint census

The native lane adds safe pure Bend search and runtime emission modules outside
the proof closure. A fuelled explicit AND/OR stack retains at most forty action
candidates per active depth; it has no memo and recomputes successful subproblems
when streaming decisions. It calls the unchanged actual game and is an untrusted
producer, not a newly proved solver. Native input validation, positive replay
and the already proved return checker remain distinct evidence layers.

One complete first-bag height-four producer emitted 8,660 rows / 5,040 leaves
with 5,079,589 machine ticks and 3,580,040 search placement calls. Its measured
single-worker footprint was 1,753,088 bytes RSS, 1.46 seconds wall / 1.21 CPU.
The initial structural equality prototype emitted identical bytes in 184.24
seconds; direct comparison of all eleven words, confined to this producer,
removed that cost. The canonical game and proof-facing equality are unchanged.
These are component/workload observations, not universal throughput claims.

All 1,638 exact first-bag endpoints were then searched on four CPU workers.
At height <=6, budgets of 8m ticks accepted 1,475; retries of the remaining 163
at 32m accepted 147; retries of the remaining sixteen at 128m accepted fourteen;
the final two accepted at 512m. Smaller-target probes are retained: all starts
at height four / 2m stayed UNKNOWN, while the first 64 at 8m yielded six accepted
height-four and 47 accepted height-five programs. Native ticks differ from JS
work units. Partial programs never counted as accepted returns.

The composition audit replays the original complete first bag from init,
rechecks source-bound native programs and every exported leaf, prefers tighter
accepted continuations, and finds no missing endpoint. It therefore accepts
finite online entry for all 25,401,600 ordered pairs of bags, ending exhausted
at height <=6. Every selected finite program also passes compiled pure Bend
Return.check; these large instances remain computational evidence, not literal
root proof terms or a formally proved decoder. Native first-bag replay uses
at most 22 pending states; repeated boundary states share their continuation.

The 8,255,520 selected leaf records yield 801,149 exact candidate states in a
44,314,624-byte SQLite table. The constructor streams 4,096 records at a time
with an 8 MiB page cache; a measured run used 38,191,104 bytes RSS. All masks are
zero, rows normalized and cell counts six modulo ten. The frontier is not
certified safe. Its growth makes a ranked/shared graph and joint family/policy
refinement preferable to blindly materializing another bag's billions of rows.

`make test-native-return` passes source checking, eight model cases / native
small-game decisions, full-word comparison defects, two CPU producers / 5,040
orders each, pure Bend replay, raw input bounds, work/certificate/leaf-byte
UNKNOWN, omitted J, truncation, duplicate roots and forged leaf rejection.
The optional-start replay API extension also tightened legacy decoding: a
legacy certificate cannot inject a starting state. A leaf finalization bug was
corrected before acceptance; pending leaves are written before closing the
export. Failed/error/UNKNOWN evidence and baseline sources remain retained.

`NATIVE-RETURN.md`, the entry manifest, all retry reports, compiled Bend acceptance,
review snapshots, frontier databases and raw resource logs identify the checked
artifacts. The ordinary gate still has 83 public laws, seventeen examples,
34 core/twenty spec mutations and ten negative controls. Game.bend and toolchain
pins are unchanged; previously unrun optional and unrelated merge gates remain
unrun. No all-order closed safe family or infinite-play result is claimed, and
the active goal remains open. Next work must address the measured 801,149-state
frontier and shared/ranked proof obligations rather than count a longer finite
prefix as completion.


### Bounded memo, shared ranked graphs and hard-state replay

The new native graph producer uses a fixed-capacity exact state/depth cache and
postorder node references. Repeated states share previously completed programs;
failed/UNKNOWN partial work is never accepted as a positive certificate. The
independent host verifier recomputes every available draw/move, checks exact
successor/rank references and the actual root, and streams 104-byte disk rows.
It does not retain or unfold the graph. The producer and decoder/checker are
unproved; the one-bag integration fixture additionally passes compiled pure
Bend Return.check after bounded test-only expansion.

The two hardest known starts accept at 80,002,857 / 112,286,539 ticks with power
16, compared with 220,954,680 / 261,159,758 without memoization. Each covers all
5,040 next-bag orders. Producer RSS is about 9.6 MiB. The init/height-four graph
accepts in 642,947 ticks / 5,561 nodes with about 2.7 MiB measured producer RSS,
but is larger than the earlier text tree. A direct fourteen-piece / height-six
query exhausts 512m ticks; its evidence is retained as UNKNOWN. These changes
improve finite search/reuse, not the known survival horizon or safe-set claim.

`make test-native-return` covers 21 small decisions with disabled/tiny/normal
caches, a full-bag positive graph, compiled Bend replay, fourteen malformed
graph/ABI controls, and work/byte UNKNOWN. `NATIVE-RETURN.md` records parameters,
source/artifact identities, resource measurements and rejected evidence under
`artifacts/dag-return/`. The ordinary suite still checks 83 laws / seventeen
examples / 34 core and twenty spec mutations / ten negative controls. No runtime
kernel, pin, public law or Rust source changes. The ordinary and extended native
gates pass; optional kernel/external/GPU/remote/root merge gates remain unrun.
The active infinite-play goal remains open, with ranked-graph formalization,
parallel local checking and safe-family refinement next.


### Parallel local graph replay

Reverification can now divide an immutable ranked graph into 1..16 contiguous
CPU-worker ranges. All actual current-piece moves, complete successors and
strictly decreasing references are recomputed locally. The coordinator requires
all ranges, their ordered full coverage and digests, then checks the requested
root. A passing range alone is not finite-return acceptance. Fixed row buffers
and disk lookups avoid retaining the graph; runtime/GC heaps remain additional
memory costs. Workers use the pinned runtime's small-heap option.

The expanded native integration gate passes serial/four-worker equivalence,
worker capping, all eleven binary rejection controls on both paths, three direct
ABI controls, invalid counts and deliberately incomplete coverage. The full
ordinary suite passes without changing its proof closure. An initial shutdown
stall was corrected by tracking only live workers; its failed logs/source are
retained. No passing verdict was emitted by the stalled attempt.

A synthetic 556,100-row / 970,700-edge replay measured 2.10 seconds / 84.1 MiB
for serial small-heap execution, 1.11 seconds / 146.5 MiB for four workers, and
1.40 seconds / 212.1 MiB for eight. Four normal-heap workers measured 0.80 seconds
/ 271.8 MiB. These are individual workload measurements, not universal speedups
or hard memory caps. The synthetic table repeats an existing one-bag program;
its finite horizon remains seven pieces. `NATIVE-RETURN.md` and ignored evidence
record exact sources, commands, bytes, runtime/host identities and failed probes.
No Game.bend, Rust, pin or public-law changes. Graph-soundness/decoder proofs and
the all-order closed safe-family witness remain open; optional and root merge
gates remain unrun. Agent guides were reviewed: their existing native replay,
proof, documentation and artifact rules already cover this increment.


### Ordinary Bend soundness for finite ranked return graphs

`return_graph_sound` constructs a nonempty checked ReturnTree with structural
response depth at most the requested bound from any accepted typed postorder
graph and exact root. All current-piece branches use actual draw/play, exact
complete successors and earlier-node references. The existing return-tree
soundness theorem gives the actual finite-play interpretation. Targets still
need independent closure and initial-entry arguments before infinite play.

The statement was blind-reviewed, strengthened to include an explicit depth
bound, and reviewed again before proof writing. Two separately reviewed literal
examples cover an O-only partial bag and both O/I remaining orders; they are not
full-bag or shared-descendant claims. The generic proof checks inside the full
unchanged 10-CPU/60-wall-second root gate. `GRAPH-RETURN.md` documents the proof,
its upper-bound/existential-tree scope and retained review/development evidence.

The compiled pure Bend graph checker also accepts the 5,561-node init graph and
3,326/3,535-node hard-state graphs, each covering 5,040 next-bag orders. The
materializing adapter validates scalar bounds before crossing the typed ABI,
rechecks the binary graph and binds original reports/checker hashes. These large
instances remain computational acceptance; decoding, fast disk/parallel lookup
and backend correspondence are not proved by the typed graph theorem.

`make test` passes 84 public laws / nineteen examples / 34 core and 29 spec
mutations; the separately rerun updated negative suite rejects twelve controls.
`make test-native-return` passes the existing suites plus direct compiled graph
acceptance, nine semantic and three raw-value defects and structural bound
controls. Game.bend, pins and Rust are unchanged. Optional kernel/external/GPU/
remote and unrelated root merge/performance gates remain unrun. Guides were
reviewed; existing proof/replay/doc requirements cover this increment. The
active goal remains open: the next search must supply a genuinely closed safe
family and actual new-game membership/entry, not just more finite prefixes.


### Isolated hole-free boundary-family search

After `231c07d2`, a source-bound native fork strengthened only its leaf target to
an exhausted height bound plus contiguous occupied prefixes in all ten columns.
Game.bend and tracked producers are unchanged. Independent graph/actual-move and
solid-leaf audits accept first-bag entry at height four into 1,416 exact states,
and a height-six variant into 1,507. The height-four graph also passes compiled
pure Bend checking of the ordinary height target. The stronger target itself
remains a host-audited property, not a new typed predicate/theorem.

A height-three attempt exhausts 512m ticks. Thirty-two deterministic continuation
screens exhaust 8m each. Larger height-four and relaxed height-six retries yield
five solve winners; all five then pass independent emitted-graph/solid-leaf
audits, each for all 5,040 next-bag orders. Four are actual first-bag endpoints;
this falls short of continuation coverage for the full 1,416-state family.

`SOLID-BOUNDARY.md` records exact sources, budgets, status tables, board/count
censuses, artifact hashes and component resource measurements under ignored
`artifacts/solid-boundary-probe/`. It also records a corrected audit API mistake
that rejected before acceptance. Fork source checking/build and replay/audits
pass; existing ordinary/native gates are retained from the unchanged formal
increment. No proof/runtime/kernel/pin/Rust source changes or new public laws.
The active goal remains open; next is an explicit proved solid target and
refinement of its actual online closure obligations. Existing guides and rule
coverage docs were reviewed and need no procedural/coverage edits here.


### Explicit solid target, raw-column interpretation and native integration

Two new ordinary Bend laws prove that the constant-size bitwise column test
accepts exactly a low occupied prefix, for every raw U32, and that SolidBoundary
combines all ten prefixes with the actual exhausted height predicate. The
statement review checked the pinned Base increment/bit-order/zero semantics.
Zero and all-one raw words are included; live/normalized state admission is
separate. The unchanged generic return-tree and graph theorems cover the added
target. Game.bend and its fixed ten-column representation are unchanged.

The tracked DAG producer/controller now support explicit boundary/solid targets,
with a fresh fixed-target cache and header/report binding. Serial/parallel replay
and the compiled Bend adapter enforce the selected predicate. The tracked solid
run reproduces exactly the prototype height-four graph bytes and work counts;
two entry and five continuation graphs pass compiled checking directly as
SolidBoundary instances. Large-instance decoding/backend and closure claims
remain open. A diagnostic-order race in parallel rejection controls was fixed;
only relevant guards with an actual rejecting exit count, never a timeout.

Ordinary gates pass 86 laws / nineteen examples / 34 core and 33 spec mutations /
twelve negative controls, plus 66,112 raw-word cases and all-column/target guards.
Native gates pass 25 small decisions, explicit-solid production, target header
binding and serial/parallel/Bend replay. Relevant docs/guide interfaces were
updated; optional kernel/external/GPU/remote and root Cargo/performance merge
gates remain unrun. The source-bound four-worker screen of all 1,416 endpoints
finished with 590 solve-only WIN / 826 UNKNOWN, with no loss/error reports.
Those positive solve counts are not accepted certificates; emitted-graph audits
and the unresolved continuations are the next research obligations.
No safe-family or infinite-play milestone is claimed.


### Audited solid continuations and shared certificate corpus

All 590 winners from the 1,416-endpoint screen now have emitted programs accepted
by actual Game replay and the compiled Bend SolidBoundary checker at `d4b587b5`.
Exact index/start/digest coverage was audited. Under the fixed first-bag entry
policy, these roots cover 2,270 of 5,040 first-bag orders and all 5,040 next-bag
orders for each, or 11,440,800 two-bag order pairs. The other 826 endpoint
continuations remain UNKNOWN; full solid continuation and safe closure are open.

Exact state/depth sharing reduces the 590-program corpus from 1,839,441 rows /
191,301,864 bytes to 929,853 rows / 96,704,712 bytes. The remapped multi-root
prototype passes independent streamed host transition/target/root replay.
Original programs pass compiled Bend individually; the merged instance has host
acceptance only. No merger, decoder/backend or infinite-play theorem is claimed.
`SOLID-BOUNDARY.md` records artifact identities, bounds, coverage and component
memory/time observations. This is documentation/evidence-only after the passing
ordinary/native source gates at `d4b587b5`; they were not rerun. Game.bend and
all tracked runtime/proof sources, pins and Rust are unchanged. Optional and root
merge gates remain unrun. Next is the unresolved continuation/closure search.


### Seventeen additional solid continuations and bounded search comparisons

Source-frozen scoring, budget/cache and reflected-program experiments increase
checked continuation coverage from 590 to 607 first-frontier roots; 809 remain
unresolved. All seventeen additions pass actual Game replay and compiled Bend
SolidBoundary checking for every next-bag order. Exact root/start/report/table/
acceptance coverage is re-audited in `artifacts/solid-proof/corpus-v4.json`.
They cover 2,344 of 5,040 first-bag orders under the original entry policy, giving
11,813,760 conditional two-bag order pairs, without full continuation or closure.

Six orderings on sixteen fixed UNKNOWN starts yield two distinct new roots at
32m ticks. Raising baseline work to 128m yields three additional new roots;
cache power 18 supplies the same winning set as power 16 on this sample.
Twelve more roots come from reflected finite programs, all rechecked against the
actual catalog and transitions; no general reflection theorem is assumed.
An exact 603-root restricted-entry attempt exhausts 64m ticks with UNKNOWN.
`SOLID-BOUNDARY.md` records source identities, parameters, complete status counts,
digests and failures. The next search should explore placements more fairly,
while keeping interrupted branches UNKNOWN and preserving the full closure goal.

Only documentation and ignored experiments changed. Game.bend, all tracked
proof/runtime code, toolchain pins and Rust remain unchanged. Ordinary/native
source gates are retained from passing `d4b587b5` and were not rerun; artifact
replay, compiled Bend checks and exact corpus/path audits pass. Optional and
root merge gates remain unrun. Guides, README and RULES were reviewed and need
no setup, law-coverage or workflow edits for this evidence increment.


### Fair current-piece sharding and reuse of checked positive tasks

At `9b8a6604`, an ignored coordinator extracted 4,000 exact positive rank-six
tasks and scanned all 809 unresolved roots. Sixteen roots with the most known
first-move children were selected. Four workers tried capped candidate queries,
keeping UNKNOWN distinct from completed losses. Six complete roots and 59 child
programs emerged; all emitted children and assembled roots pass actual replay
and compiled Bend checks. Focused missing-response retries add two child/root
programs, with one exhausted case remaining UNKNOWN. Two reflected programs add
two more roots. Five damaged-root controls reject in both checkers.

Exact coverage is now 617 / 1,416 frontier roots, with 799 unresolved; the fixed
entry policy reaches certified next-bag responses for 2,376 first-bag orders,
covering 11,975,040 ordered two-bag pairs. The complete positive-task index has
4,183 exact rank-six tasks from 678 accepted source programs. Its remaining-root
rescan finds no newly complete root. `FAIR-RETURN.md` records inputs, bounds,
source/corpus/index hashes, component memory/time observations and failures.
It also states an unproved solid-target potential: a seeded finite probe finds
no counterexample in 983,040 successful placements / 4,096 full-row clears, while
a non-hard-drop insertion breaks the proposed bound. Sampling proves no universal
lemma. No potential-based pruning, recursive fairness, closed-family or infinite-
play result is claimed.

Only docs and ignored experiments changed. Game.bend, tracked proof/runtime
sources, pins and Rust are unchanged. New artifact coverage/replay/compiled Bend
checks and negative controls pass; ordinary/native source gates remain the
passing `d4b587b5` gates and were not rerun. Optional and unrelated root merge
gates remain unrun. Guides and RULES were reviewed; README links the new note.


### Missing-cell potential: interpretation, row clearing and solid endpoint

After `b54d6785`, six reviewed ordinary Bend laws establish the overhang mask's
structural meaning, occupied-row commutation, exact physical deficit count across
ten columns, full-row/actual-clear-loop invariance and zero on solid boards.
`Rules/Potential.bend` uses structural counts; `Proofs/Potential.bend` contains
safe structural proofs. The per-hard-drop and actual-history bounds remain open;
reviewed drafts are retained outside LAWS.bend. No pruning or kernel change.

`make test` passes 92 public laws / nineteen examples / 34 core and 37 spec mutants
/ fourteen negative controls plus unchanged game/return suites. New compiled
controls cover 66,593 columns, 8,192 commutations, 2,048 clears, all fields and raw
counterexamples to dropping the full-row premise or asserting a zero converse.
Development logs, failed checks and two blind reviews are retained under
`artifacts/potential-proof/`. `POTENTIAL.md` records the remaining geometry/history
and optimized-popcount obligations. README/RULES/OBLIGATIONS are updated; agent
guides were reviewed and need no workflow change. Native, optional and unrelated
root merge/performance gates remain unrun. Existing finite coverage stays 617
roots / 799 unresolved, without safe-family closure or infinite play.


### Actual hard-drop potential bound and strict solid-return cutoff

Following `7bf080da`, ordinary Bend proof terms establish that actual successful
hard drops from valid boards reduce the physical missing-cell potential by at
most four. Overhang subset proofs use above-top landing geometry, then deficit
count inequalities, the existing actual-merge/four-cell laws and clear invariance.
Successful-history induction and depth monotonicity establish that a valid start
with potential greater than four times remaining placements cannot reach solid
columns within that depth. No all-order success or general losing-state claim
follows. An actual one-I clearing history attains four and remains admitted at
depth one. Independent blind reviews cover all four public statements and example.

The unchanged ordinary root gate passes 96 public laws / twenty examples. The
final default checks include 34 core / 41 spec mutations, fifteen negative controls
and 61,440 compiled successful-placement comparisons. Development proof failures
and review snapshots remain under `artifacts/potential-step-proof/`; no law or
checker limit was weakened. `POTENTIAL.md` records semantics, dependencies and
remaining gates. Native producer adoption and performance evaluation are next.
Game.bend, the toolchain and the 617-root finite coverage are unchanged; kernel,
external tools and unrelated merge checks remain unrun.


### Native adoption and 727 further checked solid continuations

After `28b3c9f9`, NativeDag uses the proved physical-count cutoff only at positive-
depth SolidBoundary cache misses. Actual depth-zero targets, other target kinds,
cache bounds/lifetime and UNKNOWN on resource exhaustion are retained. The native
suite passes, including twelve new target/equality/cut/exhaustion cases across
cache powers 0/1/16. All 5,040 first-bag orders pass actual/parallel/compiled Bend
solid graph checks using 1,316,556 ticks and 633,280 placement calls.

A four-worker paired A-B-B-A comparison on sixteen frozen difficult starts
(depth seven, H=6, power sixteen, 32m-tick caps) leaves every baseline query UNKNOWN;
each candidate repeat completes fourteen WIN and two producer LOSE. Summed process
wall/CPU fall from 124.52/123.27 seconds to 25.43/24.08; maximum producer RSS is
10,256,384/10,272,768 bytes. Different completed work prevents interpreting this
as a kernel throughput multiplier. All fourteen positive sample programs pass
actual replay and compiled Bend graph checking.

The full fixed 1,416-root screen completes with 1,344 WIN / 72 producer LOSE in
130.38 seconds. All 727 newly positive roots are separately emitted and accepted
by actual replay and compiled pure Bend, each covering 5,040 next-bag orders.
Corpus-v8 records 1,344 accepted / 72 unresolved roots, 3,938,340 stored rows /
409,587,360 binary bytes. Exact original-entry path weights cover 4,738 first-bag
orders and 23,879,520 conditional ordered two-bag pairs; 302 first-bag orders still
reach uncertified continuations. `POTENTIAL.md` records source/artifact hashes,
parameters, scopes and remaining gates; full evidence remains ignored under
`artifacts/potential-native/` and `artifacts/solid-proof/corpus-v8.json`.

The 72 negative producer decisions have no independent negative certificates.
Later-family closure and infinite play remain open across all five cell phases.
Game.bend and the pinned compiler remain unchanged. The root proof closure is
unchanged from the passing 96-law/20-example default suite. Optional kernel,
external skill tools, GPU/remote and unrelated root Cargo/performance merge gates
remain unrun. Root/scoped guides and GRAPH-RETURN.md were reviewed; their existing
workflow and decoder/backend boundaries need no change.


### Restricted initial entry probe remains uncertified

At `63d220ac`, an ignored producer snapshot strengthened solid leaves with exact
corpus-v8 membership: hash bucket selection followed by all eleven word equality
checks. Every first-bag response remained online. Actual init / depth seven /
H=4 / power sixteen / one native CPU / GPU off / 32m ticks returned producer LOSE
after 29,452,238 ticks and 8,225,360 placements. No positive program was accepted;
this is not a negative certificate, impossibility proof or survival counterexample.

Compiled membership controls match an independent exact set on 63,720 cases,
including all original starts and every-field bit defects. Ordinary source
checking passes after correcting a computed match scrutinee; rejected source and
logs remain in `artifacts/potential-native/subset-entry/`. `POTENTIAL.md` records
target/header/replay boundaries and the extra subset/composition audit a positive
would require. Complete checked entry and later-family closure remain open.
No tracked Bend source, game, proof statement, toolchain or Rust source changed;
existing passed default/native gates still apply, optional kernel/external and
unrelated merge gates remain unrun. Other maintained docs were reviewed: their
1,344-root accepted coverage and open whole-frontier/closure status are unchanged.


### Complete checked two-bag solid entry via a mirrored target

Following `afe29f1f`, 128-bucket/full-eleven-word target membership was enlarged
to 2,533 original/reflected root hints. Actual init / depth seven / H=4 / power
sixteen / 32m ticks / one native CPU / GPU off finds an online first-bag program
in 11,495,948 ticks and 3,488,600 placement calls. Actual replay and compiled Bend
accept all 5,040 orders. Its 1,133 distinct endpoints require 955 existing and
178 reflected continuation programs. Every required reflection passes actual
Game replay and compiled pure Bend, with catalog-based orientation mapping.

The composition audit replays all programs and binds exact starts, target masks,
path weights and report/table/Bend digests. It covers all 25,401,600 ordered pairs
of bags, ending exhausted, solid and height at most six. Four composition defects
reject. Two reflection defects reject in both replay paths. Removing 1,490 stored
unreachable rows gives a rechecked 4,851-row / 504,504-byte initial graph. Compiled
Bend accepts it against Atlas containing exactly the 1,133 exhausted continuation
starts; missing-target and wrong-mask controls return false. `SOLID-ENTRY.md`
records all hashes, scopes, commands/artifacts and retained rejected evidence.

Broader-target probes of the original 72 unresolved roots give 21 producer WIN /
51 producer LOSE at depth seven/H=20; seventeen WIN persist at H=7. These extra
programs remain solve-only. Four depth-fourteen/H=6 samples exhaust 32m ticks and
remain UNKNOWN. Uncertified negatives are not impossibility results. Rechecking
the other unrestricted first-bag policy finds the same exact 1,416 endpoints;
mirrored target enlargement is the effective finite-entry refinement.

No tracked game/producer/proof statement, Rust, pin or dependency changed. The
ordinary root closure and existing passed default/native gates are unchanged;
new concrete source checks and compiled Bend acceptance/controls pass. Optional
kernel/external, GPU/remote and unrelated Cargo/performance merge gates remain
unrun. The complete entry is finite evidence, not a literal root theorem or safe-
family closure. The later endpoint family and all five cell-count phases remain
the next requirements for the active infinite-play objective.


### Exact bounded-memory census of the later solid frontier

After `52fea33d`, weighted traversal of the 1,133 selected continuation graphs
streams 1,363,335 physical terminal records / 65,440,080 bytes while accounting
for all 25,401,600 ordered bag pairs. Four workers use actual draw/play and exact
successor references; each shard checks endpoint exhaustion, normalization,
solidity, height six, phase-six cells and its complete 5,040 path weight.

An exact SQLite merger reads 4,096 48-byte records at a time with an 8 MiB page
cache, validates source/input digests and all eleven physical fields, and keeps
an exact 44-byte state primary key. The completed census contains 226,027 states
in 12,992,512 bytes; database/census SHA-256 and cell/height populations are in
`SOLID-ENTRY.md`. Integrity and total path-weight checks pass before the partial
database is renamed. Seven field/format controls reject. Maximum observed
collector-process RSS is 73,416,704 bytes across 1,133 measurements; the merger
uses 54,673,408 bytes RSS. These are component observations, not a pipeline cap.

All sources, weighted streams, identities, raw resource logs, controls and the
database remain ignored under `artifacts/solid-macro-refinement/second-frontier/`.
No tracked game/producer/proof statement, pin or Rust source changed, so existing
passed source/default/native gates are unchanged; new collector/merger checks
pass. Optional kernel/external, GPU/remote and unrelated merge/performance checks
remain unrun. README/NATIVE-RETURN/GRAPH-RETURN and root/scoped guides were reviewed;
their entry/evidence/workflow boundaries require no additional change. The later
family is a candidate frontier, not a certified closed safe set. All five phases
and infinite play remain open.


### Surface-family probes and a bounded feedback pilot

After c21f949f, a deterministic eight-per-stratum sample of the 226,027-state
second frontier yields 112 producer WIN / 24 producer LOSE. All 112 positive
full-bag continuations pass actual replay and compiled Bend. This does not cover
the whole frontier. D=1 normalized even prefix profiles (H<=6) number 9,731;
58 stratified nonempty samples and initial entry give only producer negatives.
D=2 has 730,423 profiles; its 59-state probe gives 28 solve-only WIN / 31 negatives.
An actual initial H=4 entry to D=2 is separately checked for all 5,040 orders and
1,094 endpoints. Predicate controls pass 876,252 cases; raw target satisfaction
remains distinct from admission. `SURFACE-CLOSURE.md` records exact definitions.

The SQLite feedback producer uses four workers, 32m ticks/query, exact 44-byte
keys and fixed-target cache epochs. It conservatively excludes producer-negative
states for this candidate and repairs parents, preserving all old evidence.
The 65-query pilot gives 56 checked finite positives / nine producer negatives,
40 trial exclusions and six initial repairs. Independent edge/digest audits
confirm OPEN with 50 READY / 18,671 NEEDS reachable states, no reachable exclusion
and no duplicate unchanged query. An actual one-tick control is stored UNKNOWN,
not excluded, and keeps the trial open. The oldest-first worklist has reached
READY states only in phases zero/eight; phase fairness is the next refinement.

All experiment source, raw results, per-epoch snapshots, program audits and the
work database remain ignored under `artifacts/solid-closure-probe/`. No tracked
Bend/Rust source, pin or dependency changed; new copied-source/concrete Bend and
control gates pass. Existing ordinary/default/native source gates are unchanged;
optional kernel/external, GPU/remote and unrelated merge/performance checks remain
unrun. Root/scoped guides and SOLID-ENTRY/GRAPH-RETURN were reviewed; the scoped
guide now records target-epoch, conservative-exclusion and closure-audit rules.
No closed safe family or infinite-play witness is claimed.


### Phase-fair feedback resume and broader height evidence

After 3d0ad9a1, the independently audited 65-query database is preserved while a
separate copy resumes with 256 more queries. A phase-aware worklist interleaves
0/2/4/6/8 and prioritizes initial repair; actual edge phases advance by eight
modulo ten. Four workers retain fresh target/cache epochs, 32m ticks and power
sixteen. The run totals 321 queries / 281 checked finite programs / forty producer
negatives, with 71 conservative exclusions and 66 parent repairs. The current
reachable graph has 215 READY / 76,098 NEEDS states, including READY programs in
all five phases. A separate audit validates both ledgers, exact roots/edges,
Bend/table/digest bindings and exclusion disjointness, and confirms OPEN.
`SURFACE-CLOSURE.md` records the separate database and audit hashes.

Retesting the 31 sampled H=6 negatives with D=2/H=18 gives four positive programs
that pass actual replay, compiled Bend and the stronger endpoint audit; their
attained endpoint maxima are 9/8/8/9. No lower-height exclusions are transferred.
The other 27 producer negatives remain uncertified. This does not certify a
broader closed family. Current fixed-depth DAG logic also forces a depth-fourteen
program to continue past a successful seven-placement return; a separately
proved bounded-duration lane with positive progress is the next useful extension.

All experiment source/data remain under ignored artifacts. Tracked Game/native/
proof source and toolchain pins are unchanged; current copied-source, concrete
Bend, stronger-target, UNKNOWN and independent worklist audits pass. Existing
ordinary/default/native gates are unchanged; optional kernel/external, GPU/remote
and unrelated merge/performance gates remain unrun. The scoped guide now records
phase-fair scheduling and preserving source-bound checkpoints across resumes.
No closed safe family, bounded-duration implementation or infinite-play proof is
claimed in this increment.


## Bounded-duration graph proofs

A separate `Rules/BoundedReturnDag.bend` shares exact graph data and root/rank
primitives, allowing a terminal zero reference at any positive rank only when
the actual successor is both admitted and in the target. The exact checker and
Game.bend are byte-unchanged. Four new public laws establish a nonempty checked
return tree with upper depth bound, inclusion of exact-checker successes, empty
rejection and terminal Finish equality. Two literal boosted partial-bag graphs
finish early and reject under exact checking. A fresh blind statement review
preceded proof terms and confirmed finite, existential, positive-progress scope.

The first root check required a natural-budget case split in the unchanged
terminal law; the first full suite required correcting the expected diagnostic
for a restrictive-reference mutant. Rejected evidence remains under
`artifacts/bounded-return-proof/`. The dedicated compiled suite passes 7,786
assertions, including all seven fresh-bag responses and actual top-out. Final
default coverage is 100 laws / 22 examples / 34 core and 46 spec mutations /
seventeen negative controls. `BOUNDED-RETURN.md` records scope and validation.
Optional kernel/external-tool/backend/GPU/root merge gates remain unrun. Native
integration is unchanged and not rerun. Next implement explicit bounded native
and file modes, ensuring early target successes cannot become zero-step root
certificates; safe-family closure and the active infinite-play goal remain open.


## Bounded native generation and parallel replay

Added a separate native bounded machine/binary and opt-in `--termination bounded`
to the streamed DAG driver. Internal admitted targets terminate without caching
zero-step winning roots; root progress and exact defaults remain intact. Live
headers, reports, serial/parallel replay and compiled-checker selection bind the
duration. Missing metadata means exact; unknown/null modes reject. The row layout
and Game.bend remain unchanged. Bounded logical path counts are null rather than
misapplying the exact-horizon formula to early-return prefixes.

Native integration passes twelve new decisions at cache 0/1/16, six positive
programs checked serially/in parallel/in compiled Bend, 22 rejecting commands,
five invalid-header reports, resource UNKNOWN and legacy exact controls. A
constructed graph has actual terminal lengths seven and fourteen. An initial
match-order error and a failed assumed height-six WIN are retained under
`artifacts/bounded-native/`; the latter exhausts its 32m ticks and is UNKNOWN,
not an exclusion or impossibility result. The height-twenty positive fixture
exercises integration only. Prior native/exact controls continue to pass.
`BOUNDED-RETURN.md` records commands, semantics, evidence and unrun gates.

The next search problem is short-return ordering: naive extra depth can pursue
longer branches before backtracking to a different first-bag move. Variable-
duration endpoint/feedback integration and the closed safe-family/infinite-play
goal remain open. No dependency, Rust source or proof claim changed.


## Duration-aware disk-backed endpoint collection

Added `dag-frontier.mjs` actual replay/reachability extraction and Python SQLite
census for exact/bounded graphs, requiring a matching compiled-Bend receipt.
All stored rows pass replay; a backwards one-byte-per-node disk marker visits
every root-reachable child and writes actual state/duration terminal records.
No graph array, expanded tree, endpoint set or order weights are held in the
production path. Exact state/duration deduplication uses 4,096-record chunks,
streaming digests and an 8 MiB SQLite page cache. These are component settings,
not a whole-pipeline RSS theorem or cap.

Seven small fixtures match an independent DFS oracle. Thirty-one commands cover
nine rejections, including a valid unreachable row excluded from the census,
an invalid unreachable row rejected after renewed hashes, stale receipts,
reused paths and altered phase/bag/ceiling/truncation. The mixed fixture yields
4,041 physical edges / 2,783 complete states, at durations seven/fourteen and
cell phases eight/six. `VARIABLE-FRONTIER.md` records exact scope and commands;
raw sources/receipts/logs remain under `artifacts/bounded-frontier/`.
No new law, Game/native producer change or safe-family result follows. The next
step is shorter-return selection and duration-aware candidate-worklist edges.


## Shorter-first search and fresh H=18 positive reuse

The same native binary/engine/start/height-six target/cache/budget succeeds at
depth seven in 483,637 ticks while the earlier direct fourteen query exhausts
32m ticks. Fresh compiled Bend checking, actual endpoint collection and census
accept the shorter program (1,943 complete endpoints). This supports shorter
attempts before expensive bounds on this fixture, without weakening the target.

An ignored four-worker H=18/D=2 prototype tries seven/fourteen with 32m ticks per
attempt / 64m maximum per root. Actual init accepts at seven: 2,171 physical
terminal edges / 1,160 complete states, attained height at most eight. Five prior
producer-negative samples, one per cell phase, remain UNKNOWN at fourteen;
none is excluded. Independent six-root/eleven-attempt source/endpoint audit
passes, and the old H=6 checkpoint is preserved.

A fresh exact-key H=18 worklist then replays 215 reachable positive bank roots
before installing their endpoints; no old negative exclusions are inherited.
With the new initial program it has 216 finite READY roots / 76,378 outstanding
states across all five phases. Independent sorted edge/database/receipt/phase
checks pass all 76,594 states / 129,430 edges. A first SQLite ATTACH/DETACH lock
in the read-only audit is retained; separate read-only streaming comparisons
resolve the harness issue. No reachable known-bank root remains unprocessed.
`SURFACE-CLOSURE.md` records counts, exact digests and next obligations. No new
Bend law or closed safe-family witness is claimed. The next useful work is fair
search on the actual reachable frontier and checked bag-boundary decomposition,
not repeating probes outside this selected policy's reachable set.


## Fair search of actual H=18 obligations

A separate checkpoint preserves the 216-root reuse database and selects 64
root-reachable NEEDS states, round-robin in phases 8/6/4/2/0 using per-phase
exact-key SHA-256 order. Four workers try seven then fourteen with 32m ticks per
attempt / 64m maximum per root, cache sixteen, one native thread/GPU off. The
first dispatch missed the expected output-local binary; failed evidence is
retained, and copying/hash-checking the binary fixes that pre-search harness
error. No infrastructure failure is counted as a game result.

All 35 positives at seven pass actual/compiled-Bend replay and strong endpoint
checks. Twenty-nine roots remain UNKNOWN at fourteen and are never excluded.
The continued OPEN worklist has 251 READY / 85,328 NEEDS / 29 UNKNOWN states.
Independent audit passes all 64 roots / 93 attempts, 85,608 states / 148,172
exact policy edges, source/receipt/endpoint and phase checks, and preservation
of the earlier checkpoint. `SURFACE-CLOSURE.md` records source/database hashes.
No tracked engine/proof/native code changed and no closed safe family follows.


## Checked solid bridge bank and unresolved composition

For actual unresolved `q0001-phase-8`, a canonical checked one-bag SolidBoundary18
program yields 1,353 intermediate states, 648 outside the D=2 candidate. Four
workers query all 648 once; 228 components pass actual/compiled-Bend and strong
family checks, while 420 remain uncertified producer negatives. Independent
coverage/source/receipt/phase audit passes. Two fresh target/cache epochs try a
first bag to F or 22/228 exact bridge roots; both give producer LOSE, not a
composed return or a game-loss theorem. Private membership/target controls pass
8,412 assertions including every-field same-bucket high-bit defects.

A broader replayed Boundary18 intermediate program has 1,550 complete endpoints,
including 406 hole-containing boards. Their potential values 1..23 do not exceed
the necessary seven-placement solid-return bound; no positive return follows
without separate checking. `SURFACE-CLOSURE.md` records exact evidence and the
next hole-bridge experiment, including use of the Boundary lane for intermediate
holes. The main 251-root worklist/checkpoint remains unchanged. No public Bend
law or tracked Game/native change, closed family or infinite-play claim follows.


## Endpoint-budget rule for hole bridge targets

The 406 hole-containing intermediate roots give three freshly checked one-bag
returns to F and 403 uncertified producer negatives. The Boundary union now has
231 exact bridge roots, including those holes. Its target controls pass 5,872 JS
and 592 native assertions, but naive 32m/128m searches remain UNKNOWN.

The hole roots' potentials are only 3/2/3. A separate pure ReturnBudget rule
therefore generalizes the solid cutoff to a supplied endpoint cap. After fresh
blind statement review and finite falsification, three ordinary laws establish
conditional no-false-rejection, exact strict comparison with physical potential,
and zero-cap compatibility. A legal I placement decreases potential six to two,
retains a hole and attains equality at depth one / cap two. Public scope does
not assert history/strategy existence, bag validity or new-game reachability.

Full default/native gates pass with 103 laws / 23 examples, 34 core and 50 spec
mutations, eighteen negatives and 112,183 new compiled assertions. A private
cap-three native copy preserves 21 paired small decisions and avoids placement
calls in a necessary-cut case. It completes the actual union query in 18,175,470
ticks with producer LOSE; no composed program or safe-family closure is claimed.
`RETURN-BUDGET.md` records the cap applicability boundary and remaining gates.
Game, old solid-only cutoff and canonical NativeDag are unchanged.


## Checked partial-bag hole-bridge composition

A forced remaining O reaches one of the three checked hole bridges; joining its
seven-placement component yields a 2,832-row all-order program to F. Actual and
canonical compiled Bend acceptance pass. A separate 5,040-order / 40,320-placement
replay and disk-backed census agree on 268 endpoints at duration eight; four
malformed joins reject on both checker paths. The first collector rejected missing
report counts, retained under attempt-01; the corrected full metadata passes.
`RETURN-BUDGET.md` records hashes and scope. This start is not proved reachable
from init, the actual unresolved root is not repaired, and the main worklist and
public source remain unchanged. The infinite-play goal remains open.


## Actual-root recovery: bridge growth and capped parallel search

Twenty-nine new solid intermediate inputs yield six checked F returns; 128
novel low-potential observed endpoints yield ten more. The separate bank now
has 247 exact roots (243 solid, four with holes), maximum potential three.
Actual/canonical compiled replay, full endpoint audits and target controls pass.
The enlarged first-leg queries still produce no accepting actual-root program.
Direct current-piece sharding ends with 545 UNKNOWNs / 896m ticks, not a loss
proof. A disk-backed terminal observer matches the baseline footer and retains
2,457,370 hints; these are discovery data, not an exhaustive reachability result.
Component RSS probes are about 10.3 MB; no total-pipeline cap is inferred.
`ROOT-RECOVERY.md` retains all parameters, corrected audit display metadata,
source identities, unrun gates and next phase-aware obligations. Canonical native
tests pass again. The authoritative worklist, public proofs and game stay
unchanged; the infinite-play objective remains open.


## Longer recovery and a regional strategy restriction

Fourteen-placement searches with bridge reuse remain UNKNOWN; one controller
wall timeout is retained and its process cleanup audited. Larger caches use
about 136 MB versus 10 MB without a useful observed gain, explicit target guards
show no material benefit, and the combined terminal-cutoff candidate is slower.
None is promoted. A private pure Bend five-column restriction and actual global
replay cover all 5,040 first-bag orders, but the greedy controller fails every
longer sampled run. Pressure/offset and bag-assignment controls support exploring
a compositional proof; no universal embedding law is claimed. Four local
synthesis tasks at each of two bounds remain UNKNOWN with no closed candidate.
`REGIONAL-RECOVERY.md` binds parameters, failures, missing proof bridges and
validation. Canonical native tests pass again; the main worklist and public
Game/proof sources remain unchanged. Infinite play is still open.


## Regional height budgets established in ordinary Bend

Two universal laws now prove local height <=17 and raised height+offset <=20
from the explicitly stated Nat budgets. A literal example law attains both
bounds. Fresh blind review confirms the arithmetic scope and missing Game/trace
interpretations. Finite falsification, 32 literal instances, five new mutations,
two omitted-premise controls and the full default suite pass. Totals are 105
public laws / 24 examples / 34 core and 55 spec mutations / twenty negatives.
`REGIONAL-BUDGET.md` records the argument and open refinement/closure obligations.
Game, canonical native sources and the original worklist remain unchanged.


## Disk-backed repair and the prefix-clear obstruction

A two-worker SQLite/Bend-backed local policy search repairs 10,277 moves over
22,700 initial expansions; preserved mode-one resumes add 5,582 expansions and
4,909 repairs. All remain UNKNOWN. A source/structural audit preserves all
checkpoint hashes. Inspection then identifies the likely floor-hole obstruction
in the prefix-only model. Finite actual-merge controls preserve a marked `10`
column, while ordinary Bend literal checks show a legal non-prefix repair and
a reachable init-first-bag trace whose first clear is row one. The universal
barrier proof remains open. `REGIONAL-POLICY-SEARCH.md` retains exact scopes,
failures and the decision to resolve this obstruction before further restricted
search. The numeric bounds are established at `79f400ee`; full survival is not.


## Actual merge floor barrier established

Two universal ordinary Bend laws now prove that live actual pre-clear merge
preserves low column bits `10`, and that such a barrier forces a prefix full-row
mask to zero. Frozen blind review matches the exact scopes; complete plays can
still remove the cover by non-prefix clears. Pre-proof controls cover 235,200
actual merges and 10,000 raw masks, with 9,772 prefix-premise hits. Four
supplemental literal laws check inhabited and boundary cases. Four new spec
mutations and two stronger-claim negatives are rejected; an initial mutant-name
error and scalar constructor diagnostic remain retained. Full `make test` passes:
107 public / 24 example laws, 34 core / 59 spec mutants and 22 negatives.
`FLOOR-BARRIER.md` records proof dependencies, evidence and limits. Further
prefix-only controller searches are rejected as a direction; full restricted-
history impossibility and a replacement closed online strategy remain open.
Game, native sources and existing worklist are unchanged; optional kernel,
external-skill, GPU and root merge gates remain unrun.


## Full-game pressure probes accepted

A private Boundary(17) endpoint experiment adds physical half-board cell/deficit
caps 40/48 while retaining every canonical draw, placement and row clear. Only
private Return.bend differs; all public Game/native/checker sources are unchanged.
Two concurrent fresh-cache seven-placement tasks from init and q1 produce
programs with 5,514/4,386 rows. Canonical compiled Bend acceptance, full actual
replay and an independent pressure audit of every terminal pass. They include
632/637 non-prefix clear edges. Disk extraction/census gives 1,943/1,550 distinct
endpoints; a SQLite recurrence counts all 5,040 next-bag paths in each program.
q1 is absent from the new initial frontier, so the two programs do not compose
into a complete two-bag entry. The new endpoint family is not known safe.
`FULL-PRESSURE.md` records exact inputs, caps, controls, failures and missing
closure. Its 16,399 predicate assertions pass; the original checkpoint hash
is unchanged. Initial pressure endpoints have no complete continuation result.
The earlier full root suite remains applicable after this docs-only follow-up;
no new optional kernel/native/GPU/root merge gate is claimed.


## Audited reachable pressure queue and preserved retries

A fresh bounded disk queue imports only the checked empty-board seed. Forty
phase-rotating four-worker queries at eight million ticks accept seventeen
continuations; twenty-three remain resource UNKNOWN. Ten preserved same-target
64m retries find four more after correcting a relocated replay-wrapper import;
saved producer outputs are reused, not searched again. Six retries exhaust
64m. The final separately preserved checkpoint has 22 READY / 14,522 NEEDS /
19 UNKNOWN, 14,626 exact edges and all five cell phases. Independent reconstruction
and fresh actual-game pressure replay of every READY component pass. Relevant
controls reject pressure-invalid terminals and omitted edges/states despite
updated hashes/counts. The first alias/import failures remain retained; none
counts as a game result. Only four original initial endpoints are continued;
no complete initial two-bag or closed-family result follows. All remaining
queried UNKNOWN roots are near the pressure caps, motivating parent-policy
repair rather than budget increases alone. `PRESSURE-WORKLIST.md` binds sources,
checkpoints, validation and open claims. The native integration suite passes
again; public proof/runtime sources and the original worklist are unchanged.


## Checked lower-pressure parent replacements

A fresh private deficit20/height8 target yields a checked empty entry and three
parent repairs within 8m ticks; a fourth repair succeeds at 64m after 8m UNKNOWN.
Only private Return.bend differs from public source. The original seed is kept
for comparison; four exact first-bag parent programs are replaced. Their maximum
endpoint heights fall from 11..14 to eight, with half-deficits at most twenty.
Canonical compiled Bend, fresh strict/admission actual replay and complete
censuses pass. Recomputed unchanged-family admission yields five READY / 5,411
NEEDS states and 5,423 exact edges. Nineteen historical UNKNOWN roots are detached
from this partial policy graph, with zero exclusions and unchanged old snapshots.
Independent reconstruction/replay and updated-digest edge/state rejection controls
pass, as do 16,407 target controls and a canonical-valid/pressure-invalid witness.
The smaller represented frontier also reflects unexpanded replacement branches;
no total-cost improvement or closure follows. `PARENT-REPAIR.md` records identities,
controls, preserved UNKNOWN and missing full-entry/closure claims. Public source
and existing passing ordinary/native gates remain applicable; optional gates
remain unrun.


## Uniform endpoint search and two ordering-assisted returns

The tighter entry now seeds a fresh height8/deficit20 candidate with three
replayed admitted repairs. Forty four-worker phase-fair queries at depth7/16m
accept twenty-five new programs; fifteen remain UNKNOWN. One bounded depth14/64m
retry per phase also exhausts its budget. A private NativeSearch scoring change,
with the exact same target and depth7/16m budget, solves two of those five roots;
three stay UNKNOWN. Its checked empty control is retained but does not replace
the selected entry. Only the two new continuations are imported into a preserved
copy. The merged checkpoint has 31 READY / 25,968 NEEDS / 13 UNKNOWN and 26,313
exact edges. Independent exact state/edge reconstruction and fresh actual-game
pressure replay pass for every READY program. Semantic controls reject omitted
edges/states and forged CLOSED labels despite updated digests/counts. All five
phases are represented, but only four initial endpoints have continuations and
closure remains missing. Native integration passes again; `UNIFORM-PRESSURE.md`
records the exact scoring formulas, resource limits, unaccepted outcomes and
source/checkpoint identities. Public game/proof/native sources and every old
checkpoint are unchanged; no new kernel or infinite-play verdict is claimed.


## Universal normalized occupancy bound

`normalized_occupancy_capacity` now proves that every raw normalized ten-column
board of actual maximum height at most h contains at most 9*h cells, including
overflow rows through bit31. A proof-only word/list induction is connected to
actual Game.full_rows, the optimized height and structural cell count. One
literal law attains 72/180 at height8/20 without a reachability claim. Fresh
blind review matches; 5,632 raw / 5,565 normalized controls and 704 constructed
row patterns find no counterexample. Root/standalone checks and full make test
pass with unchanged limits: 108 public / 25 examples / 34 core and 62 spec
mutants / 24 negatives. Native integration passes again. Development diagnostics
and corrected mutant preflight remain retained. NORMALIZED-CAPACITY.md records
claims, proof dependencies, necessary line-budget consequences and limits. No
runtime, strategy, kernel verdict or infinite-play claim follows.


## Three further checked continuations; clear-first probes exhausted

`CONTINUATION-FOLLOWUP.md` records three new same-budget alternate-order returns
and a preserved copied checkpoint: 34 READY / 30,174 NEEDS / 10 UNKNOWN, 30,552
exact edges, zero exclusions. Fresh independent actual-game replay, exact state/
edge reconstruction, provenance checks and updated-digest rejection controls
pass. Only four of 1,943 initial endpoints are continued. Clear-first probes
solve none of ten remaining queried roots at depth7/16m; their checked empty
control is not installed. Three rows in earlier UNKNOWN emissions are unverified
bridge leads only. No UNKNOWN becomes a negative game fact. The capacity
increment's full ordinary/native gates pass; optional/kernel/root merge gates
remain unrun. Complete continuation coverage, safe-family closure and infinite
play remain open; public runtime and all older checkpoints are unchanged.


## Extracted bridges, composition controls and three larger-work returns

`BRIDGE-RETURNS.md` records three independently replayed seven-placement bridge
programs extracted from partial emissions; original root requests remain UNKNOWN.
A private exact-union target and concrete splice controls are validated, including
three eight-placement bridge cases and one direct one-step case. Four altered
certificates are rejected with updated table digests. Three larger-work root
returns use no bridges but pass canonical Bend and original strict endpoint
checks. A preserved copied checkpoint now has 37 READY / 33,693 NEEDS / seven
UNKNOWN, 34,181 exact edges and zero exclusions. Independent complete graph
reconstruction/replay and updated-digest edge/state/CLOSED rejection controls
pass. Only four of 1,943 entry endpoints have continuations. A finite four-worker
producer workload samples about 221 MiB simultaneous combined RSS; checking/
census peaks and hard memory bounds remain unestablished. Structural-equality
timeouts, all exhausted probes and setup/control diagnostics are retained.
Canonical native integration passes again; public proof/Game sources and the
108-law ordinary suite are unchanged. Optional/kernel/root merge gates remain
unrun; complete continuation coverage, closure and infinite play remain open.


## Local response repair retains prior roots and checks seven new continuations

`LOCAL-POLICY-REPAIR.md` records six checked local policy replacements: nine
response edits replace seven exact endpoints without changing parent endpoint
counts or losing known continuation children. Independent paired enumeration
changes only thirty affected component bag orders among 30,240. All seven new
endpoints have checked continuations (five at 16m, two after preserved UNKNOWNs
and separate 64m retries). Six larger full-parent alternatives are retained but
not selected. The fresh checkpoint has 44 READY / 43,794 NEEDS, 44,319 exact edges,
all 37 previous READY roots and zero exclusions. Old UNKNOWN keys are detached
by actual policy changes, never classified losing or filtered at admission.
Fresh independent all-order replay of all 44 components (221,760 order cases),
exact census/edge/state reconstruction and init reachability pass. A fresh
canonical-valid stale policy fails the stronger repair claim; updated-digest
edge/state/CLOSED controls reject too. Native integration passes again; public
proof/Game sources and the 108-law ordinary suite are unchanged. Optional/kernel/
root merge gates remain unrun. Only four of 1,943 initial endpoints are continued;
zero current UNKNOWN labels does not resolve the unexpanded frontier. Full entry,
policy closure, hard pipeline memory bounds and infinite play remain open.


## Complete finite two-bag entry into the current endpoint contract

`STRICT-TWO-BAG-ENTRY.md` records a separate checked initial policy covering all
25,401,600 ordered bag pairs into the height8/half-deficit20 family. The converted
height3 first entry reaches 1,638 exact roots; 1,507 old continuations are actually
converted/replayed and 131 fresh strict searches all succeed at 16m. Canonical
pure Bend accepts every component and the initial entry against the explicit
Atlas of selected starts. Independent all-order component enumeration, exact
root matching and complete SQLite state/edge reconstruction pass. The frontier
has 879,134 phase-six states and 1,653,601 exact edges, with zero missing
continuations. Four converter, four composition and two Atlas controls reject.
Two private subset-target entry searches remain UNKNOWN at 64m; metadata-loader
and premature-audit diagnostics are retained. Native integration passes again;
public proof/Game sources and the 108-law ordinary suite are unchanged. Optional/
kernel/root merge gates remain unrun. The prior 44-program worklist is unchanged
and has no READY root in this new second frontier. Complete finite entry now
meets this contract under the new policy; closed-family safety, subsequent phase
coverage, hard pipeline memory bounds and infinite play remain open.


## Exact auxiliary boundary codec

`BOUNDARY-KEY.md` records six ordinary Bend laws for exhausted height-eight
complete states: exact low bits and fixed column order, both round trips, decoded
range and exact accepting/rejecting pack interface. The logical payload is eighty
bits; a host wire adapter uses ten bytes, with no Bend heap-size claim. A fresh
blind statement reading matched before proof construction. Pre-proof scalar,
state/key and three well-typed mutant controls pass; ten new gate mutations and
two missing-premise negatives reject. Full default/native gates pass: 114 public
/ 25 example laws / 34 core and 72 spec mutants / 26 negatives. Four-worker
compiled wire replay checks all 879,134 frontier states and 1,638 program roots
in 5.18 observed seconds. Source, log and receipt hashes are retained in
`artifacts/boundary-key/proof-delivery.json`; helper drafts, wrong-directory
unfilled-root check and the unselected whole-file-hash exporter are retained.
The selected exporter streams rows and one-MiB hash chunks. This domain permits
raw full rows and rejects actual init's bag127; it is not game admission or safe
family membership. Game, native producers and existing 44-byte production
formats/checkpoints are unchanged. Root/scoped guides and native documentation
were reviewed and need no workflow edit for this auxiliary codec. Optional
kernel/external/root merge gates remain unrun. Closed-family safety, subsequent
phase coverage, hard whole-pipeline memory bounds and infinite play remain open.


## Audited compact copy of the complete two-bag frontier

After codec commit `191f148a`, `BOUNDARY-KEY.md` records a separate ten-byte-key
SQLite copy of all 879,134 states, 1,638 programs and 1,653,601 exact edges.
Every state/program row is tied to the compiled codec wire records. Independent
SQL inverse comparison in both directions preserves all rows and scalar fields;
key widths, database integrity, weights/durations and endpoint joins pass. Four
semantic overlay controls reject missing edge/state, wrong weight and swapped
columns. The copy is 152,580,096 bytes versus 463,589,376 (67.09% smaller).
Construction/audit take 21.79/29.19 observed seconds with 45.70/66.56 MiB process
peak RSS; eight-MiB connection caches, streaming hashes and file-backed temporary
SQL storage are used. Each artifact command has a 180-wall-second cap, separate
from unchanged ordinary proof limits. `artifacts/boundary-key/compact-delivery.json`
binds source/copy, scripts, logs and receipts. Original source hash and all
production formats/checkpoints remain unchanged. This documentation/artifact-only
follow-up retains the passing 114-law ordinary and native gates at `191f148a`;
optional/kernel/root merge gates remain unrun. README, strict entry and codec
docs are updated; RULES and root/scoped/native guides need no further interface
or workflow change. No game speedup, new continuation, safe-family closure or
hard whole-pipeline memory bound follows. Infinite play remains open.


## First checked continuations from the complete compact frontier

`COMPACT-CLOSURE.md` records forty exact old-root hints rechecked against the
current strict endpoint target and thirty-nine new native positives. Forty fresh
roots span all five recorded cell counts, with incoming-incidence and high-deficit
selection; 38 accept at 16m and one more after a preserved UNKNOWN/64m retry. One
root remains UNKNOWN at both budgets. All 79 positives pass fresh canonical
compiled Bend, strict actual replay, complete disk census and independent all-5040
order enumeration (398,160 component cases). All 80,949 endpoint records also
pass compiled codec wire checks. The separate compact worklist retains every
879,134-state source-frontier row and adds 63,213 third-boundary states: 942,347
total, 79 READY / 942,267 NEEDS / one UNKNOWN, with zero exclusions. Independent
reconstruction checks exact initial/new state unions, every edge/program, statuses,
provenance and every original query attempt in both SQL set directions. Three
semantic SQL controls and two exact-root report controls reject; a compiled
raw-state control distinguishes boundary/codec acceptance from half-target
rejection. Its mistaken rank-zero draft is retained and corrected to a positive
incoming rank, without changing checker contracts. Fresh four-worker pipelines
observe 316.70 MiB maximum sampled summed process RSS; this is not a hard bound.
Native integration passes again; public Game/proof/native sources and the passing
114-law ordinary suite at `191f148a` remain unchanged. Optional kernel/external/
GPU/root merge gates remain unrun. `artifacts/compact-closure/manifest.json` binds
all new scripts, data, parameters, attempts, controls, logs and receipts. README,
strict-entry, boundary-key and native research docs are updated; RULES and root/
scoped guides need no interface/workflow change. This is an open partial
continuation worklist, not complete third-bag coverage or a safe-family certificate.
All later phases, full closure and infinite play remain open.


## Next-phase continuations and conditional hard-root responses

The follow-up in `COMPACT-CLOSURE.md` rechecks 31 exact old-root hints in cell
phase four. All pass current strict-target canonical compiled Bend, actual replay,
complete census and independent all-5,040-order enumeration (156,240 cases). The
new checkpoint preserves every prior state/edge/attempt, promotes exactly 31
pending roots and adds 20,219 edges / 13,102 phase-two endpoint states. It has
955,449 states: 110 READY / 955,338 NEEDS / one UNKNOWN, with zero exclusions.
Compiled codec checks cover every new complete endpoint record. Independent
incremental reconstruction, query-budget/provenance checks and semantic omitted-
state/edge/unsupported-READY controls pass. Its first SQL audit grouped UNION
outside the intended EXCEPT set; preserved source/log show the diagnostic. Both
sets are parenthesized before the complete successful rerun; data/claims stay
unchanged. Native integration passes again.

The hard root's 319 outer fair-placement queries use 253,388,415 native ticks:
I/S/T/L supply emitted, canonical-Bend/strict/census/720-order-checked conditional
children (2,880 cases); O/Z/J remain UNKNOWN at 64m each. Three separate thirteen-
placement best-candidate probes also exhaust 64m each. Four partial-bag tasks
retain exact eleven-word keys, stay separate from boundary READY nodes, and do
not settle the root. Actual draw/play origin checks reject a wrong-piece child;
an omitted-J enumerator mutant fails exact coverage. All historical UNKNOWNs
remain intact. The particular root is traced to one final Z response in four
initial bag pairs; sixteen target-valid alternative move codes represent eight
states, but no replacement policy is yet emitted/checked. Other pending states
remain unqueried; this is not a bound on all missing continuations.

`artifacts/compact-closure-followup/manifest.json` binds all exact inputs, source/
checkpoint identities, parameters, programs, partial tasks, queries, controls,
diagnostics and audits. Build/audit process peaks are 53.36/83.41 MiB, with no
new aggregate/hard pipeline memory bound or game speedup claim. README, compact-
closure, native research and strict-entry docs are updated; BoundaryKey, RULES
and root/scoped guides need no interface/workflow changes. Public Game/proof/
native sources and the 114-law ordinary suite at `191f148a` remain unchanged;
optional kernel/external/GPU/root merge gates remain unrun. Required next work
is checked incoming-policy repair or further reachable continuations across the
remaining phases. Full closed-family safety and infinite play remain open.


## Checked incoming-policy repair preserves complete finite entry

`ENTRY-REPAIR.md` records an append-only O-then-Z response repair of the one
second-bag parent reaching the current queried UNKNOWN. Eight last-Z alternatives
all remain UNKNOWN at 16m; 32 of 84 new two-response endpoint candidates receive
fresh 16m queries, six accept and 26 exhaust. All positives pass canonical compiled
Bend, strict actual replay, complete census and independent all-order checks.
Selection prefers an already represented parent endpoint. The chosen continuation
has 1,305 endpoints, with 1,296 new successor states; unselected/exhausted evidence
is retained. The repaired parent appends eight rows to 4,624 unchanged original
rows. Independent paired all-5,040-order replay changes exactly IJTLSOZ/JITLSOZ
(four weighted initial pairs), preserves every other move sequence and all three
READY children, and removes only the old queried endpoint from its endpoint set.

Fresh canonical Bend initial Atlas acceptance and removed-target/wrong-bag
controls pass, with three concurrent sixty-wall-second runtime caps. Independent
full reconstruction rebinds all 1,638 component source/receipt/census identities
and exact endpoint sets, reuses unchanged replay evidence for 1,637 components,
and checks the entire entry union in both SQL directions. All 25,401,600 ordered
bag pairs remain covered; the separate frontier now has 879,133 states / 1,653,600
edges. Every continuation start and actual init remain unchanged. The new worklist
retains all 110 old programs/attempts, adds the chosen continuation and has 956,744
states: 111 READY / 956,633 NEEDS / zero current UNKNOWN labels, with 102,473 edges.
The old UNKNOWN is detached only by the actual policy change, not proved losing
or filtered at admission; its historical attempts and partial programs remain.
Disk reachability from the new complete entry covers every represented state.
Zero UNKNOWN labels does not establish closure, and the old root stays unresolved.

A freshly canonical/strict-valid stale parent fails the stronger repair comparison;
omitted-state/edge/unsupported-closed controls reject too. Every new endpoint
passes compiled codec wire reconstruction. A first Atlas runner stops before
checks because select.py shadows Python's standard module; source/log are retained,
the helper is renamed choose-candidate.py, selection bytes remain unchanged and
the subsequent cases pass. Native integration passes again. Construction/audit
process peaks are 58.81/107.44 MiB; no aggregate/hard pipeline bound or speedup is
claimed. `artifacts/compact-entry-repair/manifest.json` binds all exact sources,
queries, selections, databases, receipts, controls, diagnostics and audits.
README, entry/closure/native research docs and this ledger are updated; root/
scoped guides, RULES and BoundaryKey interfaces need no workflow change. Public
Game/proof/native sources, pin and the 114-law ordinary suite at `191f148a` remain
unchanged. Optional kernel/external/GPU/root merge gates remain unrun. Later
phases, all pending continuations, certified non-losing closure and infinite play
remain open.

The final audit additionally rebinds all 111 selected macro-program witnesses,
matches their exact endpoint/edge unions and derives the entire state union from
their censuses, beyond the prior-database preservation checks. The stronger final
host audit takes 65.96 seconds; this is distinct from per-component subprocess
caps and the unchanged ordinary proof gate. Earlier successful audit source/log
are retained, and the delivery manifest binds the final stronger result.


## Frozen-bank propagation through all bag phases, with exact closure analysis

`BANK-CLOSURE.md` records a frozen 1,910-root / 1,975-hint catalog from accepted
metadata and eleven earlier checkpoints. Four validators add 588 exact reachable
programs, each freshly canonical-Bend/strict/all-order/census checked. Three
waves install 35 phase-two, 27 phase-zero and 526 phase-eight roots, completing
representation of every cell phase alongside the earlier 111 programs. The new
component replays cover 2,963,520 order cases. Iteration reaches a fixed point
only for this frozen catalog: independent audit finds no matching pending root,
not game-policy closure. The repaired complete two-bag entry stays unchanged.

The separate checkpoint has 985,424 states: 699 READY / 984,725 NEEDS, 614,635
exact edges, zero admission exclusions and every prior state/program/attempt.
Independent full reconstruction rebinds all 699 source/receipt/census identities,
reconstructs wave-by-wave promotions, complete state/edge unions, actual phase/
geometry statistics and root reachability from the fixed entry in six rounds.
All 512,750 new root/endpoint frames pass compiled codec checks and exact
source-to-wire binding. Omitted-state/edge/unsupported-closed controls reject.
Native integration passes again.

SQL greatest-fixed-point and independent Python reverse propagation agree that
the largest closed subset for these selected macro-program choices is empty.
Every one of the 699 roots has an exact immediate NEEDS endpoint witness; all
witnesses are independently checked against actual censuses. SCC analysis finds
a 627-root cycle among 73 components, but its uncovered exits prevent universal
closure. Both graph implementations pass abstract positive closed-region and
cycle-with-exit controls. Analysis only changes temporary tables; no game state
is labelled losing or excluded, and other choices/strategies remain open.

Fresh reuse takes 99.18 observed seconds, compiled wire checks 3.44 and final
independent audit 46.81 seconds / 116.70 MiB process peak RSS. No new aggregate/
hard pipeline memory bound or controlled speedup is claimed. Configured limits
are preserved and no stop is hit. Earlier pre-wire/full-audit and pre-SQL-fixture
graph-analysis source/logs are retained beside the final stronger checks. Exact
inputs, receipts, settings, witnesses, controls and resources are bound by
`artifacts/compact-bank-closure/manifest.json`. README, entry-repair and native
research docs are updated; root/scoped guides, RULES and BoundaryKey interfaces
need no workflow edit. Public Game/proof/native sources, toolchain and the 114-law
ordinary suite at `191f148a` remain unchanged. Optional kernel/external/GPU/root
merge gates remain unrun. New continuations, different response choices or reuse
beyond this root-only catalog are required; the observed cycle does not establish
infinite play. Safe-family closure and all pending states remain open.


## Fixed exact target: conditional returns and checked suffix obstructions

`EXACT-TARGET.md` freezes the 699 complete READY roots as an exact candidate
return target. Private pure Bend bucket lookup compares every state word; all
22,368 membership differential cases pass, as do an actual native one-piece
return, canonical explicit Atlas acceptance, endpoint/bag controls and matching
disk census. The private native entry typechecks under the unchanged proof
limits. Sixteen independent depth-seven queries, four workers / sixteen million
ticks each, all exhaust at UNKNOWN: 256 million ticks / 66,951,493 transitions,
10.84 observed seconds, no full-bag exact-target witness and no exclusions.

After each original policy's fixed O,I,S,Z prefix, a separate exact three-piece
host search produces two conditional positive DAGs and fourteen counter-DAGs.
Both ten-row positives pass canonical compiled Bend explicit Atlas acceptance,
independent all-row/all-six-order replay and matching disk census. The negative
checker independently replays every player response under its selected legal
environment draws: 565,071 rows / 666,960 move cases. Valid-leaf, omitted-response,
forged-bag and false-refutation-of-winning-control checks pass. The negatives
only rule out changing the final three placements after those particular fixed
prefixes into this target; earlier choices and other targets remain open.

Appending each checked suffix and four ancestor clones yields two complete
one-bag alternatives, preserving all original rows byte-for-byte. Fresh
canonical Bend, strict pressure, actual all-row replay, census and independent
all-order checks accept both. Paired replay covers 10,080 cases; only seven
O,I,S,Z-prefixed orders change, one already supported. Supported-order counts
rise 140→144 and 2,434→2,436, but uncovered endpoint sets stay exactly 317 and
655. These are checked alternatives, not installed production choices or closed
programs; a better fraction of orders supplies no universal survival guarantee.

The final audit rebinds receipts/target/program/census bytes and the unchanged
699-program checkpoint and repaired complete two-bag entry. Native integration
passes again. The maximum observed timed-command RSS is 148.08 MiB, not aggregate
four-worker memory or a hard bound. The stopped membership-parser test and first
boolean-only suffix run are retained alongside corrected/final evidence. The
488-file manifest is `artifacts/compact-exact-return/manifest.json`, SHA-256
`8c69de0f3fa2588b82270c868b6e45a95f5ad3d76e168aab3d80d37ce7192c18`.

README, BANK-CLOSURE, NATIVE-RETURN and obligations are updated. Root/scoped
guides, ENTRY-REPAIR, RULES and BoundaryKey interfaces need no edit because the
workflow, entry, public contracts and codec are unchanged. Public Game/proof/
native sources and toolchain remain unchanged; the 114-law ordinary gate at
`191f148a` still applies. Optional kernel/external/GPU/root merge gates are
unrun. Further partial-state repairs or earlier response changes must eliminate
all uncovered outcomes; safe-family closure and infinite play remain open.


## Earlier responses and streamed exact-target counterstrategies

`EARLIER-RETURN.md` searches earlier choices into the unchanged exact 699-root
target. A thirty-row conditional online program from empty after its original
O,I,S responses returns for all 24 remaining Z/T/L/J orders to eight exact
target states. Independent prefix replay, canonical compiled pure Bend explicit
Atlas, all-row/all-order actual replay, target-removal/bag controls and matching
disk census pass for two producer variants. This extends the prior three-piece
conditional result, without supplying a complete one-bag or closed-family proof.

Sixteen complete streamed counterstrategies are independently accepted: fifteen
for four placements after selected original O,I,S prefixes, and one for five
placements after empty's original O/I responses. The latter starts with columns
`[0,0,0,0,1,1,1,1,3,3]`, mask 124, and adversarial Z. It requires changing at
least one earlier O/I response if this exact target is retained, not exclusion
of the boundary root or any game-loss claim. All forty player responses are
covered at each chosen legal draw. The 345,027-row five-piece certificate is
73,145,724 bytes; its exact identity and root/prefix are recorded in the new doc.

The producer streams 212-byte records, retaining at most 32,768 memo entries and
65,536 positive nodes; each query has sixteen million transition calls, one
million counter records and sixty wall seconds. Four checker workers cover all
647,667 accepted records / 25,906,680 actual move cases in 88 complete disjoint
ranges, with at most 4,096 child headers per worker. Valid-row, false-marker,
forged-bag, omitted-response and false-refutation-of-winning-control checks pass.
Negative results are host exhaustive certificates, not new Bend proof terms.

Four unrestricted seven-placement searches use these checked partial-state
hints. All remain UNKNOWN. An initial terminal-memo version reaches 2.29 GiB
timed-command RSS and is retained as rejected evidence. Interior-only memoization
repeats the same four starts / sixteen-million-transition budgets at a maximum
179.05 MiB command RSS; all four remain UNKNOWN after 64 million calls. Counter
replay's observed maximum is 93.33 MiB. These are individual observations, not
aggregate/hard memory bounds or a controlled throughput comparison. Earlier
unhinted/fixed-prefix attempts and the unresolved partial counter stream remain
preserved; incomplete streams are not accepted global counterstrategies.

Final audit rebinds every accepted counter range to exact bytes and complete
coverage, both positive variants, hints and unchanged production database/entry.
Native integration passes again. The 515-file manifest is
`artifacts/compact-earlier-return/manifest.json`, SHA-256
`f1f8b5262dd9bb5eaececa83be9c3e847d879dc434ca6e69ea513ff4cf3b6708`.
README, EXACT-TARGET, NATIVE-RETURN and obligations are updated. Root/scoped
guides, RULES, BoundaryKey, ENTRY-REPAIR and kernel PERFORMANCE need no edit:
workflow, public contracts, codec, entry and Game kernel are unchanged. No new
public law is added. The passing 114-law ordinary suite at `191f148a` still
applies; ordinary proof limits are unchanged. Optional kernel/external/GPU/root
merge gates remain unrun. The selected worklist remains 699 READY / 984,725
NEEDS and the complete 25,401,600-pair initial entry is intact. Earlier-response
search, complete safe-family closure and infinite play remain open.


## Reused row facts resolve every I response after the opening O

`COUNTER-BANK.md` independently checks all 399,912 completed rows from the prior
unfinished stream: 15,996,480 actual move cases. Only conditional row facts are
accepted; the original query/root remains UNKNOWN. Exact deduplication selects
11,813 rank-two-or-higher facts, retaining all eleven state words and rank.
No partial-bag state is narrowed through the exhausted-board codec.

Fresh actual replay enumerates all forty I move codes after empty's O at
R0/column 8: seventeen distinct played successors (34 codes) and six invalid
codes. Four workers search each successor online for all five remaining draws.
The accepted row prefix is copied with unchanged IDs, enabling exact reuse;
each query retains finite memo/positive/counter/transition/time bounds. All
seventeen producer negatives receive independent actual forced-prefix replay,
direct inherited-byte comparison and complete appended-row replay. No producer
verdict is treated as acceptance.

The seventeen complete five-placement counterstrategies pass. Fresh replay
covers 5,454,470 appended records / 218,178,800 move cases in 681 disjoint ranges,
98.91 observed seconds. Inherited-row reuse avoids replaying the same accepted
prefix seventeen more times. Preparation controls reject rehashed changed
inherited bytes, a wrong actual I response and promotion of an unfinished root.
A final actual I-draw check covers every move and composes the seventeen roots
into a six-placement counterstrategy after the opening O. It independently
matches that parent reached from actual init/full bag and empty/exhausted bag.
Missing-successor, wrong-rank and wrong-opening-position controls reject.

This proves only that an online one-bag return policy into the fixed 699-state
target must avoid that O response when O is first. It does not classify empty
losing, refute other openings or larger targets, or establish infinite play.
The negatives are host computational certificates, not new Bend proof terms.
Two unrestricted seven-piece retries, with 12,100 exact negative facts and two
scoring orders, stay UNKNOWN at sixteen million transition calls each. Scoring
reversal does not reflect states, piece identities or the target.

The largest timed-command RSS is 214.34 MiB; appended-row replay reaches 96.44
MiB. These are individual observations, not aggregate/hard bounds or controlled
throughput evidence. Raw branch counter files total 2,597,630,488 bytes, including
seventeen copies of the same 84,781,344-byte prefix. The 1,156,347,640 new bytes
and substantial physical storage cost are retained explicitly. The composed
parent references components and does not concatenate another giant table.

Final audit rebinds every range, prefix, root, bank fact and parent response;
production database and complete two-bag entry retain exact digests. Native
integration passes again. The 1,654-file manifest is
`artifacts/compact-counter-bank/manifest.json`, SHA-256
`179e4c4298113f2d0ef5a23fa19c7e98578c9acc60100e90c9572c4afd9fb76a`.
README, EARLIER-RETURN, NATIVE-RETURN and obligations are updated. Root/scoped
guides, RULES, BoundaryKey, kernel PERFORMANCE, BANK-CLOSURE, EXACT-TARGET and
ENTRY-REPAIR need no edit: workflow, public contracts, target, entry, worklist
and Game kernel are unchanged. The passing 114-law ordinary suite at `191f148a`
still applies, with unchanged limits. Optional kernel/external/GPU gates and root
Cargo/merge checks remain unrun. Further earlier-response/target discovery,
certified complete closure and infinite play remain open.


## Shared counter layout and independently checked left-edge opening

`SHARED-COUNTER.md` stores a branch's new 212-byte records separately from the
accepted prefix while preserving logical IDs and complete state/rank keys.
Preparation binds both physical files, their namespace and the exact root;
replay resolves older references across either file. No board/bag bit packing,
reflection quotient, Game rule or public API changes. A valid imported-reference
control passes; self-reference, missing response, false winning-refutation,
wrong opening, unfinished-root and wrong-prefix-identity controls reject.

Four workers search all seventeen distinct I successors after O at R0/column
0. All seventeen complete five-placement counters pass independent actual
prefix/root binding and every-new-row replay: 5,858,506 records / 234,340,240
move cases in 731 complete ranges. Search takes 125.80 observed seconds and
replay 127.27; these are not controlled performance comparisons. There are no
production imported-fact hits or prefix references in this left-edge batch.
The valid prefix-reference fixture separately exercises the shared reader.

Actual I-draw composition covers all forty responses, and actual init/full bag
and empty/exhausted bag reach the same parent. Missing-component/rank/position
controls reject. Together with the separately checked column-8 result, both
tested edge O responses cannot guarantee a one-bag return to this fixed target.
Middle placements, larger targets, later returns and infinite play remain open;
these are host computational negatives, not new Bend proof terms or game-loss
classifications. Two unrestricted seven-placement retries use 12,101 exact
facts and remain UNKNOWN; the flat retry uses both opening facts.

Append files total 1,242,003,272 bytes. Counting the shared prefix once gives
1,326,784,616 bytes versus 2,683,286,120 for the same new records with seventeen
prefix copies: 1,356,501,504 bytes saved. Historical files are preserved.
Maximum timed-command RSS is 243.02 MiB; replay reaches 99.17 MiB. Neither is
an aggregate or hard bound. A first syntax-aborted launch and source/logs are
retained; corrected syntax, reader controls, final audit and native integration
pass. The earlier audit is retained beside the final audit that additionally
rebinds the prior edge fact and target namespace.

The 1,726-file manifest is `artifacts/compact-shared-counter/manifest.json`,
SHA-256 `733d81a3d2fc86bf54090cb4da072a1b307d85c90fa1461fd1e8685ff50867dc`.
README, COUNTER-BANK, NATIVE-RETURN and obligations are updated. Root/scoped
guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier entry/closure docs
need no edit: public contracts, codec, kernel, target, entry and selected
worklist are unchanged. The passing 114-law ordinary suite at `191f148a` still
applies with unchanged limits. Optional kernel/external/GPU gates, root Cargo/
merge checks, formal Rust correspondence and decoder/backend proofs remain
open. Complete safe-family closure and infinite play remain unproved.

## Complete first-bag obstruction and lossless streamed certificates

`FIRST-BAG-OBSTRUCTION.md` completes all seven middle O openings. Each has
seventeen distinct I successor tasks; all 119 rank-five counterstrategies pass
fresh actual-prefix/root and complete row replay. Four workers check 41,010,958
new records / 1,640,438,320 move cases in 5,120 ranges. Seven actual I-parent
checks and the actual first-O check compose all nine positions: 36 played
rotation aliases and four invalid codes. Missing/rank/position/target controls
reject. Both actual init/full bag and empty/exhausted bag are checked.

The resulting host certificate refutes guaranteed first-bag entry into the
exact 699-state target from empty. For any online policy, O,I can be completed
legally to lose or end outside that target. The remaining environment draws
can depend on placements. This is not a game-loss, longer-horizon or infinite-
play impossibility theorem and supplies no new Bend proof term/kernel verdict.
The target, worklist and complete two-bag entry remain unchanged.

The source batch takes 743.10 observed seconds, with 117 complete reports and
two UNKNOWN timeouts. The two completed emitted roots are separately recovered
as untrusted candidates and accepted only after full replay. Original UNKNOWN
records remain intact. The first validation attempt times out in component-86
checksum preparation before semantic replay; it is preserved. The corrected
Python streaming checksum controller and unchanged semantic range reader pass
all 119 components in 582.71 seconds. Ordinary proof limits remain ten CPU /
sixty wall seconds; producer/component limits are unchanged.

All 8,694,323,096 raw suffix bytes are retained losslessly in 481,185,519 bytes
of gzip archives. Twenty temporary archives are restored exactly before replay;
final archival takes 91.88 seconds, and another exact-path materialization
control passes. Final audit independently decompresses every archive and
rebinds all semantic ranges, complete roots/openings and unchanged database
identities. It passes in 15.05 observed seconds. Maximum observed individual
producer RSS is 268.84 MiB; replay reaches 99.30 MiB, without a pipeline/hard
memory-bound claim. This is storage accounting, not controlled throughput data.

README, COUNTER-BANK, SHARED-COUNTER, NATIVE-RETURN and obligations are updated.
Root/scoped guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier entry/
closure docs need no change. Game/public proof/native sources and pins are
unchanged from `81509237`; fresh native integration passes. Prior 114-law
ordinary evidence at `191f148a` applies to unchanged sources, without a rerun.
Optional kernel/external/GPU gates, root Cargo/merge checks, formal Rust
correspondence and decoder/backend proofs remain open. Future discovery needs
a changed target or entry horizon, fresh negative-fact namespaces and complete
safe-family closure plus guaranteed entry. Infinite play remains unproved.

The 11,448-file manifest is `artifacts/compact-middle-counter/manifest.json`,
SHA-256 `bddf1ac80ef92b8ad30ff1b6172e233e20a68bc6337bc3fd2d3979ed3408738f`.

## Attainable entry-root union and exact recorded-policy exits

`ENTRY-ROOT-UNION.md` checks the union of all 1,638 initial continuation starts
and the 699 later READY roots: 482 overlap, giving 1,855 exact exhausted-bag
states. Unlike the smaller target, this union has fresh actual all-row entry
replay and canonical compiled Bend Atlas acceptance from actual init for all
5,040 first-bag orders. Removing a reached target or changing its bag rejects;
three runtime workers finish in 44.12 observed seconds under unchanged
sixty-wall component caps. The smaller target's obstruction remains intact.

Both source ledgers/databases are read-only. Full identity and endpoint rebinding
checks 2,337 metadata records, representing 1,855 distinct table/root policies:
the 482 overlapping roots duplicate underlying policies. Recorded edge count
is 2,268,235, or 1,819,760 over distinct policies. Every recorded program has
an endpoint outside the entire union, at least 174 per program. SQL closure
elimination allows choosing any recorded option but removes all roots in one
round. Python endpoint subtraction and 2,337 concrete exit witnesses agree;
abstract alternative-choice, cycle-exit, missing/empty-program controls pass.
This is not a negative about other move choices or Tetris survival.

The initial analysis stops on a missing program-object endpoint field; the
corrected version explicitly obtains and binds it from the source ledgers.
The failed source/log remain preserved. Corrected analysis takes 20.48 seconds /
80.33 MiB process RSS. All existing semantic receipts are rebound; no fresh
continuation transition replay is claimed. The final independent audit passes
in 17.19 seconds and explicitly counts duplicate policies and distinct edges;
its earlier passing version is preserved. No negative facts from the old
target are reused and no production state is relabeled or excluded.

README, FIRST-BAG-OBSTRUCTION, NATIVE-RETURN and obligations are updated.
Root/scoped guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier entry/
closure docs need no change. Public sources/pins and original databases are
unchanged from `2dc70a84`. The preceding native gate and unchanged ordinary
114-law evidence apply, without reruns. Optional kernel/external/GPU gates,
root merge checks, formal Rust correspondence and decoder/backend proofs stay
open. New responses or checked external-state continuations are needed before
closure; an actual infinite-play witness remains open.

The 25-file manifest is `artifacts/entry-root-union/manifest.json`, SHA-256
`67fcd795263af7430d3ca05947adc1e0493959aca28f25ce7c594c5d5a12ccb2`.

## Checked refill continuation and fresh union-target searches

`UNION-RETURNS.md` adds an explicit seven-placement empty/exhausted return into
the exact 1,855-state union. It retains the actual init entry's original graph
bytes and appends one root with bag zero instead of 127. All seven actual
draws agree; canonical compiled Bend graph/explicit Atlas acceptance and
independent all-row/all-order replay pass. Complete root-reachable disk census
matches 1,638 target endpoints across all 5,040 next-bag orders. This supplies
one target-relative finite program, not a safe family or longer global horizon.

A fresh private native target module and cache lifetime import no old negative
facts. Compiled membership agrees on 59,360 finite cases; one-piece positive/
full rejection and one-tick UNKNOWN controls pass. Sixteen four-worker native
queries, selected by outside-endpoint count and low-cell phase coverage, all
exhaust 16m ticks. Totals are 256m ticks / 66,972,061 actual transitions in 15.12
observed seconds. All attempts stay UNKNOWN, even the separately checked empty
root. Their 367 emitted partial rows remain unaccepted facts.

The first combined Atlas command times out. Separating complete calls preserves
a passing full positive Atlas receipt (58.09 seconds), but the full removal
call times out. Sources/logs for both failures remain. Final controls use the
unchanged compiled canonical local check at an actual reachable rank-one node
with its full older context: original target accepts, removal/wrong-bag reject.
These are failed necessary conjuncts of full graph checking, not claimed full
large-policy negative verdicts. The small fixture passes all three full Atlas
calls. Retained positive bytes are rebound and disk census independently agrees.

Old recorded options still escape the entire union. The new option at empty
survives one closure round, then loses its 1,638 nonempty phase-eight children:
exact elimination is 1,855 to 1 to 0. Production policy/worklist/entry and all
old attempt records are unchanged. Final audit passes in 0.91 seconds; maximum
observed individual command RSS is 144.17 MiB, without aggregate/hard-bound or
speedup claims. Fresh native integration passes in 64.37 seconds for the suite.

README, ENTRY-ROOT-UNION, NATIVE-RETURN and obligations are updated. Root/scoped
guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier entry/closure docs
need no edits. Public sources/pins are unchanged from `7bd87e14`; previous
ordinary 114-law evidence applies without rerun, and proof limits remain ten
CPU / sixty wall seconds. Optional kernel/external/GPU/root merge gates, formal
Rust correspondence, file-decoder/backend proofs and search completeness remain
open. New continuations and complete closure are still needed for infinite play.

The 253-file manifest is `artifacts/union-exact-return/manifest.json`, SHA-256
`094f30c85068139c005f3d7fdb53759573f20d17dde1b5e70a97d9e7c2613cc2`.

## Checked positive-subgame bank and retained incomplete computation

`POSITIVE-BANK.md` builds exact state/rank reuse without importing negative
facts. Two native UNKNOWNs retain 367 completed rows; separate rank-two and
rank-five component reports pass complete compiled canonical Atlas acceptance,
actual replay and both full rejection controls. Whole reports/root-zero/absent-
table fields remain unchanged. The checked empty program plus those components
give 5,677 physical rows / 5,339 distinct facts. Full/exhausted masks stay
separate. These are conditional subgames, not initial reachability or safety.

Four-worker discovery tests all 27 phase-zero later roots, two unhinted low-cell
comparisons and a one-transition cap control. In 124.22 observed seconds /
448,000,001 transitions, only the already checked empty root is reused; 29
attempts remain UNKNOWN. Terminal states are not memoized. Limits retain
32,768 FIFO memo entries, at most 8,192 imported rows/facts, 65,536 total
positive rows, 16m transitions, eight-MiB JSON and sixty wall seconds per query.

After the batch is terminal, four separately identified repetitions capture
positive records instead of dropping completed work on UNKNOWN. Statistics/
outcomes agree with their source queries. The 1,517 captured rows have complete
coverage by 52 maximal projections, all passing full compiled canonical Atlas,
actual all-row/all-order replay and both full rejection controls. These give
1,534 projected rows / 1,370 conditional order cases. Capture takes 16.84
seconds; four-worker projection validation takes 16.02, without checker-limit
changes or component timeouts.

Only then does the bank grow to 7,194 physical rows / 5,617 distinct facts:
278 new unique facts beyond the first bank, 307 beyond the old empty program.
Independent source/byte/ID-relocation checks and actual replay cover every
physical row and fact. Valid input passes; self-reference, wrong fact bag,
omitted fresh-mask fact and a legal placement outside the target reject.
The extended 27-query wave takes 168.04 seconds / 416m transitions, reusing
only known empty and leaving 26 UNKNOWNs. Its 236 emitted rows remain
unaccepted; neither wave supplies a new full boundary-root program.

Final audit passes in 1.16 seconds; its earlier successful pre-gate version is
retained. Fresh native integration passes in 41.29 seconds. Maximum observed
individual command RSS is 270.02 MiB, with no aggregate/hard-bound or controlled
speedup claim. Original source databases/worklist/entry, all attempt statuses,
Game/public proof/native sources and pins are unchanged from `5667d4cf`.

README, UNION-RETURNS, NATIVE-RETURN and obligations are updated. Root/scoped
guides, RULES, BoundaryKey, kernel PERFORMANCE and earlier entry/closure docs
need no edits. Ordinary 114-law evidence applies without rerun; proof limits
stay ten CPU / sixty wall seconds. Optional kernel/external/GPU/root merge
gates, Rust correspondence, decoder/backend, bank/relocation and search-
completeness proofs remain open. All five phase obligations, complete closure
and guaranteed entry remain necessary for infinite play.

The 776-file manifest is `artifacts/union-positive-bank/manifest.json`, SHA-256
`ae224147a457ea48055e5b7728ece25538c81fb2dd142f3d83957dcbe4076b71`.

## External exact target and one continuation without new states

`EXTERNAL-TARGET.md` freezes the union of all 985,424 discovered states and
1,638 initial continuation roots as a 986,580-state exact SQL family. Read-only
Bun SQLite uses eight-MiB page caches, no mmap and complete word/bag bounds
before boundary-key construction. Exact SQL set equality, all 986,580 stored
member lookups, ten negative controls, write rejection and all-old-target
inclusion pass. The first SQL comparison grouping failure is retained beside
the corrected build. Initial entry into the old target plus exact inclusion
supplies entry into this candidate, whose safety remains unproved.

The four-worker pilot includes ten pending roots across all five phases and
three controls. One phase-eight root completes in 43.18 observed seconds /
3,294,240 Game transitions / 2,000,961 SQL queries, without imported-positive
hits. Nine pending jobs stay UNKNOWN with exit -9 at their sixty-wall caps;
their final transition counts are unavailable. No whole-root completion is
found in their retained partial streams, which remain unaccepted. Known-empty
reuse, a genuine one-piece return and one-transition UNKNOWN controls pass.

The new program has 3,924 root-reachable rows, 6,921 selected edges, 1,913
physical terminal edges and 5,040 logical next-bag orders. Independent actual
replay, Python SQL membership of every leaf and complete canonical compiled
Bend acceptance into the exact 1,427-leaf Atlas pass. Full removed-leaf and
wrong-bag controls reject. No million-entry Atlas list is materialized. The
positive/control validation takes 91.31 seconds with unchanged component caps.
Standard compiled Boundary acceptance, strict-target enumeration and matching
disk census also pass; producer provenance remains explicitly host-derived.

An isolated copy promotes only key `00010101010100010101` to READY. Its 1,427
children were all represented already: 985,424 states, 700 READY / 984,724
NEEDS and 616,062 edges, with zero new states. All old states/geometry/entry
flags/programs/edges/attempts and complete two-bag entry remain intact; one new
checked attempt is appended. Every selected program still has an unresolved
exit, so the selected 700-program closed subset is empty. This neither excludes
states nor refutes other responses or infinite play.

Build takes 20.49 seconds, full-member lookup/inclusion 1.01, installation 8.58
and final audit 12.87. The earlier passing audit is retained beside the final
metadata/request/engine/count rebinding. Largest completed timed-command RSS
is 106.91 MiB;
killed jobs have no completed RSS report. No aggregate/hard-bound or controlled
speedup claim is made. Fresh native integration passes in 47.85 seconds.

README, BANK-CLOSURE, POSITIVE-BANK, NATIVE-RETURN, obligations and scoped agent
guidance are updated. Root guidance, RULES, BoundaryKey and kernel PERFORMANCE
need no edit. Public Game/proof/native sources and pins are unchanged from
`59374db0`; prior ordinary 114-law evidence applies without rerun. Limits stay
ten CPU / sixty wall seconds. Optional kernel/external/GPU/root merge gates,
Rust correspondence, host-codec/SQL orchestration, decoder/backend and search-
completeness proofs remain open. Full closure and guaranteed safe entry are
still required for the active infinite-play objective.

The 152-file manifest is `artifacts/external-exact-return/manifest.json`, SHA-256
`4dde4c08f87d68bcb2251944f09c25248f4e903cd1972200f86b4661a73146a1`.


## Nine checked phase-eight continuations from exact subgame reuse

`PHASE-REUSE.md` records a separate bounded bank from the last accepted program:
3,924 physical rows / 3,813 exact rank/full-state facts, all reconstructed and
freshly actual-replayed. The unchanged external target remains 986,580 exact
states. A four-worker regional pilot queries all thirty represented pending
eight-cell bottom-row roots: nine complete programs, 21 wall-cap UNKNOWNs.
Known-root zero-transition reuse and one-transition UNKNOWN controls pass.

Every complete candidate passes independent all-row/all-5,040-order replay,
full-word Python SQL membership, full canonical compiled Bend leaf-Atlas
acceptance and both complete rejection controls. Standard Boundary acceptance,
strict-target enumeration and matching disk census also pass. The nine tables
contain 38,343 rows; actual imported-fact hits range from fifteen to 130.
These are finite online strategies into a candidate family, not a safe Atlas.

The separate monotone checkpoint advances to 709 READY / 984,715 NEEDS and
629,599 edges: nine programs, 13,537 new parent/endpoint edges, zero new states.
All old state metadata/programs/edges/attempts and initial entry are preserved;
nine checked attempts are appended. Eighteen old programs reach new supported
roots, but exact witnesses still eliminate all 709 selected programs in one
closure round. The 21 UNKNOWNs stay unresolved and unexcluded. Full all-phase
closure and guaranteed safe entry remain open.

The optional 8,192-entry membership cache passes all 986,580 member checks and
finite guard/false-hit/eviction controls. Four ABBA runs each reproduce the
accepted certificate and 3,294,240 Game calls. The uncached/cached median ratio
is 0.8982, so the cache is disabled. One rejected cached run reports 2.27 GiB
RSS despite its entry cap. Completed selected regional searches peak at 127.53
MiB individually; no killed-job or aggregate/hard memory bound is inferred.
Discovery takes 423.09 seconds, full leaf-Atlas validation 427.30, standard
continuation checks 5.97, installation 12.33 and final audit 13.01. Resource
analysis separately binds every completed RSS observation. No causal memory-
leak diagnosis or positive-reuse speedup is claimed.

README, obligations, external-target/bank/native guides and scoped agent
workflow are updated; root guidance, RULES, BoundaryKey and kernel PERFORMANCE
need no edit. Public Game/proof/native sources and pins are unchanged from
`20b5b0c1`; prior ordinary 114-law and native evidence applies without rerun.
Ordinary limits stay ten CPU / sixty wall seconds. Optional kernel/external/GPU/
root merge gates and Rust/host/decoder/backend/completeness bridges remain open.
The 461-file retained manifest is `artifacts/external-phase-reuse/manifest.json`,
SHA-256 `a8f4ca4564fbbc49f77a12006f5762cb3b3893b651a476b5c88441c1805738f8`.

## Checked component selection under the existing cap

`BANK-FOLD.md` analyzes ten accepted source tables: 42,267 physical rows /
39,294 exact state/rank facts; prefix-preserving structural sharing gives
39,407 rows, still too many for the unchanged 8,192 import cap. No accepted
rank-six fact matches the 21 unresolved roots' actual first-step states. A
1,209,600-call second-step enumeration finds 26 matching rank-five states.
Greedy selection adds 21 components / 3,028 rows, giving a 6,952-row /
6,841-fact bank. All added rows have exact structural checks and complete
coverage by fresh actual/SQL/canonical compiled Bend projections with both
full rejection controls. Five-piece projections each cover all 120 orders.

The four-worker revisit finds one complete root and twenty wall-cap UNKNOWNs.
The new exhausted bottom-row board has holes at zero-based columns six/eight.
Its 4,763-row certificate passes all 5,040 orders and 1,289 distinct leaves,
full canonical leaf-Atlas acceptance/rejection controls, independent SQL
inclusion, standard Boundary acceptance, strict-target enumeration and census.
The successful query uses 10,785,240 Game calls and 125 imported-fact hits;
unpaired scheduling does not establish a causal reuse speedup.

An isolated monotone copy reaches 710 READY / 984,714 NEEDS, 630,888 edges
and zero new states. All old metadata/programs/edges/attempts and entry remain;
one checked attempt is appended. Two old programs reach the new supported
root, but exact witnesses eliminate all 710 selected programs in one round.
Further all-phase closure and guaranteed safe entry remain required.

Earlier timeout inventory finds 70 raw rank-six candidates, including three
boards with six candidate piece responses and J missing. They remain
unaccepted; independent component checking is the next useful step toward
current-piece work reuse. All original UNKNOWN attempts stay intact.

Component checks take 6.76 seconds, discovery 357.97, full-root validation
70.74, standard continuation checks 0.80, installation 12.08 and final audit
8.72. Maximum completed command RSS is 178.06 MiB; aggregate/killed/hard memory
remain unmeasured. Three premature follow-on dependency failures are retained;
the successful ordered rerun changes no claim or limit. Relevant docs/agent
guidance are updated. Root guidance, RULES, BoundaryKey and kernel PERFORMANCE
need no edit. Public Game/proof/native sources and pins are unchanged from
`d962f8b9`; prior ordinary 114-law/native evidence applies without rerun.
Optional kernel/external/GPU/root merge gates and formal Rust/host/decoder/
backend/completeness bridges remain open.

The retained 497-file manifest is `artifacts/external-bank-fold/manifest.json`,
SHA-256 `4bb16ed48a2c5a05c0658bec402590dcc5abf9858f5678fab40450fce217e648`.

## Three full returns from checked current-piece response reuse

`CURRENT-PIECE.md` captures eighteen complete rank-six subgraphs from the three
earlier UNKNOWN roots with O/I/S/Z/T/L candidates. Every source request, prefix,
suffix and original ID is bound. All eighteen specified first placements and
720-order continuations pass independent actual replay, full-word SQL inclusion,
full canonical compiled Bend acceptance and both full rejection controls.
Exact copy/offset checks cover every imported row; separate all-bank replay
checks 12,672 rows / 22,004 edges and rejects wrong first moves and forged bags.

Three per-board banks stay at 3,903 / 4,494 / 4,275 rows, below the existing
8,192-row import cap. Fresh concurrent full-root search finds the missing J
cases in 15.55–31.77 observed seconds. The 14,171 final certificate rows each
receive complete actual/SQL/canonical leaf-Atlas acceptance and both rejection
controls; every root covers all 5,040 orders. Standard Boundary acceptance,
strict-target enumeration and matching disk census also pass. Timing is
unpaired and supplies no universal or causal speedup claim.

An isolated monotone copy adds three programs / 4,420 exact parent/endpoint
edges / zero states: 713 READY / 984,711 NEEDS and 635,308 edges. All old
metadata/programs/edges/attempts and initial entry remain; three accepted
attempts are appended. Fourteen older programs reach newly supported roots.
Every selected program still has an unsupported exit, so exact witnesses
eliminate all 713 in one round. Complete all-phase closure and guaranteed
entry into a certified safe family remain open. Original UNKNOWN attempts
stay unchanged; the other 52 raw inventoried components remain unaccepted.

Captured-component validation takes 26.16 seconds, discovery 32.01, full-root
validation 180.88, standard continuation checks 2.23, installation 12.35 and
final audit 8.61. Largest completed timed-command RSS is 134.58 MiB; concurrent
aggregate/hard bounds remain unproved. The initial scratch-directory guard
error/source is retained beside the corrected no-overwrite preparation.
Relevant docs/agent guidance are updated. Root guidance, RULES, BoundaryKey
and kernel PERFORMANCE need no edit. Public Game/proof/native sources and pins
are unchanged from `e8b0a54b`; prior ordinary 114-law/native evidence applies
without rerun. Limits remain ten CPU / sixty wall seconds. Optional kernel/
external/GPU/root merge gates and formal Rust/host/decoder/backend/completeness
bridges remain open. No new literal Bend theorem or kernel verdict is claimed.

The 452-file retained manifest is `artifacts/external-current-piece/manifest.json`,
SHA-256 `e788f3cd4c876f527dd4a604b170f6a9bf9adba1f4402eaadc774bf1c2fc48c6`.

## Phase-six dependency return and fixed-size exact-membership filtering

`PHASE-SIX.md` selects the four phase-six pending roots with highest incoming
counts, 136/132/132/130. Scanning eighty source tables reads 287,134 rows while
retaining 3,655 rank-five/six headers; selection caches two tables. Twenty-five
matched root-reachable subgames pass fresh actual/SQL/canonical leaf-Atlas
acceptance and both full rejection controls. Complete copied-row and actual
relevance replay passes; these are hints rather than settled root obligations.

A fixed 2 MiB negative prefilter still requires SQL for every possible hit.
Every stored member and finite false-positive/guard/corruption controls pass;
Python independently reconstructs identical filter bytes. Fresh sequential
ABBA preserves all 3,294,240 Game calls and the accepted certificate bytes.
Median time changes 21.053 to 2.795 seconds, with SQL lookups 1,999,106 to
9,140: 7.53x on this workload, without a Game-kernel or toolchain change.

All four initial searches complete sixteen million calls and remain UNKNOWN.
Three emitted O/I/S responses from one cap result are captured and fully
rechecked across all 720 remaining orders before reuse. A separate feedback
query allows 32m calls with unchanged wall/memory-entry/proof-checker caps, but
finishes after 13,122,360 calls in 10.14 observed seconds. Its 4,514-row complete
root strategy passes all 5,040 orders / 1,120 leaves, full canonical/rejection
checks, independent SQL inclusion and standard Boundary/strict/census checks.

A monotone separate copy advances to 714 READY / 984,710 NEEDS and 636,428
edges, with 1,120 new parent/endpoint edges and no new states. All old metadata/
programs/edges/attempts and entry remain; one accepted attempt is appended.
It supports an exit used by 132 older programs, yet exact witnesses still
eliminate all 714 selected programs in one round. Initial UNKNOWN records stay
unchanged. Full all-phase closure and guaranteed safe entry remain open.

Seed checks take 7.89 seconds, initial queries 14.26, captured checks 3.80,
feedback discovery 10.43, full-root validation 59.60, standard continuation
checks 0.93, installation 12.21 and final audit 12.49. Peak completed process
RSS is 228.73 MiB; aggregate/hard bounds remain unproved. The initial select.py
module-shadowing failure/source is retained; renaming preserves selected bytes
and source digest. Documentation/agent guidance and scoped PERFORMANCE are
updated. Root guidance, RULES and BoundaryKey need no edit. Public Game/proof/
native sources and pins are unchanged from `d4cf18cd`; prior ordinary 114-law/
native evidence applies without rerun. Ordinary limits stay ten CPU / sixty
wall seconds. Optional kernel/external/GPU/root merge gates and formal Rust/
host/file/decoder/backend/completeness bridges remain open.

The 663-file retained manifest is `artifacts/external-phase-six/manifest.json`,
SHA-256 `e6e2faa1e6de82d3ccd9816fb71d645a71e1108ec51e4d53aab275d9ebacc371`.

## All-phase dependency pilot with checked source projections

`ALL-PHASES.md` freezes four high-incoming pending roots per occupied-cell
phase from the 714-program checkpoint. Scanning all 714 source tables reads
2,157,569 rows and retains 30,909 rank-five/six headers; selection caches at
most two source tables. All 129 selected projections pass fresh complete
actual replay, exact SQL inclusion, canonical compiled Bend leaf-Atlas
acceptance and full removed-leaf/wrong-bag rejection controls. Separate Game
replay checks every imported row and all 219 relevance paths, with illegal
first-move controls. Fifteen of twenty per-board banks are nonempty; maximum
imported rows are 5,943. Relevance paths alone do not establish an online policy.

Four discovery workers use 32m Game calls / sixty wall seconds per query,
with all retained-entry/output bounds unchanged. The byte-identical static
filter/exact SQL backend retains its earlier complete receipts and fixed-
workload comparison; no new speedup claim is made. The twenty queries make
564,375,320 Game calls in 132.91 driver seconds. Three phase-eight roots
produce complete strategies and seventeen capped searches remain UNKNOWN.
Seven emitted rank-six candidates are retained but have not been accepted.

All three complete roots pass fresh full actual/SQL/canonical checks and both
full controls, each covering 5,040 next-bag orders. Standard Boundary checks,
strict-target enumeration and matching disk census also pass. Certificates
have 3,443 / 4,373 / 4,165 rows and 1,052 / 1,420 / 1,349 exact leaves.
A separate monotone checkpoint reaches 717 READY / 984,707 NEEDS, 640,249
edges and zero new states. Three new programs add 3,821 edges and support
exits used by twenty older programs. All prior metadata/programs/edges/
attempts and the complete initial entry remain; three accepted attempts
are appended. Exact witnesses still eliminate all 717 selected programs
in one round. No state is excluded and all earlier UNKNOWNs stay unchanged.

Seed checks take 37.23 seconds, full-root validation 111.58, standard
continuation checks 1.96, installation 11.30 and final audit 19.99. Maximum
completed timed command RSS is 354.11 MiB; hard process/aggregate memory
bounds remain unproved. Each helper keeps its sixty-wall cap; ordinary
limits remain ten CPU / sixty wall seconds. Public Game/proof/native
sources and pins are unchanged from `82827b2d`; prior ordinary 114-law/
native evidence applies without rerun. Optional kernel/external/GPU/root
Cargo/merge gates and formal Rust/host/file/decoder/backend/completeness
bridges remain open. Full safe-family closure and guaranteed safe entry
are still required for the active infinite-play objective.

The 2,390-file retained manifest is `artifacts/external-all-phases/manifest.json`,
SHA-256 `e2a172ce211d71b2645eeb24d7c4a20372dba0ffc4ca766f71c8dc28eccc465b`.

## Local SQLite dependency and native exact-target adapter

`SQLITE.md` records the requested local copy of bend-over's SQLite package,
version 0.1.0.1 at `907817337700fd1b85c8afbede625b6fe1ed001a`. All eighteen
upstream files and license notices are retained with source hashes. The local
port renames the SQL Text constructor to SqlText and removes obsolete third
arguments from nineteen C effect registrations, retaining Bend 2.0.40 / Bun
1.3.9. Initial compiler errors and local harness repairs remain in artifacts.

`research/SqliteTarget.bend` owns a native read-only connection and one prepared
exact-key lookup. Bag-zero/full-column guards precede key construction; each
lookup resets and rebinds the existing statement and returns its affine handle
plus membership or an explicit error. SQLite uses an eight-MiB page cache,
disk temporary storage, zero mmap and query-only mode. No whole database image
is imported, and no membership cache or collected scan is retained.

The final native harness passes 168 repeated fixture queries, 568 finite
Python-compared queries against the unchanged external target, the upstream
transaction/counter example, insert statistics and 64-bit/text/blob bound
round trips. Missing database/schema controls reject without changing files.
The new optional `make test-sqlite` entry runs the self-contained fixture checks.

The upstream proof entry remains rejected by the current ordinary checker:
its module contains 53 definitions depending on foreign effects. No gate is
bypassed and none of its laws is promoted. Pure/effect separation remains open.
Existing Game/public proofs and pins are unchanged; SQLite IO stays outside
every project proof closure. JS/Wasm, Linux, alternate SQLite libraries,
runtime/backend soundness and throughput comparisons remain unverified.
Existing search/certificate backends retain their frozen identities; this
integration supplies native Bend access without a speedup or survival claim.
Full project `make test` and optional `make test-sqlite` pass; ordinary limits
remain ten CPU / sixty wall seconds. Optional kernel/external/GPU/root Cargo/
merge gates remain unrun. Source identities, failed drafts and final logs are
retained under ignored `artifacts/sqlite-vendor/`.

## Seven recovered responses, without new full-root acceptance

`RESPONSE-RECOVERY.md` reconstructs seven completed rank-six projections from
five immutable all-phase capped queries. Actual first placements and all 720
remaining orders pass fresh complete replay, independent SQL inclusion,
canonical compiled Bend acceptance and full removed-leaf/wrong-bag controls.
An illegal O first response rejects before export. The 5,240 accepted rows
extend five seed banks while preserving their original prefixes byte-for-byte.
Separate Game replay checks all 8,865 combined rows and seven first responses;
reference relocation and exact rank/full-state facts are independently audited.

Four workers retry the five roots at the unchanged 32m-call/sixty-wall limits
and original imported/memo/positive/output bounds. The five queries all reach
their call caps and remain UNKNOWN; the 46.13-second driver includes zero-call
known-subgame and one-call-cap controls. No state is losing or excluded and no
full-root program is installed. The 717 READY / 984,707 NEEDS checkpoint remains
byte-identical, with empty selected closure. The external target and complete
initial entry retain their hashes. Original UNKNOWN attempts remain unchanged.

Component checks take 8.84 seconds and the independent final audit 0.89.
Peak completed timed command RSS is 335.64 MiB; hard/aggregate bounds remain
unproved. Existing Game/proofs/native producer sources and pins are unchanged.
The independently developed native SQLite adapter is not used in these frozen
searches. Full closure, guaranteed safe entry and formal correspondence/backend
obligations remain open; ordinary proof limits are unchanged and optional
kernel/external/GPU/root Cargo/merge gates remain unrun.

The 205-file retained manifest is
`artifacts/external-response-recovery/manifest.json`, SHA-256
`3a56e0da653431310950c6afacc4b763d7887634659512c4f6a7d98752888f08`.


## Native exact-SQL DAG discovery baseline

`SQLITE-DAG.md` connects the vendored native SQLite adapter to a separate DAG
runner. A pure overlay pauses at depth-zero visits; the runtime asks the fixed
read-only SQL family, resumes the existing machine and streams postorder rows.
Other environment/player choice transitions are unchanged. This runner uses
exact duration, preserves target/cache lifetime and leaves legacy native/JS
backends unchanged. Its state validation, fixed memo, 65,536-row, eight-MiB
trace/table, 2,048-byte line and sixty-wall limits are explicit. Producer
negatives, caps and IO errors remain UNKNOWN, never installable losing facts.

Six one-/two-piece fixture positives at cache powers 0/1/13 pass complete actual
all-row/all-order replay, independent SQL membership and canonical compiled
leaf-Atlas acceptance with full removed-leaf/wrong-bag controls. Empty/wrong-
current-piece families, work/byte/wall caps, missing-schema errors and invalid
CLI/state domains pass their rejection/UNKNOWN controls. Both direct harness
and new `make test-sqlite-dag` pass, each running 34 commands and fourteen
attempts. Existing full native exact/bounded/frontier integration also passes.
The pure overlay passes ordinary checking; no new search-correctness law or
foreign-effect proof exception is claimed.

The initial real empty-board/full-bag pilot exhausts two million native work
units: 595,960 Game calls, 1,079 candidate rows and 500 cache hits, in 12.268
observed seconds. The full 80,114-byte trace / 112,216-byte partial table remains
unaccepted as a root. Its single rank-six response after initial O at column
eight is projected truthfully and freshly accepted: 931 rows, all 720 remaining
orders, 331 exact leaves, full actual/SQL/canonical checks and both full controls.
The original UNKNOWN stays unchanged; component checks take 3.29 seconds.
Max timed command RSS is 55.36 MiB. Concurrent native regressions and different native/JS work,
heuristic and memo policies preclude a speed/memory comparison. A conservative
prefilter before exact SQL is the next measured candidate.

No continuation is installed. The frozen SQL family, complete initial entry
and 717-program checkpoint remain unchanged; selected closure is still empty.
Existing Game/public proof/native producer sources and toolchain pins are
unchanged. Optional kernel/external/GPU/root Cargo/merge gates, formal Rust/
host/file/decoder/backend/completeness and full safe entry/closure remain open.
Full project `make test`, full native integration, optional SQL DAG integration
and the pure overlay source check pass. Initial compile-error evidence remains;
the corrected binder does not alter claims or budgets.

The 286-file retained manifest is `artifacts/sqlite-dag/manifest.json`, SHA-256
`509ee76f188a95433e9edc8888dc49a321148472e83cb39ac7322249c6c48cea`.


## Native conservative filter and a full-root continuation

`NATIVE-PREFILTER.md` records the pure native four-position hash, fixed 2 MiB
U32 array, 8 KiB chunk loader and separate exact-SQL filtered runner. Full bag/
column guards precede hashing; every possible hit still uses SQL. Complete
native checks pass for all 986,580 stored members, 10,000 differential inputs,
29 actual false positives rejected by SQL, 138 target/guard cases, corruption/
wrong-target/short-data/malformed-record controls, and six complete filtered
fixture graphs with full canonical rejection controls. No new law is claimed.

Sequential same-binary raw/filtered/filtered/raw runs preserve two million work
units, all 595,960 Game calls, 500 hits and the complete 1,079-row prefix. The
accepted 931-row initial-O subgame reconstructs byte-identically. Median time
falls 9.974486 to 0.490588 seconds: 20.3317x on this workload. SQL queries fall
349,085 to 1,302. Full roots remain UNKNOWN; these are finite parity/timing checks.

A separate four-worker cohort freezes one highest-incoming pending root per
phase from the 717-program checkpoint, using 64m native work / fifty-wall limits
and unchanged memo/row/output/proof caps. Four phases exhaust work as UNKNOWN.
Phase-eight root `01000000010303010100` finds a complete candidate after 589,522
work units / 326,520 Game calls. Its truthful host projection removes seven
unreachable rows, keeping 3,489. Fresh full actual replay, exact SQL inclusion,
canonical compiled leaf-Atlas acceptance and both full controls pass: all
5,040 next-bag orders / 977 distinct leaves. Standard exact Boundary acceptance,
strict-target enumeration and matching disk census also pass.

A monotone separate checkpoint reaches 718 READY / 984,706 NEEDS, 641,226 edges
and zero new states. Only the new root changes, adding 977 edges and one checked
attempt; all prior geometry/programs/edges/attempts, target and initial entry
remain. Eleven older programs gain a supported exit. Phase eight is 544 READY /
10,677 NEEDS; exact witnesses still remove all 718 programs in one round. No
state is excluded; earlier UNKNOWNs remain unchanged. Infinite play stays open.

Raw runtime command RSS is 60.08-60.63 MiB, filtered 63.19-63.25 MiB; the stage's
largest timed command is a 594.59 MiB native compilation. No aggregate/hard
bound follows. Full project/native/SQL-DAG/member gates, filtered fixtures and
independent final audit pass. Footer binder-order and audit syntax errors are
retained; corrections alter no rules, inputs or proof limits. Game/public
proofs and pins remain unchanged from `2f77b2c0`. Optional kernel/external/GPU/
root Cargo/merge gates and formal Rust/host/file/decoder/backend/completeness,
safe closure and guaranteed entry into it remain unresolved.

The 350-file retained manifest is `artifacts/native-prefilter/manifest.json`,
SHA-256 `a0286f4c650d8dc914c22c2549348b587e33e6a7077fd1b786b7b09611dfb189`.

## Positive bounded-duration native SQL returns

`SQLITE-BOUNDED.md` adds a separate native SQL duration mode. Only non-root
visits may finish early; early target leaves are not memoized as zero-move
winning programs. A missed intermediate bag boundary continues searching.
The exact runners, twenty-row Game, public laws/proofs and pins stay unchanged.
Eight fixture graphs pass full actual/SQL/canonical compiled leaf-Atlas checks
and both full controls, including caches 0/1/16 and all-positive filters.
Additional controls cover root progress, continuation after a miss, corrupted/
wrong-target descriptors, modes, limits, database errors and a forged legal
Boundary move rejected by independent SQL despite its recomputed table hash.

Five frozen highest-incoming NEEDS roots from the 718-program checkpoint use
four workers, horizon fourteen, fresh 64m native work per query, cache thirteen
and fifty wall seconds. All exhaust work and remain UNKNOWN: 83,723,632 actual
Game calls, 38,796 SQL lookups and 414 emitted rows. Driver time is 27.38 seconds
under concurrent regression work; it establishes no scaling or speed comparison.
Four captured intermediate subgames pass fresh complete actual/SQL/canonical
checks and controls, standard bounded Boundary acceptance and matching disk
census: respectively 21/26/154/1 rows, actual durations 4/4/5/1, and 2/4/25/1
distinct leaves. Their original complete roots remain UNKNOWN.

A separate host composition control reuses two existing selected programs.
It starts from a nonempty state and accepts no new root. Its 3,976 reachable
rows have 5,034 seven-step terminal prefixes and 30,240 fourteen-step paths:
5,034 * 5,040 + 30,240 = 25,401,600 ordered bag pairs. Postorder BigInt duration
counts establish this finite coverage without expanding all paths. All 968
leaves pass independent exact SQL inclusion, full canonical compiled leaf-Atlas
acceptance and both full controls. Standard bounded acceptance and disk census
agree on 475 seven-step / 1,281 fourteen-step physical terminal edges. This is
compiled finite acceptance, not a literal/kernel or new backend theorem.

The checkpoint remains byte-identical at 718 READY / 984,706 NEEDS, 641,226
edges and zero selected closure. No state, attempt, edge or program is inserted.
Earlier UNKNOWNs and the complete initial entry remain intact. Infinite play,
safe closure across every bag phase and guaranteed entry into it remain open.

Full project `make test`, native integration, exact SQL regression, new bounded
SQL integration and pure-overlay ordinary checking pass. Ordinary limits stay
ten CPU / sixty wall seconds. The unchanged complete filter evidence is reused
with matching source/data/target identities. Timed cohort command RSS is
49.58–58.14 MiB; retained native compilation reaches 651.09 MiB. No aggregate/
hard-memory or universal speed bound follows. Initial name/reusability compile
errors and a guarded receipt-refresh output-name collision are retained and
corrected; earlier source/receipt versions remain available. Final validation
uses streaming database hashing in 64-KiB chunks.

Evidence is under `artifacts/native-sql-bounded/`. `README`, `OBLIGATIONS`, the
scoped agent guide and SQL-DAG documentation are updated. Root guidance,
`RULES`, `SQLITE`, `NATIVE-PREFILTER` and kernel `PERFORMANCE` need no behavioral
edit: their rules, vendor patches and measured conclusions remain unchanged.
Optional kernel/external/GPU/root Cargo/merge gates and formal Rust/host/file/
decoder/compiler/backend/completeness bridges remain unrun or unresolved.

The retained stage manifest has 888 files / 9,180,112 bytes:
`artifacts/native-sql-bounded/manifest.json`, SHA
`557793c2e9a8abaef402df6a7a8ff9e5724f5aca7ff79feaa8e847318beb667e`.

## Complete all-move closure checks of two finite state corpora

`POOLED-CLOSURE.md` adds maintained expansion, independent all-move replay,
disk-backed closure and separate import/rank exclusion tools. Exact 44-byte keys
retain all ten U32 columns and the bag; actual init's bag 127 remains explicit.
At every node, all available current pieces and all forty move codes are checked
before choosing responses. Future draws never choose an earlier move.

An initial READY-directed experiment builds a separate 718-state SQL target and
checks all stored members/differential cases through the actual native filter.
Five phase-ranked roots at seven/fourteen placements all exhaust 64m work.
A private 709-solid-state target is checked against compiled Potential and
SolidBoundary, then uses the existing proved potential cutoff. Tight-I,
strict-cut and root-progress controls pass; its pure overlay passes ordinary
checking. Five short producer searches finish negative and five longer searches
exhaust. All twenty results remain UNKNOWN; no negative producer theorem or
main-state exclusion is inferred. Original targets/caches/checkpoints are intact.

The 718 selected program tables contain 2,173,039 physical rows. Their exact
state union, roots and actual init give 1,540,429 states. Four workers enumerate
118,600,280 actual Game moves into 2,947,362 unique in-corpus alternatives across
753 chunks. Independent delivered constructor-loop replay repeats every case
and matches every successor set. The delivered producer also reproduces the
four real pilot binary shards byte-identically. A fresh delivered closure pass
eliminates every state, rather than merely rejecting the old selected moves.

A separate checker matches every imported edge against the immutable replayed
shards. For each state it checks an available adversarial piece and that every
retained response has an earlier removed child. All state IDs are covered and
ranks are well-founded. This independently excludes **every nonempty closed
subset of this exact corpus**, including strategies that change earlier selected
moves or use history. It forces leaving the candidate family during continuing
non-losing play; it is not a losing-state certificate for unrestricted Tetris.

The next family retains every old state/ID and adds all legal first responses
from the 718 READY roots: 201,040 Game evaluations / 111,076 new six-piece states.
Its 1,651,505 states receive a fresh 807-chunk expansion: 145,258,520 moves and
3,072,802 alternatives. Independent full replay, delivered closure and the
separate import/rank witness checker also pass with empty closure. Old removals
are not transferred. Both results are finite compiled-Bend/host evidence;
neither supplies an infinite-play policy or new literal/kernel proof term.

The main 985,424-state checkpoint remains byte-identical at 718 READY /
984,706 NEEDS and 641,226 edges, SHA
`69e2a963197bf66b3375dc077d94e4eae5439f6264a84c46c92150a2155ccf1b`.
The complete initial entry, original attempts and all geometry remain unchanged.
Next work must introduce further states, for example by testing the boundary
interface against the wider candidate worklist and filling missing intermediate
responses; merely changing moves inside either checked corpus cannot suffice.

The new finite gate covers seven actual Game states / 1,400 moves, four
action/range/size mutations, two exclusion-certificate mutations, preservation
of completed output, a real tiny Game exclusion and four abstract graph/resume
cases. Synthetic graph edges are not Tetris witnesses. Fresh native exact/
bounded/frontier regression and both all-member gates pass. The Uint8Array/
Buffer pilot error is retained and corrected. Game/public laws/proofs and pins
are unchanged from `fb883b50`; prior ordinary 114-law/default evidence applies
without rerun. Ordinary limits remain ten CPU / sixty wall seconds. Kernel,
external lawcheck/statechart, GPU and root Cargo/merge gates remain unrun.

Expansion command RSS is 75.38–81.11 MiB in the first corpus and 76.39–81.09 MiB
in the second. Delivered replay ranges are 63.69–76.88 and 64.00–172.13 MiB;
delivered closure uses 67.92 / 70.08 MiB. SQLite caches are eight MiB, chunks
contain at most 2,048 states/eight MiB of edges, and records/queues stay on disk.
These are component measurements, not hard or aggregate process-memory bounds.
The large replay peak is retained as a lead, without selecting an optimization.

Evidence is under `artifacts/ready-directed/`, `artifacts/pooled-closure/` and
`artifacts/pooled-closure-next/`. The current finite-corpus audit passes.
`README`, `OBLIGATIONS`, the scoped agent guide, SQL-bounded cross-reference and
new corpus documentation are updated. Root guidance, `RULES`, `SQLITE`, codec
docs and kernel `PERFORMANCE` retain their applicable rules/results and need no
behavioral edit. The external source-assumption audit in `POOLED-CLOSURE.md`
imports no code and does not relax hold/preview/bag rules. Formal Rust/host/file/
decoder/compiler bridges, a hard memory bound, a nonempty safe family and
guaranteed entry from empty remain open; the goal stays active.

Retained manifests: `ready-directed` has 199 files / 5,801,510 bytes, SHA
`802d3f883dd8fb357a9a5674924465591f6e6ee55d3a9c48075f72f0e9217c38`;
`pooled-closure` has 3,381 files / 713,405,260 bytes, SHA
`6ad58ac4785dd6d3e75f6a95fe1300c675d187e99ea67c02725f932def05aa02`;
`pooled-closure-next` has 2,500 files / 481,924,671 bytes, SHA
`8f81a1124d1e77004440d2ab7c925faa2b1078c2f971714b90fe449e63d82602`.

## SQLite vendor revalidation

The requested bend-over package is already vendored by commit `6c8026b0`, with
its MIT-0 license, eighteen-file provenance manifest and pinned-compiler patches.
A fresh native check against revision `12b0c1ae` passes all file identities,
168 fixture queries, 568 independently expected external queries, typed values,
transactions and missing-database/schema controls. The frozen external target
is unchanged. `SQLITE.md` records the command and new report digest under
`artifacts/sqlite-vendor/recheck-current/`.

The native adapter already uses the package for prepared disk membership;
no code replacement or additional dependency is necessary. This revalidation
does not establish a throughput improvement or an infinite-play witness.
README, OBLIGATIONS and the scoped guide already describe the applicable
interface and trust boundary and need no change. No Game, proof, adapter,
vendor or pin changed, so default proof/kernel/root workspace gates were not
repeated. The independent boundary-interface research continues separately;
the survival goal remains open.

## Complete boundary-interface saturation

The previous SQLite turn completed runtime revalidation; the survival work
resumes from unchanged checkpoint `69e2a963...`. The complete frozen 986,580-root
interface scan uses 39,443,150 Game calls. Delivered independent replay checks
all 241 chunks / 39,440,203 calls and finds 718 positives, exactly the old READY
set and the 1,651,505-state universe's entire exhausted-bag interface. First
unsupported-piece counts are O 985,179 / I 669 / S 14.

The new union checker independently compares every root export with SQL and
checks the complete interface partition and old exclusion receipt identities.
New boundary states receive rank 1; old ranks shift by one. The full
2,637,367-state union has no nonempty closed subset, as a finite host composition
of complete compiled-Game evidence. Boundary-only enlargement cannot repair
closure. Unrestricted loss, literal/kernel/backend proof and infinite survival
are not claimed. Game, init, the 718-program checkpoint and initial two-bag entry
retain their full hashes; no attempt is reclassified or state excluded.

Five maintained research tools and `make test-boundary-interface` cover scan,
independent shard replay, complete coverage and composed exclusion. Fresh finite
controls, seven corruption/coverage/target mutations and output preservation pass;
the full delivered replay and composition pass too. `BOUNDARY-INTERFACE.md`
records source identities, commands, caps, proof argument and manifest. Measured
scan/replay RSS is 52.73–105.72 MiB, composition 47.86 MiB; no aggregate or hard
memory guarantee is inferred. The finite audit and 1,131-file manifest pass.

Restricted two-/three-placement suffix probes of the fourteen S-missing roots
yield no complete return. Full raw-SQL suffix-bank attempts time out and remain
UNKNOWN. A separately retained filter/move-order/ring-memo experiment produces
seven complete candidates after full known-root controls; independent acceptance
is pending in this increment. Launch-order, missing-timeout-command, initial
move-order and output-path failures are retained. None changes the checkpoint.
README, OBLIGATIONS, pooled-closure cross-reference and scoped guide are updated.
Root guide, RULES, SQLite adapter and kernel performance docs need no behavioral
edit. Public Game/laws/proofs/native sources/pins are unchanged; prior ordinary
114-law/default checks apply without rerun. Kernel/external/GPU/root workspace/
merge gates remain unrun. The full survival goal remains active.

## Seven accepted suffix-bank continuations

The complete fourteen-root revised probe makes 154,175,644 Game calls and finds
seven candidates; seven reach sixteen million calls and remain UNKNOWN. The
four-MiB full-state prefilter passes every one of 1,539,710 indexed members and
10,000 finite differential cases with 21 false positives; all possible hits still
use exact SQL. The known-root control passes full checks in 76 calls / 4,535 rows.
Move ordering, terminal prefiltering and ring eviction change together, so no
causal throughput multiplier is claimed.

Independent SQL inclusion rejects one original candidate: a reused unused
physical row from an old root table has a terminal leaf outside B. The bank
was only an untrusted hint index; no rejected root is promoted. A separate
actual forty-move terminal repair changes one move word, retains every state/
rank/reference, and passes completely fresh validation. The original rejection
and all earlier UNKNOWNs remain. Six untouched candidates pass too.

All seven roots pass full actual all-row/all-5,040-order replay, independent
complete SQL inclusion, canonical compiled Bend exact-leaf-Atlas acceptance and
both full removed-leaf/wrong-bag controls. Exact standard Boundary acceptance,
strict-target enumeration and matching disk frontier census pass. The delivered
tables contain 25,864 rows and 9,105 distinct parent/endpoint edges.

Monotone separate installation yields 725 READY / 984,699 NEEDS, 985,424 states,
650,331 edges and zero new worklist states. Seven accepted attempts are appended;
all old metadata/programs/edges/attempts and initial entry remain unchanged.
Nineteen older programs now have an exit to a newly supported root. The checkpoint
SHA is `31032cf0595fef3b603fcd0be423c13c9c9c7c226b551b0ce69aa71900cbd894`.
Fresh selected closure and independent exact exit/rank witnesses eliminate all
725 programs; this is not an exclusion of other programs or new all-move states.

The seven tables add 8,439 complete states outside old U: seven boundary roots
already in B and 8,432 intermediate states outside the previously excluded
union. A next U extension would have 1,659,944 states. Its all-move coverage and
closure must be freshly checked; old corpus negatives do not transfer.

The producer has a material memory limitation: nested retained positive plans
exceed the nominal memo/final-row caps, with one measured peak of 1,213.97 MiB.
Some prototype setup hash helpers also load whole database files. The search is
not established low-memory and must use bounded disk positive records/IDs before
broader parallel use. Accepted certificates remain independently valid. This
and source-row provenance are added to the scoped agent guide. `SUFFIX-BANK.md`,
README, OBLIGATIONS and historical checkpoint references describe the final state.

The final independent monotonicity/receipt/endpoint/closure audit and four stage
manifests pass. Original tables, targets and complete initial entry retain their
hashes. Game, public laws/proofs, native sources and pins remain unchanged; no
new dependency is added. Prior ordinary 114-law/default and native regression
evidence applies without rerun. Kernel/external/GPU/root workspace/merge gates,
formal correspondence/backend bridges, hard memory and infinite play remain
open or unrun. The active goal is not complete.

## Bounded disk plans, collection controls and expanded-corpus replay

The previous goal turn is concrete progress: seven accepted continuations and
the 725-program checkpoint remain authoritative. This increment addresses the
prototype's resource behavior and rechecks the expanded state family.

`research/disk-suffix-plans.mjs` stores provisional positives as 104-byte disk
rows, with numeric memo references. Generated plus imported data is capped at
65,536 rows, counting successes unused by the eventual root. Tagged source
references are projected to ordinary postorder IDs, with full-state/rank
deduplication, source hashes and decreasing ranks. Each output is at most
6.5 MiB. Exhaustion stays UNKNOWN. `make test-disk-suffix-plans` passes abstract
encoding/reference/rank/cap/output-preservation controls; these are not Game laws.

Final actual known-root checks pass in 76 calls / 4,535 rows with byte-identical
certificate, complete replay/SQL/canonical acceptance and both rejection controls.
One-row/one-call caps return UNKNOWN. Compared successful requests preserve their
exact Game-call counts and certificate bytes. A final guarded-store comparison
reproduces the 3,049-row certificate in 4,420,764 calls.

The first memory explanation was incomplete. Disk-only storage still reaches
1,675.41 MiB on one comparison; scheduled `Bun.gc(true)` calls every 65,536 Game
steps give about 174–182 MiB on the tested disk requests. The older nested-plan
producer with the same collection schedule measures 168.59 MiB on the matching
request; the final guarded disk store measures 170.50 MiB. These unpaired
observations do not attribute the improvement solely to storage, establish a
hard process bound or prove a throughput speedup. The disk row cap is a separate
structural improvement, and all adverse variants are retained.

A new root-reachable index covers 1,489,877 states from all 725 accepted roots,
excluding the offending unused source row. Independent complete source-row/
reachability/union checking passes, as does every-member prefilter validation
and 10,000 differential cases (22 false positives, exact SQL on possible hits).
The index remains an untrusted hint source. Its known-root control passes fully.
Three workers retry seven remaining roots: five use sixteen million calls,
two hit fifty wall seconds. All seven remain UNKNOWN; 80m completed calls and
at least 30,474,240 partial calls are retained. Completed-worker RSS measures
164.72–172.45 MiB; killed workers have no completed RSS footer. No new root or
checkpoint change occurs.

The separate expanded corpus retains all old IDs and adds exactly 8,439 accepted
table states, for 1,659,944 states. Four workers enumerate 145,941,840 actual Game
moves / 3,090,175 alternatives across 811 chunks. Three independent workers
replay every move; fresh disk closure and a separate complete raw-import/rank
witness audit pass with no nonempty closed subset. Actual init remains ID 719.
This is finite compiled-Game/host exclusion of this exact corpus, not unrestricted
loss or a new literal/kernel theorem. The larger union with all boundary
candidates still needs a fresh interface check; old union exclusions do not
transfer. Expansion RSS is 76.45–118.13 MiB; replay is 64.25–175.02 MiB.

Final storage/corpus/index/pilot audits pass. A stopped unindexed-scan audit and
a refused reused log path are retained, with separately completed replacements.
`DISK-SUFFIX.md`, README, OBLIGATIONS, source-result cross-references and the
scoped guide describe the final state. Root guidance, RULES, SQLite/native
adapters and Game performance docs need no behavioral edit. Game/laws/proofs/
native sources/pins are unchanged; prior ordinary 114-law/default and native
regression evidence applies without rerun. Ordinary ten-CPU/sixty-wall limits
and worker fifty-wall caps stay fixed. No dependency is installed. Kernel,
external/GPU/root workspace/merge gates and formal codec/backend/hard-memory
bridges remain open or unrun. Safe closure and guaranteed entry remain the
unachieved full objective.

All four retained manifests validate: `disk-suffix` has 171 files / 4,025,258
bytes, SHA `245d2c69d07b401b62e4056f2939f7b308c76db554a628622b78043821e2706e`;
`rooted-suffix-bank` has 23 / 97,862,623, SHA
`65bb35435a93e4519f5731f399c1aef5069a7da93c47afd1adb51b63fe0f9723`;
`rooted-suffix-search` has 61 / 1,358,857, SHA
`41e04d11cfef61698b6a26682bbf673b9950647e66a004178f6d5d9dae4e90d5`;
`pooled-closure-suffix` has 2,511 / 484,316,923, SHA
`896fc90a667000725976c8d81c283ca1b796f8498a0e558ecb2579e44e2548e2`.


## Expanded boundary union and complete six-piece projection

The previous larger-union obligation is now settled for the exact finite
candidate U3 union B. A frozen complete six-piece projection contains 115,961
full states, independently checked in both directions against all 1,659,944 U3
states. Four workers classify every one of the 986,580 boundary roots in 241
chunks / 39,443,281 Game calls. Three independent workers replay every shard
in 39,439,958 calls. Exactly 725 boundaries pass, equal to U3's complete bag-zero
interface; failed O/I/S counts are 985,179 / 669 / 7.

The maintained union checker binds full U3's prior action/exclusion/rank receipts
and independently validates the projection before composing ranks. It verifies
the entire boundary SQL export and partition. All 2,645,799 union states admit
no nonempty closed subset. This finite compiled-Game/host result excludes
confinement to this family, not unrestricted Tetris survival. Fresh components
outside it require another independently checked extension.

The maintained boundary-interface gate passes direct and projected tiny cases,
all previous mutations and three new rehashed projection corruptions. Full
coverage and union receipt identities are recorded in BOUNDARY-INTERFACE.md.
Game/laws/proofs/native code/pins remain unchanged; prior ordinary 114-law/default
and native evidence applies without rerun. Fifty-wall component, four-worker,
ten-CPU/sixty-wall ordinary limits are unchanged. No kernel/external/GPU/root
workspace or merge gate is run. The 725-program checkpoint and entry are intact;
actual safe closure, guaranteed entry, backend and hard-memory obligations remain
open. The full goal remains active.


## Complete entry prefix and six accepted partial-bag components

The unresolved initial-entry root `01000001070703030303` receives a complete
three-placement breadth-first prefix: 1,026,261 exact states, 1,677,270 distinct
alternatives and 3,087,960 Game calls. Independent direct-constructor replay
checks every move, edge set, incoming reachability and the complete rank-four
frontier. The first unindexed incoming-edge check times out at fifty wall
seconds; the marked replacement passes without increasing limits.

Three workers finish the 1,010,854-state frontier scan in 40,435,190 calls.
Its untrusted fold proposes 53 rank-four, 9 rank-five and 1 rank-six program,
but no root. Only two rank-four and one rank-five start are absent from the old
hint bank; fresh complete positive acceptance checks each projected suffix.
The initial fold syntax failure remains preserved. Negative scan/fold outcomes
are not independently established exclusions or unrestricted losing facts.

An immutable earlier UNKNOWN root spool yields three more complete six-piece
components for current O/S/Z. Independent actual first-action/source-row replay
passes, including invalid-action and forged-bag controls. All six projections
pass every actual row and all 720/24/120 remaining orders as applicable, complete
exact SQL leaf admission, canonical compiled Bend leaf-Atlas acceptance and both
full rejection controls. Their rows/leaves, source identities and receipt hashes
are recorded in ENTRY-PREFIX.md. No full seven-choice root is accepted, and the
725-program checkpoint/target/initial entry remain unchanged. Final cross-receipt
audit passes. Further T/L/J responses and a fresh combined-root check remain.

The requested local SQLite package was already integrated at `6c8026b0`.
A fresh native check on `83f495bb` again passes all eighteen vendor identities,
168 fixture and 568 exact-target queries, transactions/typed values and missing-
file/schema controls. Its receipt and limitations are recorded in SQLITE.md;
no dependency/backend change or new throughput/memory claim is made.

All new search/replay scripts and data are retained under ignored artifacts.
The maintained checker/control changes are confined to projected boundary union
validation. Game, public laws/proofs, native adapters and pins are unchanged;
prior ordinary 114-law/default/native evidence applies without rerun. Root guide,
RULES and Game performance docs need no edit. Existing component and ordinary
limits remain unchanged; kernel/external/GPU/root workspace/merge and formal
Rust/host/file/backend/hard-memory gates remain open or unrun. The infinite-play
goal remains active and unachieved.


## Checked missing responses and one complete initial-entry return

The previous turn made progress by accepting six partial-bag programs. This
continuation reuses them in a new complete root-reachable hint index: 1,491,028
full states / 731 sources, 1,151 added facts. Independent complete source-row/
reachability/union checking and all-member plus 10,000-case differential filter
checking pass (22 false positives, exact SQL on possible hits). A separate
current-piece producer reproduces known certificate bytes and keeps one-call/
one-row exhaustion UNKNOWN. Three workers find L/J responses in 11,096,161 /
13,294,159 calls; T remains UNKNOWN at sixteen million. Six O/I/S/Z/L/J responses
pass full actual first-action, all-row/all-720-order, SQL/canonical acceptance
and both complete rejection controls.

A second index has 1,491,595 facts / 737 sources, adding 567 facts. Complete
structural/filter checks again pass (23 false positives). Fixed actual T first
placements give 34 distinct successful successors. Three workers try nine
placements with unchanged per-query limits: seven exhaust sixteen million calls;
codes 26/27 succeed after 1,260,729 / 6,207,323 calls. Both receive complete fresh
720-order/SQL/canonical/first-action acceptance and both full controls. The other
25 placements are explicitly unattempted after accepted responses are found.
Known-certificate, work/data-cap and invalid-move controls pass. Every old UNKNOWN
is retained separately from later certificates settling the finite claim.

Composition picks T code 26 and the other six checked responses. The 3,390-row
program covers all 5,040 full-bag orders; fresh complete actual replay, exact SQL
inclusion of 960 distinct leaves, canonical compiled Bend acceptance and both
full controls pass. Standard Boundary acceptance, strict enumeration and matching
disk census pass too. Separate monotone installation reaches 726 READY / 984,698
NEEDS and 651,291 edges, adding 960 edges, one program/attempt and zero states.
All former metadata/programs/edges/attempts/initial entry remain. Twelve old
selected programs reach this root; the earlier 718-program inventory's eleven
incoming count is corrected for the actual 725-program source. All 726 selected
roots still have exit witnesses, so selected closure remains empty.

The new table adds 1,839 states outside old U3, including its bag-zero root
already in B and 1,838 further intermediate states. Prior whole-corpus/union
exclusions do not transfer to this extension. Final independent source/receipt/
endpoint/preservation/closure audit and both file-by-file stage manifests pass;
ENTRY-RESPONSES.md binds their identities. Largest completed measured RSS is
170.61 MiB; aggregate/hard memory remains unproved. All search/ordinary limits
remain unchanged and at most three Game workers are used. There are no
unexpected failed checks in this increment; resource-limited branches remain
UNKNOWN. Game, laws/proofs, native adapters and pins are unchanged from c1adddb6;
prior ordinary 114-law/default/native evidence applies without rerun. Root guide,
RULES, SQLite and performance docs need no edit. No dependency is added or
kernel/external/GPU/root workspace/merge gate run. The full infinite-play,
guaranteed-entry, formal backend and hard-memory objective remains unachieved.


## Complete post-entry corpus and frozen-boundary union exclusion

The previous turn made progress by accepting a full 5,040-order entry-board
return in a separate 726-program checkpoint. This increment adds all fifteen
recently accepted component/full-root tables to U3, retaining every old ID and
reinstating old removals. Independent exact source-table union/census checking
passes: 2,308 added full states from 10,088 physical rows, for 1,662,252 states
and 740 sources. Actual empty init with bag 127 stays ID 719.

Four workers completely enumerate 146,128,560 actual Game moves and 3,094,595
within-corpus alternatives across 812 chunks. Three independent workers replay
every state, available current piece and all forty moves, requiring exact edge
sets/minimum move codes. Complete coverage passes. The first forty-second disk
closure slice ends PARTIAL_UNKNOWN with 40,849 active states and init retained;
its capped continuation finishes with every state removed. The provisional
queue is never treated as a winning certificate. Separate complete raw-import,
available-adversary-piece and earlier-rank checking passes, excluding every
nonempty closed subset of this exact corpus, not unrestricted Tetris survival.

A complete independently checked six-piece projection contains 115,967 states.
One scanner worker and one independent replayer cover every frozen B root in
241 shards, with 39,443,295 / 39,439,923 Game calls. Exactly 726 positive roots
match the full corpus's bag-zero interface. The six remaining first-S failures
are retained as corpus-relative search priorities, with actual O/I first-response
hints and current checkpoint/coverage identities. None is an entry-frontier root;
these hints are not complete suffixes or losing-game proofs.

Complete SQL-export/partition/projection and composed-rank checks exclude every
nonempty closed subset of the 2,648,106-state union with B. Earlier exclusions
were not transferred. The independent final source/receipt/coverage/union audit
and both streaming file manifests pass; ENTRY-CLOSURE.md binds their identities.
The 726-program checkpoint, its selected closure, target B and complete initial
entry remain unchanged. No worklist record or attempt is changed, and no game
state is marked losing.

Expansion command RSS is 76.28–82.02 MiB; full independent replay 65.27–173.94;
boundary scan 60.94–102.19; boundary replay 55.09–61.36. Three full-corpus replay
workers overlap one scanner/replayer; the combined Game count stays at most four.
Host SQL preparation/closure also runs; no aggregate/hard-memory or throughput
claim follows. Per-worker fifty-wall, closure forty-second slices and ordinary
ten-CPU/sixty-wall limits remain unchanged. Partial snapshots/logs are retained.

Game, public laws/proofs, maintained producers/checkers, native adapters and pins
are unchanged from 2612841e. Prior ordinary 114-law/default/native and actual-Game
fixture/corruption evidence applies without rerun; fresh full production replay
supplies this increment's new evidence. There is no new literal/kernel verdict
or formal Rust/host/file/codec/backend theorem. Root guidance, RULES, SQLite and
Game performance docs need no edit. No dependency is added; kernel/external/GPU/
root workspace/merge gates remain unrun. Safe closure and guaranteed entry from
actual empty init remain open; the full goal stays active and unachieved.


## Five S responses, two full returns and adverse-memory controls

The previous turn made progress by completing U4 and its frozen-boundary union
exclusion. This increment targets the six independently checked first-S gaps.
A separately identified root-reachable index has 1,492,185 full states / 740
sources, adding 590 facts. Complete source/reachability/union and every-member
filter checks pass, with 23 false positives among 10,000 differential cases.
Three workers find five complete S responses; one hits sixteen million calls.
All five pass actual first-action controls, every row/all 720 remaining orders,
exact SQL admission, canonical compiled Bend acceptance and both full controls.
They contain 3,118 rows; the six queries total 22,917,965 calls.

A second checked index adds those components, reaching 1,493,323 facts / 745
sources. Thirty-five per-piece queries for five roots yield 29 freshly accepted
six-piece components. Six choices remain UNKNOWN: five work caps and one fifty-
wall-second Z query. The latter's last progress retains at least 15,859,712 calls
and 138 complete provisional rows, with no trailing bytes. Its missing final
report/RSS footer is not reconstructed as a completed run. All originals remain.

Two roots have every current-piece response. Their composed 3,367 / 3,227-row
programs each pass fresh complete all-5,040-order actual replay, exact SQL leaf
inclusion, full canonical compiled Bend acceptance and both complete controls,
plus standard Boundary/strict/census equality. Separate monotone installation
reaches 728 READY / 984,696 NEEDS, 653,488 edges, two new accepted attempts and
zero new states. It adds 1,131 + 1,066 endpoint edges and preserves all old state
metadata/programs/edges/attempts/initial entry. Two old selected programs reach
the new roots, but all 728 still have exit witnesses and selected closure is zero.
All 38 accepted component/full/control tables add 4,870 states outside U4,
including two bag-zero roots already in B and 4,868 new intermediate states.
No old whole-corpus exclusion is transferred to this extension.

The original capped sixth-S query reaches 3,133.95 MiB RSS despite collection
every 65,536 calls, only 26 disk rows and 32,768 memo entries. Its 13,522,516 memo
evictions are retained adverse evidence. A no-terminal-memo variant explicitly
skips false rank-zero candidates and checks terminal membership directly. At
sixteen million calls it measures 142.33 MiB / 15.403 observed seconds, with the
same provisional spool and 367,217 evictions. A separate GC-only 4,096-interval
full control measures 120.33 MiB / 32.515 seconds and matches every recorded
search counter and spool. Both remain UNKNOWN; the smaller 8m control is retained.
These unpaired observations have different concurrent work, not universal speed
or hard-memory guarantees. The no-terminal-memo variant also reproduces a known
certificate in two calls and the 578-row S certificate in exactly 18,363 calls,
with byte-identical tables and full fresh actual/SQL/canonical/first-action
acceptance and controls. One-call/one-row UNKNOWN controls pass.

Final component/root/preservation/memory audits and all three streaming file
manifests pass; S-RESPONSES.md binds their identities and every unresolved choice.
The full-choice cohort's completed command maximum is 225.83 MiB, with one
killed worker's peak unmeasured. No adverse result is hidden. Game, public laws/
proofs, maintained native adapters/checkers and pins are unchanged from 1482da85;
prior ordinary 114-law/default/native and actual-Game corruption evidence applies
without rerun. No dependency is added. Existing work/wall/ordinary proof limits
and the combined four-Game-worker ceiling remain. Kernel/external/GPU/root
workspace/merge gates, formal Rust/host/file/codec/backend, safe closure,
guaranteed entry and hard memory remain open or unrun. The full goal is active.


## Alternate placements and strict supported-root target

The previous turn made progress with two full returns and adverse memory
controls. A fresh index adds 29 accepted current responses, two complete roots
and two positive controls: 1,497,058 full facts / 778 sources, 3,735 new facts.
Complete independent source-row/reachability/union and every-member/filter checks
pass (23 false positives in 10,000 differential cases, exact SQL on possible hits).
Seven no-terminal-memo retries each exhaust sixteen million Game calls; all
112m calls complete within unchanged per-query limits and remain UNKNOWN.
Completed RSS is 143.19–241.64 MiB, not a hard/aggregate bound or universal speedup.

Seven actual first-move partitions use 280 calls and identify exact successor
aliases. Three worker slots explore alternate ranks 1/2/3, with fixed first
placements and unchanged budgets, while fully checking positives before skipping
later queued alternatives. Fifteen queries run; twelve exhaust work, and three
accepted responses settle root-0 Z/T (codes 4/24) and root-2 I (code 6). They use
2,931,497 / 545,022 / 10,185,769 calls and 377 / 488 / 499 rows. Each passes actual
first action, every row/all 720 orders, exact SQL/canonical acceptance and both
full controls. Six queued alternatives are unattempted after acceptance, never
classified losing. All older attempts keep their statuses.

Composition with earlier accepted components yields 3,414 / 3,200-row full
programs. Both pass fresh all-5,040-order actual replay, exact SQL membership of
1,126 / 976 endpoints, canonical compiled Bend acceptance and both full controls,
plus Boundary/strict/census equality. Separate monotone installation reaches
730 READY / 984,694 NEEDS and 655,590 edges, adding two accepted attempts, 2,102
endpoint edges and zero states. All prior metadata/programs/edges/attempts/initial
entry remain. Five old selected programs reach new roots, but fixed-policy
closure remains empty with complete exit witnesses. Across all 43 recent
accepted tables, exact comparison finds 5,954 states beyond U4, including four
bag-zero roots already in B and 5,950 further intermediate states; the increment
beyond the previous accepted extension is 1,084. No old exclusion transfers.

The newly frozen strict supported-root target contains exactly the 730 source
READY bag-zero boundaries. Separate forward/reverse SQL equality, complete B
inclusion, ordered key export and integrity/identity checks pass. Exhausted
empty-board membership is true; actual init with bag 127 is not admitted. The
unchanged native Bend SQLite gate passes eighteen vendor identities, 168 fixture
and 568 finite new-target queries plus typed/transaction/reset/error controls.
No return into this target, closed safe set or initial-entry bridge is supplied.
This prepares closure-directed research with fresh target-specific suffix checks,
not reuse of old B positives/negatives as facts. ALTERNATE-RESPONSES.md and
READY-TARGET.md record exact identities and remaining obligations.

Final source/receipt/endpoint/preservation/strict-target audit and all four
streaming manifests pass. Alternate query RSS is 125.84–266.91 MiB. Combined Game
workers never exceed four, all query/canonical/ordinary limits stay unchanged,
and all resource-exhausted branches remain UNKNOWN. Game, public laws/proofs,
maintained native adapters/checkers and pins are unchanged from 4bf4c6f7; prior
ordinary 114-law/default/native and actual-Game corruption evidence applies
without rerun. The fresh native target check is separate finite evidence.
Root guidance, RULES and Game performance docs need no behavioral edit. No
dependency is added or kernel/external/GPU/root workspace/merge gate run. Formal
Rust/host/file/codec/backend, hard memory, certified safe closure and guaranteed
entry remain open. The full goal is still active and unachieved.

## Multi-root conditional predecessor bank

`PREDECESSOR-BANK.md` records a no-clear backward AND-join source with 63,003
separately checked conditional roots and 60,588 new distinct facts. The exact
composite bank reaches 69,847 states in 963 sources, with zero overlap with the
49,744 checked same-target negatives. Complete fresh actual/per-root canonical/
SQL/index checks pass in 62 three-worker ranges; the old bank is independently
rechecked in the fourth worker. A fresh externally capped producer reproduction
matches certificate bytes. Initial pilots without the wall wrapper remain
separate. Source admission is not initial reachability or inverse completeness.

`return_graph_all_rows` exposes the existing all-row constructive graph proof.
Blind statement review, the new older-row-omission mutation rejection, the full
115-law default suite and optional semantic bank gate pass. Empty lists assert
no root; neither the law nor the large compiled acceptance proves safe closure
or the host/decoder/backend bridge. Game, native/vendor/adapter sources and pins
are unchanged. No kernel/external/GPU/native integration/root Cargo/merge gate
is run, and no production optimization is promoted.

Cut-four/three/two initial regressions reproduce identical T27 bytes and six
uncapped UNKNOWNs. One raw J rank-three row still needs actual-prefix and full
acceptance before bank inclusion. A complete source audit distinguishes the
legacy index's deliberate rank-seven omission from all 730 underlying
rank-seven roots being ineligible for C. A host cell-phase audit excludes closed
fixed-seven-piece policies confined to the current rank-four hint lane only;
deeper and variable-duration lanes remain open. Next are component acceptance
and row-clearing predecessors. C and the selected boundary checkpoint remain
unchanged, and infinite play from empty is still unachieved.

## A literal captured J suffix and its actual opening

`J-RETURN.md` accepts the previously raw J rank-three component after actual
J4/O1/I10/S7. Its eight rows cover all six Z/T/L orders and three exact C leaves;
origin, all-order replay, exact SQL, canonical exact acceptance, both leaf
controls and a rebound forged-prefix control pass. A bounded rerun reproduces
the original spool and 3,760,976 calls while recovering its actual four-drop
prefix. Seven dependency states were already known; this adds one conditional
root, without settling the initial J UNKNOWN.

Two separately blind-reviewed literal example laws now ordinary-check the
actual four-record `GameHistory` from init and exact ReturnDag acceptance into
the three explicit exhausted boards. Typed literal rows/leaves/prefix records
match the captured data. The module joins the main proof entry. Three new J
mutation controls cover the first suffix response, a target leaf and the first
prefix drop. An older-row test added in the previous stage duplicated
`dag-skip-older`; the duplicate is removed while its protection remains. Totals
are 115 public / 27 example laws, 34 core / 75 spec mutants and 26 negatives.
Game, generic proof implementations, native/vendor/adapter sources and pins
are unchanged; kernel/external/GPU/native integration/root Cargo/merge gates
are not run. Full initial entry, target closure and infinite play remain open.

## Clearing sources fill a phase gap without closing entry

`CLEARING-PREDECESSORS.md` records bounded inverse clearing, actual forward
replay and all-current-piece disk joins. Empty-only seeds yield 6,081 rows,
including 212 rank-four phase-four roots. All 27 phase-zero C seeds yield
50,162 complete lower-rank rows before a rank-three offer cap; the remaining
work stays UNKNOWN. Parent height eight and 28-cell restrictions are explicit
search choices. Independent actual/SQL/per-root exact canonical/index checks
and both full leaf controls pass on both sources. With J's one new root, the
exact union has 122,701 facts in 966 sources and no overlap with 49,744 checked
negatives. Data/work/source/import caps remain unchanged.

The expanded bank admits all five phases optimistically at cut four, removing
the previous bank's counting obstruction. It supplies no geometric or safe
closure guarantee. All 245 phase-two current-piece queries at cut four and
245 at cut three stay uncapped UNKNOWN, with zero provisional positive rows;
the cohorts use 2,378,440 and 38,784,409 search calls. A fresh initial cut-two
regression retains identical T27 bytes, all 720 orders/65 leaves and six
UNKNOWNs. Full origin/SQL/canonical controls and an additional all-row exact T
check pass. J's reused component saves 176 calls without establishing a speedup.

The full default suite passes in 275.44 observed seconds, including the new
literal proofs and three J defects, with unchanged ordinary limits. The final
audit binds sources, exact union, complete cohorts, proof/review identities,
literal-data equality and unchanged C/checkpoint. Game/generic proofs/native/
vendor/adapter sources and pins are unchanged. Native/kernel/external/GPU/root
Cargo/merge gates are not run. Complete initial entry, certified safe closure,
hard aggregate memory and infinite play remain open; the full goal is active.

A final bound-data inventory finds 172 complete three-piece AND groups in the
capped 262,144-offer table. At that stage these were unmaterialized/unaccepted candidates, excluded from
the bank. The subsequent harvest below completes materialization and checking
without increasing generation caps.

## Complete capped-offer harvest

[PARTIAL-OFFER-HARVEST.md](PARTIAL-OFFER-HARVEST.md) accepts 172 complete parents
plus 441 dependencies with fresh all-row checks and exact offer bindings. The
union adds 137 distinct facts for 122,838/967; no negative overlap. All 245
phase-two continuation queries remain UNKNOWN. The final audit passes; model,
C target and selected checkpoint remain unchanged. No code or default proof
gate changes; first-bag entry and safe closure stay open.

## Mask frontier and literal T24 program

[FIRST-BAG-FRONTIER.md](FIRST-BAG-FRONTIER.md) records 204 fully checked sources,
1,104,934 distinct computed roots and 1,105,557 represented states with carried
dependencies. All 419 prior T27 states are present and no C-negative fact
overlaps. The old rank-three carry's transient ninth FD is retained as a
deviation; a corrected eight-FD stress control and all higher carries pass.
The inverse height/cell restrictions and every producer cap remain explicit.

Only actual T24/T27 openings match the frontier. [T24-RETURN.md](T24-RETURN.md)
adds an actual opening law and a compositional existential online Program law,
covering all 720 residual orders into 41 literal C states. Clean blind review,
full actual/SQL/exact checks, both full leaf controls, legal forged-opening
rejection and exact public-source binding pass. Original and reordered ground
proofs pass near the CPU limit; reordering has no measured gain. The compositional
public proof passes at 8.67 user plus 0.30 system seconds under unchanged limits.
The full default suite passes: 115 general/29 example laws, 34 core/78
specification mutations and 26 negatives, in 317.08 observed wall seconds.
Game, generic proofs, target and checkpoint remain fixed; all-seven initial entry, safe closure and infinite play stay open.

## Temporary merged-height expansion

[MERGED-HEIGHT.md](MERGED-HEIGHT.md) records mode-eight reproductions and the
mode-twelve frozen-child cohort: 119 complete commands, 114 identical positive
tables, five identical empty outputs and the same missing-mask UNKNOWN. Full
SQL comparisons agree on every offer and policy field. The 65,536-entry table
control and one actual height-nine merge/clear pass. No extra fact or speedup is
claimed. The raw capped-group inventory identifies 179,734 complete groups for
bounded recovery; they remain unaccepted. No public code or proof changes;
all-seven entry and safe closure stay open.

## Complete frontier tail recovery

[TAIL-PREDECESSORS.md](TAIL-PREDECESSORS.md) accepts all 179,734 completed raw
groups in 180 shards, with 504,742 freshly checked physical rows and full
actual/SQL/per-root exact/leaf controls. The independent source/coverage/union
audit adds exactly 179,634 states for a 1,285,191-state represented frontier,
with 100 previously known states and zero negative-bank overlap. The largest
shard is 5,360 rows. No discovery cap increases; row-one UNKNOWN and forged-
database controls pass. Higher-rank propagation and initial response checks
remain next; safe closure and infinite play stay open. Game, target, selected
checkpoint, general bank and all public proof/tool sources remain unchanged.

## Balanced predecessor scheduling and affected-mask propagation

[BALANCED-PREDECESSORS.md](BALANCED-PREDECESSORS.md) reproduces the original
mask-112 source-order table/counters/SQL offers, including zero T offers before
the cap. Interleaved scans accept 10,838/13,115 parent programs from old/expanded
child banks. Four/six/four higher-rank masks are propagated under unchanged
caps and fresh full acceptance; the independent unions add 30,301 distinct
states for 1,315,492 represented states, with no negative overlap. Fourteen
higher-rank commands are uncapped and every retained complete group is emitted.

The actual 280-first-drop census still matches only T24/T27; new S/Z-mask raw
parents do not match those actual first pieces. Seven actual selected O/I/S/Z
prefixes match accepted conditional roots, pending projected origin-bound
acceptance. Work/row UNKNOWN and forged-source rejection controls pass. All
public proof/Game/tool sources and selected checkpoint remain unchanged. Next
is bounded partition/join of the still-capped mask-112 offers; complete entry
and safe closure remain open.

## Complete retained mask-112 bucket/window joins

[BUCKETED-PREDECESSORS.md](BUCKETED-PREDECESSORS.md) reproduces the unpartitioned
control, then finishes all sixteen bounded windows and eight bounded joins.
All 103,350 complete groups are accepted in 104 shards; independent ordinal/
routing/join/source/root audits preserve all old capped offers. The core adds
84,873 distinct states, followed by 8,703 in the uncapped affected-mask cone.
All 116 new source tables / 912,424 physical rows / 965 complete range receipts
and exact union/negative checks pass; seven protocol/semantic controls pass.
The final frontier has 1,409,068 states. All resource caps are unchanged.

The fresh actual-first census still accepts only T24/T27. A full finite phase
audit confirms every represented state targets cell phase eight at this bag's
end; the following complete bag shifts to phase six by existing conservation.
Thus current-bag hint growth does not certify continuation from those leaves.
Next is complete exact-index integration plus canonical entry and concrete
boundary-continuation queries, with all-seven assembly and closure still open.
Game, public proofs/tools, C and selected checkpoint remain unchanged.

## Exact frontier hint integration and bounded entry queries

[FRONTIER-HINT-INDEX.md](FRONTIER-HINT-INDEX.md) makes the accepted frontier
usable by prefix search. The old 122,838 eligible facts and 967 source IDs are
preserved; 514 fully accepted sources produce a 1,501,615-state exact hint index.
Receipt-index imports and an independent raw-row construction agree in both
directions, the 1,409,068-state frontier census matches exactly, and negative
overlap is zero. The bounded catalog remains 1,104,192 bytes. A rebound wrong
source/row index is rejected. The artifact-local storage derivative preserves
projection bytes and the eight-source-FD cap in a 24-source stress control.

All 371 actual-game queries finish without work/row/wall exhaustion: three empty
entry cuts and two complete 25-boundary/seven-piece cohorts. They use 45,466,166
discovery Game calls across separately capped commands. Every entry cut finds
the same T24 bytes and leaves the other six pieces UNKNOWN; all 350 boundary
responses are UNKNOWN. Fresh complete actual-init/all-order/SQL/compiled Bend
acceptance and both leaf controls pass for T24. Work-one/row-one controls emit
no accepted root, including the retained unused row. The final source/input/work
audit passes after correcting a draft host-schema assumption; its failure log
is preserved. No initial coverage or safe closure is added.

The requested SQLite package remains locally vendored and passes all eighteen
current file identities. Its native adapter and prior finite native runtime
receipts are unchanged; there is no backend replacement or measured speedup.
Public Game/proof/checker/vendor/toolchain sources, C and the selected checkpoint
remain unchanged. Broader default/kernel/backend/root/merge gates are not rerun.
Next work must address missing complete responses and other-phase continuation;
larger conditional counts alone do not establish safe closure or infinite play.

## Literal phase-six J continuation from a T24 terminal board

[PHASE-SIX-CONTINUATION.md](PHASE-SIX-CONTINUATION.md) supplies two literal Bend
claims in `Examples/T24LeafJReturn.bend`. From exhausted columns
`[0,0,0,0,3,7,7,7,15,7]`, actual next J at R90/column 2 clears zero rows and
reaches the exact mask-63 state. A nonempty online program covers all 720
remaining orders and reaches one exhausted sixteen-cell board. The literal
proof uses 63 compositional programs / 192 edges, independently bound to the
fully accepted projected certificate. Clean context-free statement review
confirms the scope before proof generation; a context-inheriting review is
stopped and not counted. The initial ordinary check passes under the unchanged
ten-CPU/sixty-wall limits. It is not a kernel verdict.

The separate phase-six lane seeds all 82 matching C boards with an eighteen-cell
initial-boundary bound, covering both eight/eighteen-cell T24 leaf cases.
All 141 retained tables / 1,097,734 physical rows / 1,151 complete range receipts
pass fresh all-row actual/SQL/per-root compiled checks. Missing old compatible
positives are preserved with fresh checks. Exact source unions produce 415,956
phase-six states, adding 380,098 eligible facts to the unchanged old hint index
for 1,881,713 total states. Twenty-seven offer-capped scans remain incomplete;
the absent mask-125 source leaves rank seven UNKNOWN. A 155,400-call actual
boundary census finds only two rank-six response pairs, one at the stated T24
leaf, and no all-seven boundary. Complete concrete-boundary origin and all
residual-order acceptance are supplied for that J component only.

Compatibility, work/row UNKNOWN, wrong legal origin, broken available-response
and exact-index controls pass. The public runtime Game, generic proofs, C,
selected checkpoint, toolchain and SQLite implementation remain unchanged.
Other first draws at this boundary, other initial pieces, full continuing
closure and infinite play remain open. Optional kernel/external/backend/GPU,
root Cargo and merge gates are not rerun for this isolated proof/data change.

Final `make test` passes in 331.25 observed seconds, including the separate new
ordinary entry, all 34 core / 81 specification-certificate mutations, 26 negative
controls and unchanged finite runtime/integration checks. The three new controls
reject at the intended prefix, shared leaf and program proof sites after valid
baselines pass. Public source reproduction and exact literal/source/task/origin
audits pass. There are now 115 general and 31 example law declarations. Root
agent guidance, RULES and kernel PERFORMANCE were reviewed; their semantics and
historical measurements need no change for this literal proof addition.

## Boundary retries, taller late clears and finite hint filtering

[BOUNDARY-RESPONSE-REPAIR.md](BOUNDARY-RESPONSE-REPAIR.md) attempts the six missing
responses at the same T24/J boundary. Fixed cuts, no-cut current-bag queries and
fixed-first scheduling preserve the known J12 bytes; other pieces stay UNKNOWN.
Seventy response/control queries use 311,761,754 discovery Game calls under the
unchanged per-command caps. Work/time/cut misses are not unrestricted negatives.

The height-twelve rank-one pilot produces 35,124 freshly accepted programs in
35 complete ranges, adding 10,872 states beyond the old rank-one family.
Four have height-eight parents but actual temporary height-nine placements and
three-line clears. A full finite expansion-table audit and actual canaries pass.
The exact old-first union adds 10,871 eligible facts, reaching 1,892,584 states
and 1,623 sources, with zero checked negative overlap.

An independently audited four-MiB filter covers every indexed state. Equal-input
controls preserve Game work/results/certificate bytes while reducing exact SQL
hint lookups from 1,491 to 10. Filtered one-piece-cut retries reach the work cap
instead of the earlier time cap, but produce no new complete response. All seven
resource/semantic/filter controls and fresh complete J acceptance pass. The final
source/query/counter audit passes; no inverse-completeness or speedup theorem is
claimed. Public Game/proof/checker/vendor/toolchain code, C and the selected
checkpoint remain unchanged; the prior default pass is reused and optional/root
gates are not rerun. Complete initial entry and a certified closed set remain
open. Root guide, RULES, kernel PERFORMANCE and SQLite implementation docs need
no edit for this separate data/discovery increment.

## Complete retained taller two-piece input and all T24 boundaries

[TALL-TWO-PIECE.md](TALL-TWO-PIECE.md) extends accepted late-clear hints to the
two-piece layer using sparse row insertion. Finite insertion controls and exact
height-eight compatibility pass. Seven offer-capped pilots are completed in
56 bounded full-parent buckets; all finish within their limits. Independent input/routing/
source/group/root audits preserve all 1,835,008 old offers. The complete retained
family has 376,539 distinct roots; its raw union matches all known indexed
positives under the phase/cell/height predicates. This is not inverse completeness.

All 84 retained tables / 926,815 physical rows / 943 complete ranges pass fresh
actual/SQL/per-root compiled checks and leaf controls. Exact old-first unions
add 179,502 eligible states, reaching 2,072,086 facts and 1,700 sources with zero
checked negative overlap. Two draft host-audit mistakes are corrected against
actual piece-specific mask counts and independently counted source/index sets;
their logs/databases remain preserved. No witness or Game contract changes.

All 41 accepted T24 terminal boards are tested for all seven next pieces. The
287 queries use 766,777,172 Game calls without resource exhaustion, finding only
the same J12 response. Its complete concrete-origin/720-order/SQL/compiled
acceptance and both controls pass afresh. No boundary gets all-seven coverage;
missing fixed-cut responses stay UNKNOWN. Filter/resource/available-edge/routing
controls pass. These results guide the next strategy/target/completeness work,
rather than supporting another unchanged fixed-cut expansion as a survival claim.

Public Game/proof/checker/vendor/toolchain sources, C and the selected checkpoint
remain unchanged. The prior default-suite pass is reused; optional/default/root
gates are not rerun for this data/documentation increment. Root guide, RULES,
kernel PERFORMANCE and SQLite implementation docs need no edit. A nonempty
certified closed family and guaranteed entry from actual init remain open.


## Actual sprite support after the three maintenance passes

[ROW-SUPPORT.md](ROW-SUPPORT.md) adds four general Bend lemmas: assumption-free
OR overlay framing, normalized actual-merge full-mask inclusion in actual sprite
occupancy, its independent per-row formulation, and the corresponding actual
four-fuel reported-line bound. One accepted horizontal I example shows one-row
support inside a strictly larger four-row band. Runtime Game remains unchanged.
Fresh blind translation agrees; finite overlays/merges, typed overflow canaries
and eight focused mutants pass. Three literal omitted-premise negatives are
registered. Final `make test` passes in 392.352496 seconds, with 175 declarations,
151 mutants, 50 positive entries, 39 negatives, sixteen tooling-control groups
and every existing finite integration. Source/statement/mutation preservation
and review bindings pass the independent audit in ROW-SUPPORT.
This resumes inverse-completeness work; it does not establish safe closure or
universal entry from the empty board.


## Exact parent recovery after actual placement and clearing

[PARENT-RESTORE.md](PARENT-RESTORE.md) adds four general ordinary Bend laws:
disjoint overlay removal, actual live-merge removal, live normalized actual-clear
recovery and recovery from a specified actual successful play. The pure helper
inserts retained original full rows before erasing actual sprite cells. Runtime
Game, old statements and shared proof bodies remain unchanged. Fresh blind
translation agrees before proof construction; finite tests and typed canaries
include a normalized already-lost parent that nevertheless returns Played,
showing why liveness is explicit. Ten mutants and five literal negatives pin
the scope. Final `make test` passes in 430.312046 seconds with 180 law
declarations, 161 mutants, 51 fresh positives, 44 negatives, sixteen tooling
control groups and all finite integrations. Source/statement preservation,
review bindings and exact evidence audit pass. Metadata inference/enumeration,
safe closure and universal actual-init entry remain open.


## Complete finite clear masks for fixed placement metadata

[SUBMASKS.md](SUBMASKS.md) adds five general ordinary Bend laws for sound and
complete submask membership, exact general length, actual normalized clear-mask
coverage and at most sixteen game candidates. The game entry intersects actual
sprite rows and the placement band before enumerating. Empty/high-bit masks and
raw clipping remain covered. Fresh blind review precedes proof construction;
finite controls cover every support with at most four bits across all 32 rows,
and typed canaries include the tight vertical-I sixteen-mask case. Ten mutants
and four literal negatives pin the boundaries. The final `make test` passes in
470.149847 seconds: 186 declarations, 171 mutants, 53 positive entries, 48
negatives, sixteen tooling-control groups and all finite integrations. Independent
source/review/evidence audit passes. Full geometric/host inverse coverage, a
nonempty safe closed family and universal actual-init entry remain open.


## Complete factored geometric predecessor carrier

[INVERSE-GRID.md](INVERSE-GRID.md) adds five universal ordinary Bend laws:
actual successful-action catalog membership, live canonical shift membership,
static/actual mask-list equality, the sixteen-parent bucket bound and complete
geometric board-predecessor coverage under live/normalized/successful premises.
The parent-independent carrier has forty actions and twenty-four shifts and
can be visited one bucket at a time. Fresh blind review agrees before proofs;
finite controls cover 8,064 buckets, 446,880 raw plays and 6,330 exact recoveries. Ten
mutants and five negative controls pin the boundaries. Final `make test` passes
in 518.353129 seconds: 192 law declarations, 181 mutants, 54 positive entries,
53 negatives, sixteen tooling-control groups and all finite integrations. The
independent source/review/evidence audit passes. Game and old proof bodies
remain unchanged. This
does not retroactively complete restricted producers or turn UNKNOWN into LOSS.
Host traversal/admission/replay and bag inversion, nonempty safe closure and
universal actual-init entry remain open.


## Complete-state inverse carrier and exact draw/play gate

[INVERSE-STATE.md](INVERSE-STATE.md) adds five universal ordinary Bend laws for
the two previous bag masks, replay soundness/completeness, the sixteen-state
bucket bound and complete valid actual-predecessor coverage. Generation needs no
unknown parent and can be processed in small independent buckets. The pure gate
checks admission and actual draw/play, including exact full successor bag.
Fresh stripped review matches before proofs. Finite compiled controls cover
10,896 draws, 45,840 replays and 2,000 exact recoveries; twelve final typed canaries
pass. Eleven mutants and five negatives extend the retained controls. Draft
proof/control/canary diagnostics are retained and documented; no premise or cap
changes. The final default suite passes: 198 law declarations across 132 pure files, 192
mutants (34 Game / 158 specification), 55 fresh positive entries, 58 negative
controls, sixteen tooling-control groups and all existing finite integrations.
The independent source/review/evidence audit preserves every old claim, proof
body and mutation row.
Game and all old pure proof bodies remain unchanged. Host traversal/import/replay
correspondence, nonempty certified safe closure and universal actual-init entry
remain open. Prior restricted-producer UNKNOWNs are unchanged. The three
maintenance increments already completed remain the proof/tooling foundation;
this increment resumes the active inverse/safe-set research objective.


## Bounded complete-carrier host traversal

[INVERSE-TRAVERSAL.md](INVERSE-TRAVERSAL.md) adds a pure research API wrapper and
bounded streaming host traversal over the existing forty-action/twenty-four-shift/
two-bag carrier. Independent scalar and separate Game controls compare exact
finite streams; four actual worker partitions reproduce serial bytes. Durable
exports retain full U32 state words, and caps preserve UNKNOWN. No new public
law, engine or prior bank changes. Full default checks and the focused final target pass, retaining all 198
declarations, 192 mutants, 58 negatives and sixteen prior tooling groups, plus
39 new traversal controls. The old blank-diagnostic gate failure is retained
separately from its correct focused rejection and fresh successful full rerun.
All pure proof sources and Game remain unchanged; final source/evidence audit
binds the delivered bytes.
All 9,331 R board/current-piece queries complete and replay: 17,915,520 slots,
101,553,272 candidates and 1,371,962 edge occurrences. Of these, 531,668 are
collectively packed; 840,294 are globally gapped and excluded from actual-init
histories by the existing invariant. A checked external Bend height 20-to-empty
counterexample pins the missing packed-row premise in a rejected post-scan
bound. These are raw conditional occurrences, with no new Program-bank
admission, safe closure or universal initial-entry claim.
Safe closure and universal actual-init entry remain open; prospective parent
programs require complete independent admission before reuse.

## Complete inverse one-piece program admission

[INVERSE-PROGRAMS.md](INVERSE-PROGRAMS.md) records 1,179,937 checked rank-one
roots from the complete finite R carrier run. An independently checked union
adds 1,016,865 exact states, including 241,659 packed states. All old index
references remain usable. Seven representative one-step existential programs
also pass ordinary Bend checking. The reproducible actual-init T response
checks all 720 remaining orders into 41 R boards. Six first responses remain
UNKNOWN, including all four capped O-first shards. The full default Bend
suite passes with 16 added producer controls. The separate O/I pilot admits
195 rank-two parents, including 63 absent from the composite bank. A nonempty
safe family and universal actual-init entry remain open.


## Accelerated packed two-piece search

[RANK-TWO-SEARCH.md](RANK-TWO-SEARCH.md) records 282,392 completed reverse
queries and 358,722 newly admitted rank-two programs. The empty-board
response now covers I, T, L and J into R for all 2,880 corresponding
orders. The independently reconstructed union has 177 exact endpoints.
O, S and Z remain UNKNOWN. The phase-eight rank-two join adds no new
states beyond the prior index in its searched domain. Continuing safe
closure and universal entry remain open.


## Smaller hybrid two-bag frontier

[HYBRID-TWO-BAG-ENTRY.md](HYBRID-TWO-BAG-ENTRY.md) combines I/T/L/J from
the exact R lane with the original O/S/Z responses. All 930 first-bag
endpoints have checked programs into the original strict family, including
33 fresh components. Independently checked composition and a local
reflection repair reduce the second-bag frontier to 574,209 boards for
all 25,401,600 ordered pairs. 84 reachable roots have checked third-bag
returns. The direct held-bank census and priority R probes give partial
responses only. A nonempty closed safe family and eventual universal
entry into it remain open.


## Shared final placements

[TERMINAL-FRONTIER-FOLD.md](TERMINAL-FRONTIER-FOLD.md) checks all forty
moves for 953,016 exact final-placement states. All 930 revised
second-bag programs pass compiled Bend and independent full-order replay.
The policy still covers all 25,401,600 ordered pairs and reaches 487,963
distinct boards. The prior 84 checked third-bag roots remain reachable
and 25 more pass finite continuation checks. Weighted coverage is
562,829 ordered pairs with a checked third-bag program. Nonempty safe
closure and guaranteed entry into it remain open.


## Five-phase renewal suffix reuse

[RENEWAL-SUFFIX.md](RENEWAL-SUFFIX.md) freezes 1,922 broad-family continuation
roots and admits 531,370 one-piece programs into that exact target. All 40
local replacements pass paired full-order replay and improve coverage.
The complete exhausted-empty return joins this portfolio. Every endpoint
of that return is in phase eight, and 21 fresh phase-eight response
queries reach their limits. The exact frozen portfolio has empty closure.
The full safe-family and universal entry obligations remain open.


## Exact phase-eight two-piece bank and fixed-prefix counters

[PHASE-EIGHT-RANK-TWO.md](PHASE-EIGHT-RANK-TWO.md) checks all 21 pair masks
over the frozen phase-eight domain and adds 459,209 two-piece programs
into K. All 70 fresh current-piece queries finish within their bounds
and remain UNKNOWN for unrestricted play. Independent actual replay
checks 11,970 adversarial prefixes covering each opening of the 1,710
recorded phase-eight programs. Their first five decisions cannot be
kept if the player must reach K for all orders within that bag. Earlier
policy changes, closed safety and guaranteed safe entry remain open.


## Reflection extends phase-six destinations

[REFLECTED-RENEWAL.md](REFLECTED-RENEWAL.md) verifies 104 new broad-family
continuations over 524,160 next-bag orders. This raises phase-six
destinations from 119 to 223 and the whole candidate to 2,026 exact
states. Lazy reflected projection passes all 21 pair-mask controls
and needs no copied index. The 70 matched and 21 mixed first-piece
queries provide no complete response. Of the fixed-prefix counter
cases, 11,865 survive against the widened target and 105 are rescued.
The rescues give 71 complete two-piece programs rechecked in compiled
exact Bend. Fresh alternate counter prefixes cover all 105 affected
cases. The fixed return portfolio again has empty closure. A closed
safe family and guaranteed entry from empty remain open.


## Counter-guided fifth-move repairs

[FIFTH-MOVE-RENEWAL.md](FIFTH-MOVE-RENEWAL.md) verifies 225 six-order
continuations into K′ and repairs 221 recorded policies, including
119 reachable from the hybrid first bag. Paired full-order replay
checks 6,104 additional returns into K′ across the revised policies.
The direct checks verify 10,085 distinct three-draw obstructions,
with actual four-placement origins for all 11,970 recorded openings.
This rules out a return within one bag if the first four moves of
those policies stay fixed. Earlier choices and safe closure remain open.


## Counter-guided fourth-move repairs

[FOURTH-MOVE-RENEWAL.md](FOURTH-MOVE-RENEWAL.md) finds 49 exact
four-piece continuations among 10,094 prefix states. Replaying all
orders of 59 revised policies checks 3,516 additional returns into
K′ over the latest previous variants. Full one-bag renewal in this
cohort, safe closure and universal entry remain open.


## Third-move replies on the actual first-bag frontier

[EARLY-RENEWAL.md](EARLY-RENEWAL.md) checks 39,060 two-draw prefixes across
all 930 actual first-bag endpoints. The 45 revised whole-bag policies
verify 572 additional returns into K′. Both 70-query first-draw cohorts
remain unresolved for unrestricted play. Safe closure and universal
entry remain open.


## Phase-six bridge into the verified two-bag policy

[BRIDGED-RENEWAL.md](BRIDGED-RENEWAL.md) verifies four new phase-six
continuation roots and binds the older upper-rank bank to the enlarged
target. The J branch replacement preserves all 25,401,600 ordered
pairs and reaches 487,861 boards. Reusing checked roots and installing
the branch raises third-bag coverage to 752,028 ordered pairs.
Safe closure and universal safe entry remain open.


## Weighted third-bag coverage

[WEIGHTED-THIRD.md](WEIGHTED-THIRD.md) verifies 252 new continuation
roots and 1,331 final-move redirects. The complete two-bag policy
still covers all 25,401,600 ordered pairs. Checked third-bag coverage
rises from 752,028 to 2,323,376 pairs across 424 exact roots. Certified
safe closure and guaranteed safe entry remain open.


## Weighted fourth-bag continuation

[WEIGHTED-FOURTH.md](WEIGHTED-FOURTH.md) composes all 424 checked
third-bag programs and binds every endpoint count to independent
replay. The 253 new fourth-bag programs and 1,879 third-bag final
move redirects establish fourth-bag coverage for 920,328,548 triples.
Universal coverage and a closed safe family remain open.


## Five-phase returns and closure check

[FIVE-PHASE-RETURN.md](FIVE-PHASE-RETURN.md) composes 284 fourth-bag
programs and checks 246 fifth-bag continuations. Paired replay
verifies 2,500,013,243,586 covered five-bag orders ending at empty.
The 2,804-root candidate and 3,763-option menu eliminate to
empty in two rounds. Safe closure and guaranteed safe entry remain open.


## Exact empty-board return obstruction

[EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md) checks all 127 remaining
masks by two independent backward computations. All six- and
seven-piece winning layers for the empty target are empty.
The 240 positive rank-five states pass compiled Bend. Checked S/Z
prefixes reach those states from 75 actual fourth-bag endpoints.
A safe family with nonempty boards and guaranteed entry remain open.


## Exact small-board phase-zero return and new fifth-bag programs

[PHASE-ZERO-TARGET.md](PHASE-ZERO-TARGET.md) checks all 127 masks for
both small-board budgets. The rank-seven layers for the 53 destinations
are empty. Of the 63 reached roots with a checked first-draw response,
62 receive complete fifth-bag programs into the broader family.
Safe closure and guaranteed entry remain open.


## Compact fifth-to-sixth-bag handoff

[COMPACT-PHASE-ZERO.md](COMPACT-PHASE-ZERO.md) reduces the selected
fifth-bag output from 914 to 549 exact boards and checks a full
next bag at every output. The independently checked histograms
compose to 734,275 sixth-bag endpoints. The expanded recorded
menu has empty closure. Guaranteed entry and infinite play remain open.

The 32 highest-weight uncovered sixth-bag endpoints all pass full
seventh-bag checks. The reusable and new programs cover
929,417,490,673,044 six-bag prefixes for the next bag. The 4,404-option
menu still eliminates to empty.

The selected sixth-bag replacement reduces the seventh-bag handoff
from 490 to 351 boards. All 304 previously uncovered starts pass.
One reached fifth-bag board now supports every sixth- and seventh-bag
order. The 4,709-option menu eliminates to empty.

Independent replay and a disk-backed join check 386,005 exact
seventh-bag endpoints. Twenty-five new full eighth-bag programs
increase finite coverage on this frontier. The 4,734-program
menu still eliminates to empty. A 128-entry tail cache preserves
the selected fold bytes and reduces peak RSS on the frozen input.


## Complete third-bag handoff at one first-bag boundary

[COMPLETE-THIRD.md](COMPLETE-THIRD.md) reduces the selected second-bag
handoff from 812 to 436 endpoints. The 399 new programs cover every
second- and third-bag order after 128 first-bag orders. The exact
coverage census now checks third-bag continuation for 2,916,995
ordered pairs. The expanded 5,134-option menu eliminates to empty.


## Compact all-order opening from empty

[COMPACT-OPENING.md](COMPACT-OPENING.md) folds the first boundary
from 930 to 644 boards with exact checked second-bag continuations.
The reconstructed opening covers all 25,401,600 ordered pairs.
The 64 additional third-bag programs give complete third-bag
coverage for 3,253,310 selected pairs. The 5,199-option menu has empty closure.


## Three more complete third-bag handoffs

[SHARED-THIRD.md](SHARED-THIRD.md) checks 1,010 new third-bag
programs with four workers. The compact opening now reaches four
complete handoffs on 411 first-bag orders. The weighted frontier
covers 4,467,628 pairs through every third-bag order. The
expanded 6,212-option menu eliminates to empty.


## Complete handoffs at phases four and six

[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) checks 469 new
continuations and supplies a complete handoff from each of the
two phases previously absent after one pruning round. All five
phases occur among the nine starts that survive the first round.
The next round still eliminates every start.


## Exact return obstruction for the nine retained boards

[NINE-BOARD-RETURN.md](NINE-BOARD-RETURN.md) exhausts 635 mask
layers by dual inverse enumeration and empty-child induction.
All five rank-seven layers are empty, and a direct census
finds no first draw that can force return from a named start.
Larger targets and longer renewals remain open.


## Phase-two obstruction for the recorded height-two family

The phase cycle and empty-return obstruction exclude all
reachable height-one safe families. [LOW-BOUNDARY-RETURN.md](LOW-BOUNDARY-RETURN.md)
rules out closure of the larger recorded height-two family.
The checked upper layer for its required phase-two return
contains six boards of height three. All 331 candidate starts
and all 40,003 low-cell starts in the audited fourth frontier
are excluded from this exact one-bag return.


## Six exact phase-two returns and one reached conditional handoff

[SIX-PHASE-TWO-RETURNS.md](SIX-PHASE-TWO-RETURNS.md) verifies
every remaining start and shows that all six policies end in
the same two phase-zero boards. The phase-four analysis excludes
a full-bag handoff within the checked budgets. One actual
S-first branch reaches the six-board family and composes through
the sixth bag. Guaranteed safe entry and closure remain open.


## Mirror the phase-two family and verify a reached Z-first route

[MIRRORED-PHASE-TWO.md](MIRRORED-PHASE-TWO.md) checks both
orientations and exact inverse layers. The four phase-zero
destinations have exactly twelve in-budget full-bag starts.
The mirrored Z-first branch composes through bag six after
62,491 actual three-bag starts. Safe closure remains open.


Widening the phase-two return to twenty-two occupied cells adds
no winning starts. The budget-92 I-first suffix scan checks all 63
necessary masks and has an empty final layer. It excludes
guaranteed one-bag entry into the twelve-board target from every
board on the audited 336,365-board third-bag frontier.


## Redirect the last three moves of the opening

[SHARED-THIRD.md](SHARED-THIRD.md) preserves all earlier covered
prefixes and increases complete third-bag handoff from 411 to 459
first-bag orders. The rebuilt policy covers 4,676,672 two-bag
prefixes through every third-bag order. The maintained 16-node
search reproduces all decisions with lower per-command peak RSS.


## Select complete handoffs by their first-bag opportunities

[SHARED-THIRD.md](SHARED-THIRD.md) verifies 748 new third-bag
programs and reroutes the first-bag tail without reducing
earlier coverage. The revised opening supports every second-
and third-bag order after 644 first-bag orders. It has complete
third-bag continuation after 5,518,884 two-bag prefixes.


## Verify two handoffs for O-first and Z-first openings

[SHARED-THIRD.md](SHARED-THIRD.md) records 640 accepted third-bag
programs and complete continuation after 751 opening orders,
including 38 O-first and 36 Z-first orders. The weighted frontier
has 6,026,812 two-bag prefixes with complete third-bag continuation.
All two-bag orders survive. Safe entry and closure remain open.


## Recheck closure after the opening expansions

[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) verifies empty
closure of the expanded 8,077-option menu with a 38 MiB streaming
audit. Two inverse enumerators and an independent first-draw
replay exclude a one-bag return into the 14-board first-round
set. Larger families and multi-bag renewal remain open.


## Exclude return to the 14-board set at any horizon

[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) verifies empty
six-piece winning layers after I across all five phases at
full 20-row capacity. Choosing I first in each bag gives an
adversarial continuation against guaranteed entry to the exact
14-board set at any positive bag boundary. All 315 layers agree
with a separate five-bag calculation when restricted to its
budgets. A larger safe set and infinite play remain open.


## Check reached I-first continuations through bag five

[REACHED-I-FIRST.md](REACHED-I-FIRST.md) finds two reached
predecessors of a 36-board phase-two target. The checked
suffixes use 19 target boards with complete fifth-bag
programs. The full fourth-bag policies and the I-first
handoffs compose to 417,359,174,400 conditional five-bag
orders from empty. Safe closure remains open.


## Complete both reached fourth-to-fifth handoffs

[REACHED-I-FIRST.md](REACHED-I-FIRST.md) checks all 127 masks
for the same 36-board target, finding eight exact winners.
Two are reached after 115,013 three-bag prefixes. Their
compiled policies use 19 fifth-bag starts and cover every
order of bags four and five. A separate checked forward fold
completes the first start with a larger 401-board frontier.
Universal entry and safe renewal remain open.


## Check upstream entry into the eight phase-four winners

[UPSTREAM-EIGHT.md](UPSTREAM-EIGHT.md) verifies an I-first
exclusion across the audited second-bag frontier. An exact
singleton redirect changes 16 two-bag prefixes and gives a
checked S-first path through bags three, four and five.
The third policy covers every draw, while the compact
handoff through bag five uses the S-first condition.


## Widen the fourth-bag target by reflection

[UPSTREAM-EIGHT.md](UPSTREAM-EIGHT.md) verifies eight reflected
fourth-bag policies and their 22 fifth-bag programs. The
17-board union covers every fourth and fifth bag after 166,050
audited three-bag prefixes. The exact backward check and a
verified upper bound still exclude guaranteed one-bag entry
from the audited two-bag frontier. Longer entry and safe
renewal remain open.


## Exclude guaranteed entry to the 17-board target at any horizon

[UPSTREAM-EIGHT.md](UPSTREAM-EIGHT.md) verifies an empty
I-first upper layer at full phase-six capacity. The
adversary can therefore prevent entry to the target at
every possible bag boundary. Two-move inverse replay also gives a new
Z-first route under the same opening as the earlier S
route. Larger targets and safe closure remain open.


## Extend the two-board fourth-bag handoff through bag six

[SIXTH-BAG-HANDOFF.md](SIXTH-BAG-HANDOFF.md) accepts 1,342
new sixth-bag programs and verifies every order through
bag six after 54,782 three-bag prefixes. The expanded menu
retains one board after two pruning rounds and has empty
closure after the third.


## Verify reached phase-zero exits through bag seven

[PHASE-ZERO-EXITS.md](PHASE-ZERO-EXITS.md) admits 633 new
continuations. The two routes cover 55,794,215,340,864,000
seven-bag orders. The larger menu adds one first-round
survivor and still has empty closure after three rounds.


## Rule out entry to the 33-board closure candidate

[THIRTY-THREE-TARGET.md](THIRTY-THREE-TARGET.md) checks the
phase-zero and phase-two targets at full capacity. The only
phase-four predecessor of the phase-two targets lies inside
the already excluded phase-four target. Composing the
five cases rules out guaranteed entry at any bag horizon.


## Widen the exact phase-four start domain

[REACHED-I-FIRST.md](REACHED-I-FIRST.md) extends the 36-board
target's classification through 24 occupied cells. The
verified upper layer equals the same eight known winners,
so the wider budget introduces no additional starts.


## Complete the higher-weight phase-six handoff

[WIDER-I-RESPONSE.md](WIDER-I-RESPONSE.md) verifies 263 new
fourth-bag policies and every third- and fourth-bag order
after 5,345 two-bag prefixes. The new phase-six start
survives one closure round. The final fixed point is empty.


## Complete a fifth-bag handoff on the wider I-first route

[I-FIRST-FIFTH.md](I-FIRST-FIFTH.md) verifies 715 new
fifth-bag programs and complete continuation after
310,380 I-first three-bag prefixes. The enlarged 18-board
target still fails the full-capacity I-first check. The
larger recorded menu has empty closure after three rounds.


## Independently check whole-bag pruning ranks

[BAG-CLOSURE-RANKS.md](BAG-CLOSURE-RANKS.md) verifies the
rank certificate for 11,421 options at 10,430 starts.
The checker streams 16,329,238 endpoint edges and confirms
the three-round empty fixed point at 25.4 MiB peak RSS.


## Reuse the exact phase-two family in the closure catalog

[PHASE-TWO-READMISSION.md](PHASE-TWO-READMISSION.md) checks
1,302 new phase-eight policies. Six additional phase-two
starts survive two pruning rounds. The same audited
S-first route now has verified continuations through bag
seven. The third pruning round leaves the menu empty.


## Check arbitrary placements against the surviving catalog boards

[PHASE-FOUR-PRUNING.md](PHASE-FOUR-PRUNING.md) rules out
guaranteed entry to the seven second-round boards and safe
closure in the 49-board first-round set. At full board
capacity, the I-first response layer is empty for both
possible source phases of the seven-board target.

The full-capacity upper bound for all 15 phase-two boards
contains one phase-four start. Its policy passes compiled
Bend replay for all 5,040 orders. The phase-six obstruction
also blocks this singleton, so a reachable closed family
needs new phase-two and phase-four boards.


## Test both orientations for renewal

[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md) expands the
projection to 69 first-round survivors. Closure is empty.
Compiled Bend replay verifies both full-capacity handoffs
into the 18 phase-two boards. The full phase-six I-first
upper layer for the 20 phase-four boards is empty.

The nine phase-zero targets have exactly twelve full-capacity
phase-two predecessors. All twelve pass compiled Bend replay.
Binding them to the exact phase-four handoff and the earlier
I-first suffix exclusion rules out a guaranteed positive-time
return to the nine boards from empty.


## Expand the phase-zero target by six boards

[COMPACT-PHASE-ZERO-EXPANSION.md](COMPACT-PHASE-ZERO-EXPANSION.md)
finds the same twelve full-capacity all-order predecessors.
The I-first suffix admits two new checked states. Neither
adds a reachable start in the fixed fourth-bag frontier.


## Check fourth-bag responses into the widened phase-two target

[REACHED-PHASE-TWO-EXPANSION.md](REACHED-PHASE-TWO-EXPANSION.md)
finds five new S-, Z- and T-first replies on the audited opening.
The completed fourth-bag policies cover all orders from their
five roots. The full-capacity phase-four layer remains the same
two boards after widening the phase-two target to 22.


## Complete the reached phase-two routes through bag six

[REACHED-PHASE-TWO-SIXTH.md](REACHED-PHASE-TWO-SIXTH.md) checks
585 new phase-zero continuations. Both fifth-bag policies
end entirely at starts with a checked next bag. The larger
menu retains two additional starts after the first pruning
round and has the same empty fixed point.


## Complete a reached phase-zero handoff through bag seven

[REACHED-PHASE-ZERO-SEVENTH.md](REACHED-PHASE-ZERO-SEVENTH.md)
folds the sixth-bag tail and checks 371 new continuations.
One phase-zero start joins the first-round set. The second
round stays at seven and the fixed point stays empty.


## Test the seventh-bag board as a renewal destination

[SEVENTH-PHASE-ZERO-RETURN.md](SEVENTH-PHASE-ZERO-RETURN.md)
finds the same twelve all-order predecessors after adding
both orientations of the reached phase-zero board. Guaranteed
positive-time return to the enlarged target stays excluded.


## Complete the mirrored seventh-bag handoff

[REFLECTED-PHASE-ZERO-SEVENTH.md](REFLECTED-PHASE-ZERO-SEVENTH.md)
replays 368 reflected programs and checks 46 fresh policies.
Both orientations now reach a checked seventh bag on the
designated branches. The 53-board first-round set still
contains no closed family.


## Combine the five phases into an avoidance argument

[FIVE-PHASE-AVOIDANCE.md](FIVE-PHASE-AVOIDANCE.md) excludes
guaranteed entry into the 81-board union at any positive bag
boundary. Three alternate first-bag histories have checked
Z- or T-first second-bag suffixes into the phase-six slice.


## Compose an alternate all-order O-first opening

[ALTERNATE-O-OPENING.md](ALTERNATE-O-OPENING.md) checks the
complete first and second bags and a designated route through
bag four. The retained baseline covers more third-bag starts.
The mirrored phase-six handoff adds one first-round survivor.


## Widen phase six and repair two final first-bag moves

[PHASE-SIX-EXPANSION.md](PHASE-SIX-EXPANSION.md) checks all
orders into eight phase-six targets and extends the 85-board
avoidance argument. Two revised final moves improve the
retained opening by 1,672 checked third-bag prefixes.


## Complete the one-clear opening search

[ONE-CLEAR-OPENING.md](ONE-CLEAR-OPENING.md) checks 38 new
18-cell first-bag histories and a two-order O-first repair.
It adds a checked fourth-bag route through the phase-six
mirror. The expanded menu still has no closed family.


## Complete a fifth-bag handoff on the one-clear route

[ONE-CLEAR-FIFTH.md](ONE-CLEAR-FIFTH.md) checks 448 new
fifth-bag policies and completes the folded fourth-bag
Atlas. The 22-board phase-four check extends the avoidance
target to 87. The expanded menu has empty closure.


## Complete the reflected one-clear fifth-bag route

[REFLECTED-ONE-CLEAR-FIFTH.md](REFLECTED-ONE-CLEAR-FIFTH.md)
checks 443 reflected policies and 21 fresh continuations.
Both routes now cover every fifth-bag order after their
selected fourth-bag handoffs. The catalog has empty closure.


## Complete a sixth-bag handoff on the one-clear route

[ONE-CLEAR-SIXTH.md](ONE-CLEAR-SIXTH.md) reduces a reached
fifth-bag policy from 1,145 destinations to 582 and verifies
all 582 sixth-bag continuations. The sharded rank checker
confirms successive pruning rounds of 58, 7 and 0 live starts.


## Widen the phase-two ingress target and check two O-first responses

[ONE-CLEAR-SIXTH-INGRESS.md](ONE-CLEAR-SIXTH-INGRESS.md)
checks a 24-board phase-two slice and extends the all-phase
avoidance result to 89 boards. Two O-first fourth-bag
grafts are reachable under the audited opening. One has
complete fifth- and sixth-bag continuations.


## Complete a fifth bag from a new phase-four start

[PHASE-FOUR-ESCAPE.md](PHASE-FOUR-ESCAPE.md) compresses a
reached fourth-bag policy to 348 destinations and completes
every fifth-bag continuation. The first-round catalog grows
to 59 survivors and the 91-board avoidance target covers all
of them. The closure remains empty.


## Test four more phase-zero destinations

[PHASE-ZERO-ESCAPE.md](PHASE-ZERO-ESCAPE.md) verifies the
21-board target has the same twelve all-order predecessors.
O-first excludes the whole 348-board reached phase-two
frontier. A weighted replay tallies checked sixth-bag branches
through the 254 fresh fifth-bag policies.

## Complete an additional sixth-bag handoff and audit closure gaps

[PHASE-TWO-ESCAPE.md](PHASE-TWO-ESCAPE.md) verifies a reached
sixth-bag handoff after 11,719,725 four-bag prefixes. The new
phase-two start survives one pruning round. A conditional promotion
audit identifies shared phase-zero obligations for six other starts.

## Verify the phase-zero promotions and a seventh-bag route

[PHASE-ZERO-PROMOTION.md](PHASE-ZERO-PROMOTION.md) checks 1,244
missing continuations. Both phase-zero starts advance a pruning
round and six phase-two starts survive the second round. The
checked Z-first route now covers every fifth- through seventh-bag
order on 44,993,520 four-bag prefixes.

## Complete two eighth-bag handoffs

[PHASE-EIGHT-ESCAPE.md](PHASE-EIGHT-ESCAPE.md) checks both phase-eight
folds after targeted recovery and verifies every eighth-bag start.
The rank checker leaves 64, thirteen and zero starts, and the
101-board avoidance target includes all first-round survivors.

## Repair two phase-six frontiers and check ninth-bag coverage

[PHASE-SIX-ESCAPE.md](PHASE-SIX-ESCAPE.md) admits 828 new
continuations and verifies partial ninth-bag coverage on two
repaired branches. The widened 105-board avoidance target
contains all first-round survivors. The catalog still has empty closure.

## Complete the ninth bag using taller boundaries

[WIDE-BOUNDARY.md](WIDE-BOUNDARY.md) verifies all 170 missing
continuations and rechecks the complete ninth-bag branches.
The mixed-width rank checker admits four tall starts and verifies
successive live counts of 66, thirteen and zero.

## Recombine policies and complete a phase-zero handoff

[POLICY-UNION.md](POLICY-UNION.md) checks all 83 missing
continuations across two options at one reached phase-zero start.
Both options cover every sixth- and seventh-bag order on that
route. The catalog retains 67, thirteen and zero starts, with
the new first-round survivor outside the prior avoidance target.

## Check avoidance after adding the new phase-zero survivor

[POLICY-UNION.md](POLICY-UNION.md) checks 113 upper layers for
the 22-board phase-zero slice. The same twelve starts force a
phase-two handoff. All 67 first-round survivors are in the
106-board avoidance target.

## Complete two handoffs outside the 106-board avoidance target

[AVOIDANCE-ESCAPE.md](AVOIDANCE-ESCAPE.md) verifies all 276
missing continuations and covers every seventh- and eighth-bag
order on a branch from empty. The two promoted phase-eight
starts raise the first-round count to 69. Closure remains empty.

## Verify the wider phase-eight slice and bind the phase-six obstruction

[AVOIDANCE-ESCAPE.md](AVOIDANCE-ESCAPE.md) extends avoidance to
108 boards. All 69 first-round survivors lie in the widened target.
The previously checked I-first phase-six obstruction also covers
all six phase-six starts that survive the first pruning round.

## Add a checked phase-six target outside the avoidance slice

[PHASE-SIX-BOTTLENECK.md](PHASE-SIX-BOTTLENECK.md) folds the ninth-bag
frontier from 260 to 197 destinations and checks every continuation.
The catalog retains 70, thirteen and zero starts.

## Check I-first against the wider phase-six target

[PHASE-SIX-BOTTLENECK.md](PHASE-SIX-BOTTLENECK.md) verifies all 63
suffix layers and extends avoidance to 109 boards. I-first blocks a
handoff into the catalog’s seven two-bag phase-six starts.

## Compare destination sharing and verify two phase-six handoffs

[SHARED-PHASE-SIX.md](SHARED-PHASE-SIX.md) finds 28 shared destinations
for the two fixed prefixes and verifies every one of the 417 selected
continuations. The successive live counts are 72, thirteen and zero.

## Admit the first three-bag phase-eight starts

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) checks 746
I-first predecessors and finds two whole-bag winners. Each has
three checked bags. The catalog retains 74, fifteen and zero starts.

## Check the incoming bag and screen later reached boards

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) extends avoidance
to 113 boards and checks a disk-backed reachability screen. The
ninth-bag reachability pilot remains unresolved at its work caps.

## Replay histories from empty to both three-bag winners

[PHASE-EIGHT-THREE-BAG.md](PHASE-EIGHT-THREE-BAG.md) uses exact tilings
to reach both winners in eleven bags on specific histories from
actual init. Both reached boards retain three arbitrary continuation bags.

## Extend two reached phase-four branches through bag fifteen

[REACHED-PHASE-FOUR-ADVANCE.md](REACHED-PHASE-FOUR-ADVANCE.md) verifies
248 missing continuations and lifts the first-round count to 76.
Both histories through bag eleven extend through bag fifteen on
the audited draw prefixes. Closure remains empty.

## Verify avoidance for the enlarged phase-four slice

[REACHED-PHASE-FOUR-ADVANCE.md](REACHED-PHASE-FOUR-ADVANCE.md) extends
avoidance to 115 boards. I among the first two draws blocks handoff
from both reached phase-six parents even with the first piece fixed.

## Add two phase-four continuations from I-first branches

[I-FIRST-PHASE-FOUR.md](I-FIRST-PHASE-FOUR.md) verifies 663 new
continuations and extends four-bag coverage from each reached winner
to 864,360 two-bag prefixes, including 178,920 with I opening
the second bag. The catalog retains 78, fifteen and zero starts.

## Verify avoidance for 117 boards and cost the I-first branches

[I-FIRST-PHASE-FOUR.md](I-FIRST-PHASE-FOUR.md) excludes a guaranteed
handoff to the 28-board phase-four slice after I-first. The
cheapest fixed two-draw branch needs 18,225 new phase-two starts.

## Compact the I-then-O continuation workload

[COMPACT-IO.md](COMPACT-IO.md) cuts the projected phase-two workload
to 9,736, verifies 240 continuations and expands checked I-then-O
coverage through both next bags from ten to 18 of 120 orders.

## Finish the I-then-O branch with bounded parallel verification

[COMPACT-IO.md](COMPACT-IO.md) verifies all 9,496 remaining phase-two
starts with four workers. Full compiled Bend composition and an
indexed replay agree on all 120 I-then-O orders plus two additional
bags. The enlarged policy catalog has empty closure.

## Find 44 new three-bag phase-six starts

[RANK-FOUR-FRONTIER.md](RANK-FOUR-FRONTIER.md) certifies 44
new phase-six handoffs to the current phase-four slice. The
whole catalog has empty closure. Neither of the reached
phase-eight winners can reach the 12 new starts in range
within one bag.

## Check the first four-bag phase-eight family

[PHASE-EIGHT-FOUR-BAG.md](PHASE-EIGHT-FOUR-BAG.md) exhausts
the predecessors of the 44 three-bag phase-six starts and
verifies 321 new four-bag policies. The exact occupancy audit
rules out renewing this family through the stored four-bag
chains and an arbitrary fifth bag.

## Exclude renewal through the current phase-four slice

[PHASE-ZERO-RENEWAL.md](PHASE-ZERO-RENEWAL.md) checks an
836-board upper set at the complete 130-cell bound and
finds no matches in 429,078 stored four-bag endpoints.
Conservation and an exact I-first inverse exclude closure
that uses both current phase-eight and phase-four slices,
even with arbitrary legal placements.

## Exclude the wider phase-four target from all 44 phase-six starts

[PHASE-FOUR-WIDE-RENEWAL.md](PHASE-FOUR-WIDE-RENEWAL.md) checks
all legal placements of a fixed I, J, L prefix. None can reach
the required upper layer for the 183 phase-four candidates.
The streamed verifier uses about half the peak RSS of the
batch-reading verifier.

## Verify 12 five-bag starts and bound their incoming bag

[PHASE-ZERO-FIVE-BAG.md](PHASE-ZERO-FIVE-BAG.md) recovers
29 exact layers with partitioned inverse checking and
verifies the first 12 phase-zero five-bag policies. An
exact I, L obstruction excludes guaranteed entry into
these starts from phase-two boards through 122 cells.

## Classify phase-zero return through 140 cells

[PHASE-ZERO-RETURN-TIERS.md](PHASE-ZERO-RETURN-TIERS.md) rules out
guaranteed entry into the original 12 phase-zero starts at full
height. Reusing lower-tier layers gives a complete 140-cell search
and verifies 44 more policies that guarantee five bags. The
union of all 56 fails the I-first ingress test through 122
phase-two cells, so the cataloged route requires a 150-cell
phase-zero branch.

## Classify the 150- and 160-cell return tiers

[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md) excludes both
tiers and rules out closure through all 2,776 cataloged phase-four
boards when the phase-eight slice is restricted to the current 321.
The exclusion allows arbitrary legal placements between those slices.

## Exclude the current phase-eight target at full height

[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md) excludes
170- and 180-cell starts and completes the phase-zero predecessor
classification for the 321 phase-eight boards. The full-height
phase-two inverse and counterprefix replay exclude every guaranteed
handoff into the complete 56-board predecessor set. The adversary
can avoid the 321 from empty at every bag boundary, and no closed
policy can use a phase-eight slice contained in the 321.

## Complete the 126-board phase-six predecessor

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
checks all 82 previously unresolved phase-six starts. Each has
a one-bag policy into the 45-board phase-four target and three
checked bags in total. The expanded phase-six target gives an
additional route to test for four-bag phase-eight policies.

## Exclude the expanded phase-six handoff through 88 cells

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
records the capped full-height search and the exact 78- and 88-cell
searches. Both bounded searches verify every suffix mask after I and
find the full suffix layer empty. A guaranteed handoff to the expanded
126-board family requires a phase-eight start with at least 98 cells.

## Exclude the expanded phase-six handoff through 98 cells

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
verifies an I-first upper layer and exhausts the 24 surviving
preimages using two-draw prefixes. No phase-eight board through
98 cells can force a complete bag into the expanded 126.

## Verify four additional phase-eight starts at 108 cells

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
classifies the complete 108-cell tier and adds four checked policies.
All 86 new phase-six and phase-eight policies have exact compact
action encodings totalling 610 bytes. The augmented catalog still
prunes to the empty set.

## Verify 108 more phase-eight starts at 118 cells

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
classifies the 118-cell tier and checks all 108 new policies.
Together the two tiers give 112 new starts that can reach the
same 74-cell phase-four board in two bags. The exact three-bag
return through the four 108-cell additions is impossible, and
the 112-board union remains open. Independent compact-action
replay passes 433,440 orders and rejects 86 action mutations.

## Exclude the 74-cell return into all 112 new phase-eight boards

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
verifies the 3,399-board necessary first-I preimage at the complete
130-cell phase-zero bound. Old row inclusion rules out every
candidate as a two-bag descendant of the fixed 74-cell anchor.
The three-bag return from this anchor into the 112 is impossible.

## Exclude both phase-four anchors of the mixed 433-board family

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
checks all suffix masks for each anchor with an old-row constraint
at every inverse layer. From 74 cells I then L leaves an empty layer.
From 54 cells I then O does the same. The checked two-bag policies
from the 433 cannot be completed to a closed five-bag cycle by any
legal placements during the next three bags.

## Check compact action plans directly in Bend

[COMPACT-ACTIONS.md](COMPACT-ACTIONS.md) adds a standalone
research checker that traverses every legal order using only
the compact action plan and exact endpoints. All 86 plans
pass, and all 172 action and terminal-bag controls reject.

## Classify the 128-cell tier and recheck both anchors

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
adds 573 independently replayed phase-eight starts. Four
phase-zero policies can return into the expanded family, but
no phase-two board in range can force entry into them. The
54-cell prefix also remains an obstruction, and the updated
catalog still prunes to zero.

## Check compact action policies by bag mask

[COMPACT-ACTIONS.md](COMPACT-ACTIONS.md) verifies all 448
mask edges against exact reconstructed states. The folded
check matches full replay on the 86-plan test cohort and
also validates 495 additional compact phase-eight policies.

## Classify the 138-cell phase-eight tier

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
checks 1,890 new phase-eight policies, with no unresolved starts
at that tier. Forward search writes witnesses individually and
binds each witness's digest to its replay receipt. The larger
stored policy catalog still prunes to zero.

## Recheck both anchors against all 2,896 phase-eight boards

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
recovers a capped inverse layer in partitions and classifies
every phase-zero option for the 74-cell route. Its exact
four starts are unchanged, so the prior phase-two obstruction
still applies. The 54-cell route still fails after I then O.

## Classify the 148-cell phase-eight tier

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
checks 1,594 more phase-eight starts and completes that tier.
All new policies lead to the 74-cell anchor, and the 54-cell
obstruction still covers its full three-bag return range.

## Exclude closure within the original 45 phase-four boards

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
completes the 158-cell tier with zero winners and rules out
all three-bag returns from the two anchors. The independent
I/J/L prefix counterstrategies then exclude a guaranteed
handoff into the other 43 from all 126 phase-six predecessors.
Any closed family reached from empty needs a phase-four
board outside the 45.

## Exclude full-height entry into the four return starts

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
exhausts 22,646 first-prefix candidates and verifies that every
phase-two start fails the target. The next check excludes all
phase-zero starts through 90 cells for the 4,490-board family.

## Compare packed indices and fixed-size exact search memoization

[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)
records unchanged lookup answers and witness digests on the
paired workloads. Both alternatives increase observed process
RSS, and the search keeps the existing layouts.

## Exclude phase-zero handoffs through 100 cells

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks the 100-cell occupancy layer and its empty first-I
preimage. Area and retained-row constraints leave 591
cataloged phase-four candidates outside the original 45
for a return into the 4,490.

## Narrow the expanded return using hard-drop obstructions

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks 269,969 retained-row pairs using independent row and
column enumerators. A persistent cell blocks access to a hole
beneath it. Applying that condition leaves 476 cataloged
phase-four starts outside the original 45, down from 591.
For 54-cell starts the endpoint union shrinks to 482.

## Exclude phase-zero handoffs through 110 cells

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks the 233 first-I candidates through the complete bag.
All are excluded. A separate no-clear retention check shows
that none of those starts could follow any of the 22
remaining 54-cell phase-four boards after two bags. The
cataloged phase-four search now has 455 candidates outside
the original 45 for return to the expanded family.

## Narrow the expanded phase-four ingress from the 126

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks all 59,472 phase-six to phase-four pairs in the scoped
carrier. Hard-drop obstructions leave 258 possible targets
out of 472, including 242 outside the original 45. The
smaller carrier is ready for exact prefix replay.

## Recover five oversized 120-cell suffix carriers

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
binds the recovered rank-two carriers to 554 independently
verified partitions and to the earlier occupancy tiers.
A sorted disk merge restores the five carriers without
increasing the live search's row cap.

## Index the restored suffix carriers with packed column words

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
records matching answers on 1,807,404 probes per run across
the three restored children of the T/L/J suffix. The packed
lookup uses at most 257 MiB of peak process RSS, compared
with 475–649 MiB for the string baseline. The later Bend
replay reproduces the frozen fixture and verifies the first
T/L/J partition.

## Exclude 23 more 64-cell phase-four starts

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
audits eleven complete rank-three upper carriers. After
I/T/L/J in the third bag, the O/S/Z carrier has no
geometrically compatible board for 23 of 77 source
boards. The survivor set for this occupancy shrinks to 54.

## Exclude two more 64-cell starts by checkerboard parity

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
exhausts the O/S/Z carrier for both starts. Each of their
thirteen geometric matches requires zero clears through
eighteen drops and an even dark-cell count. Three T pieces
force an odd count. The 64-cell survivor set shrinks to 52.

## Exclude eight more 64-cell starts after I/L/J

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
audits 43 partitions for the four-piece O/S/Z/T suffix.
The 9,601-board carrier excludes eight of the remaining
52 starts after the third bag's I/L/J prefix.

## Prove canonical sprite colors and grid translation in Bend

`shape_checkerboard_counts` checks both color populations
for every packed orientation. `checkerboard_translation`
derives the color change from the parity of the offset.
The ordinary gate passes all four entries. Swapping the
color counts in an isolated mutation fails the T R0 case.

## Exclude four more 64-cell starts by parity after I/L/J

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
exhausts the O/S/Z/T carrier for four starts. Their eleven
geometric matches require an odd new dark-cell count, while
the seventeen drops with zero clears include exactly two
T pieces. Forty 64-cell starts remain.

## Exclude three 64-cell starts by restoring cleared rows

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
places the three late tetromino footprints in virtual rows
before compaction. The I/L/J prefix excludes two starts,
and I/J/S and I/J/Z both exclude the same additional start.
This leaves 37 candidates at 64 cells. Capped queries remain
open.

## Exclude the remaining cataloged starts at 64 cells

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
intersects the verified 120-cell upper with the 37
remaining sources. The sole source with any overlap
fails the two-bag obligation into its eleven surviving
destinations for every opening draw.

## Verify the unique 120-cell handoff

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
excludes 71 of the 72 budget-limited cases with verified
three-draw counterprefixes. The remaining start has a
293-node policy accepted by compiled Bend across 5,040
orders. Its ten leaves are in the checked phase-eight family.

## Exclude phase-two ingress into the five known handoffs

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks the new 120-cell board jointly with the four
130-cell handoffs. The I/L suffix layer stays identical.
Fresh third-draw replays exclude all remaining 9,751
phase-two starts, covering the full playable height.

## Prove the population balance for column compaction

`filter_column_count` proves that stable compaction removes
exactly the occupied bits selected by a row mask. The law
covers every column and mask. The ordinary gate passes
all four entries. Replacing the intersection with a union
in an isolated negative control fails at this law.

## Start the 130-cell reverse search

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
derives a required no-clear path to a new 130-cell handoff
for any successful 74-cell start. A packing screen keeps
all 221 candidates. The first fourteen verified suffix
masks support two prefix exclusions that leave 163 of
those starts.

## Narrow the 74-cell routes and prepare bounded root merging

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
audits the four-piece O/S/Z/T carrier. The row intersection
and clear-aware footprint check exclude 65 further starts,
leaving 98. The disk merge reproduces the 803,588-row
frozen carrier with 36.7 MiB peak process RSS.

## Recover the 130-cell forced-prefix upper set

The disk audit and merge recover 3,102,525 distinct
boards from 930 independently verified partitions
after the in-memory cap. The forward check of the
forced prefixes runs in bounded slices.

## Narrow the no-clear two-bag routes at 74 cells

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks the recovered carrier and the necessary two-bag footprint
with independent host implementations. Across the catalog,
81 of the 98 remaining starts at 74 cells are excluded.
The parallel compiled Bend replay completes the 82 priority
slices. Checking all six I/L/J prefixes leaves 2,443 possible
destinations for the same 17 sources. The full replay continues.

## Replay concrete two-bag routes to the 130-cell carrier

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
records forward and reverse hard-drop searches over 6,591 pairs.
Of those, 321 are excluded, 4,806 hit both caps, and 1,464
have concrete paths replayed in compiled Bend. The full prefix
scan resumes from its verified receipts.

## Check the all-order bag from the 74-cell route's destinations

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
excludes 2,306 of 2,316 candidate 130-cell destinations. Every
exclusion has an opening I obstruction replayed with reversed
move enumeration. Ten destinations remain open at four million
placements each. The intersection excludes 14 of the 17
remaining 74-cell starts. The compiled checker replays the known
120-cell positive policy across all 5,040 orders and rejects
three corrupted variants.

## Exclude the last cataloged 74-cell starts

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
uses compiled Bend to check all draws in bag one and permit
any continuation in bag two. Z excludes one remaining source
and I excludes the other two. Both placement orders reproduce
each result. The broader catalog still has 67 starts at 84
cells and 107 at 94 cells.

## Split the 84-cell routes and verify the first 140-cell layers

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
bounds the first two bags to at most one clear on a branch
reaching a novel handoff. The checked one-clear upper
keeps the 130-cell route open for 25 of 67 sources. The
remaining 42 require a no-clear 140-cell route. Two
enumerations agree on 36 partitions for the first four
single-piece suffix masks of that route.

## Recover the scoped 140-cell carrier and exclude 42 starts

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
uses source compatibility to shrink the inverse inputs.
All 386 partitions at ranks two through seven pass dual
enumeration. A disk merge recovers 422,626 distinct root
rows after the in-memory cap. The no-clear footprint check
eliminates the remaining route for 42 of 67 starts at
84 cells, leaving 25 still open.

## Check the scoped final bags and narrow the 84-cell routes

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks all 254 priority slices and runs the bounded final-bag
search for 27,521 destinations at 130 cells and 21,650 at 140.
With two-bag reachability at 140, this excludes 13 more of the
25 remaining starts. Twelve starts remain open, and the global
130-cell replay continues.

## Narrow the 84-cell tier to a single start

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks both possible clear counts together with compiled Bend
and separates final-bag opening budgets. Eleven of the last 12
starts are excluded. The remaining start has 21 possible
130-cell destinations. The next catalog tier has 107 starts
at 94 cells.

## Narrow the last 84-cell route and start the 94-cell tiers

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
narrows the single 84-cell start to five possible handoffs.
At 94 cells, the two-clear intersection and prefix replay
retain 39 sources and 27,557 destinations for the 130-cell
branch. The first four suffix masks at the 140- and 150-cell
budgets pass dual enumeration in 72 partitions.

## Join the three handoff tiers for the 94-cell catalog

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
records 795 independently checked partitions across the 140-
and 150-cell budget inversions. The 130-cell final-bag search
reproduces 27,046 exclusions and leaves 511 destinations.
Joining all three branches excludes 90 of 107 starts at
94 cells and leaves 17 open.

## Exclude the 150-cell branch and leave two 94-cell starts

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks the I/L/J opening, the whole final bag and the
two-bag mixed draw obligation. The 150-cell branch closes
for the 94-cell catalog. Fifteen of the last 17 starts are
excluded. The remaining two have 93 possible 130-cell
destinations and 73 at 140 cells between them.

## Use the five-handoff counterstrategy on the last three starts

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
replays the checked second-bag counterprefix and chooses only
suffix draws that keep every reply outside the exact known
winning layer. Both enumerations exclude the last 84-cell
start and one of the two 94-cell starts after an initial Z.
One cataloged start remains open.

## Exclude the last cataloged phase-four start

[EXPANDED-PHASE-ZERO-INGRESS.md](EXPANDED-PHASE-ZERO-INGRESS.md)
checks all 31 suffix masks after I then L in the second bag.
The exact layer into the 28-board handoff union has 52 states.
Independent row and column checks exclude each state from the
last 94-cell source. This completes the three-bag return
exclusion for the 2,776-board catalog and the 4,490 targets.
