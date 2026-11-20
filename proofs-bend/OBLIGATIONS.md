# Proof status and next obligations

## Exact target

For the canonical Rust 20x10 hard-drop engine, construct an online strategy
which, starting empty, never loses for **every** ordering of every seven-piece
bag. For each state in its invariant set and **every** permitted current piece,
choose a legal rotation/column **before any future draw is known**, such that
the complete successor (board plus bag state) remains in the set. Prove initial
membership, or guaranteed finite safe entry for every permitted draw sequence.

A finite online lookup format and certificate checker are supplied, with
conditional closure and finite-prefix safety theorems. No nonempty accepting
closed-set witness, initial membership certificate or achieved survival milestone
is supplied.

## Current claims

| Claim | Status and evidence |
|---|---|
| Dimensions are 20x10 and declared piece count is seven | Ordinary Bend checker: `Laws.standard_dimensions`, `Laws.standard_piece_count` |
| Empty board is not lost | Ordinary Bend checker: `Laws.empty_not_lost` |
| All seven piece constructors are available in a fresh bag | Ordinary Bend checker: `Laws.full_contains`, by complete case analysis |
| An exhausted bag offers every next piece after refill | Ordinary Bend checker: `Laws.exhausted_refills`, by complete case analysis |
| Every piece/rotation occupies exactly four cells | Ordinary Bend checker: `Laws.shape_cells`, all seven pieces and four rotations |
| Stored bottom offsets agree with occupied nibbles | Ordinary Bend checker: `Laws.shape_offsets`, all piece/rotation cases |
| Width is 1..4 and exactly the columns below width are occupied | Ordinary Bend checker: `Laws.shape_width` |
| Writing back the window just read preserves the complete board | Ordinary Bend checker: `Laws.window_round_trip`, every `Nat` column and arbitrary ten `U32` columns; writes at indices >=10 are identity |
| All O rotations produce the same complete placement outcome | Ordinary Bend checker: `Laws.o_rotation`, arbitrary board, remaining mask and column |
| Every placement extending past the right wall is rejected | Ordinary Bend checker: `Laws.right_wall`, all pieces/rotations and every offset beyond the first invalid column |
| Every packed shape matches the independent coordinate catalog | Ordinary Bend checker: `Laws.shape_geometry`, all 28 piece/rotation cases; J labels explicitly mapped |
| Full-row detection agrees with all ten occupied cells | Ordinary Bend checker: `Laws.full_rows_exact`, arbitrary boards and every `Nat` index; structural word-bit induction |
| Single-row collapse matches structural deletion in every physical column | Ordinary Bend checker: `Laws.collapse_column_exact`, `Laws.collapse_board_exact`, arbitrary words/boards and indices, including identity beyond row 31 |
| A column deletion loses exactly its selected bit; a full row loses ten cells | Ordinary Bend checker: `Laws.collapse_column_count`, `Laws.collapse_full_row_count`; physical structural count, full-row premise only for the ten-cell theorem |
| The actual trailing-zero scan equals the lowest occupied row, selects a set bit when nonzero, and skips no lower bit | Ordinary Bend checker: `Laws.clear_row_index`, `Laws.clear_row_selected`, `Laws.clear_rows_below`; arbitrary U32 masks, zero maps to 32 |
| Updating board and cached full-row mask by the same deletion preserves their agreement | Ordinary Bend checker: `Laws.clear_mask_synchronized`, arbitrary boards and indices; no full-row or reachability premise |
| With sufficient fuel, actual clearing exactly stably filters full rows, leaves none, counts them and conserves all other cells | Ordinary Bend checker: `Laws.clear_exact`, arbitrary raw boards/fuel with explicit physical-count <= fuel premise |
| Actual merge preserves all cells outside its common shifted spawn band | Ordinary Bend checker: `Laws.merge_changes_only_band`, arbitrary boards/raw shapes/indices; a frame theorem; later laws establish the band count, nonoverlap and four-cell addition |
| Merge into a board with no full rows creates at most four full rows, so the actual four-step clear is exact | Ordinary Bend checker: `Laws.merge_line_budget`, `Laws.placement_clearing_exact`; arbitrary raw shapes/indices, with no-prior-full-row premise |
| Optimized column height equals the highest occupied row plus one, or zero for empty | Ordinary Bend checker: `Laws.height_exact`, arbitrary U32 columns including overflow; 33 highest-bit cases with arbitrary lower bits |
| Every column of a non-losing board has height <=20 | Ordinary Bend checker: `Laws.live_column_heights`; `Limits.window_of_live` derives corresponding bounds for all window indices, including padding |
| Actual window placement is old cells OR the common-shift sprite; shifts are bounded by the empty-window value and are >=8 on live boards | Ordinary Bend checker: `Laws.placement_uses_common_shift`, `Laws.landing_shift_upper`, `Laws.live_landing_shift_bounds`; raw shapes covered; canonical cell addition/nonoverlap and discrete path/contact follow from later laws |
| Every canonical piece/rotation keeps all four sprite cells after the actual vertical shift | Ordinary Bend checker: `Laws.translated_piece_cells`, arbitrary input windows including overflow; sprite-only count; legal horizontal fit and live-board disjointness are established separately |
| Accepted draws preserve the board/current piece and consume exactly the requested bit | Ordinary Bend checker: `Laws.draw_effect`, `Laws.accept_present`, `Laws.other_piece_preserved`; arbitrary boards/masks, with nonempty/present premises for acceptance |
| Absent pieces are rejected from nonempty bags; exhausted draws equal fresh draws | Ordinary Bend checker: `Laws.reject_absent`, `Laws.draw_refills` |
| No-full-row clear is identity; successful play reports at most four lines | Ordinary Bend checker: `Laws.clear_no_full` (premise on `Game.full_rows`), `Laws.play_line_bound`; exact row-removal/count correctness is established by subsequent clearing laws |
| Every opening piece/rotation has a safe column-zero drop, four cells, zero lines and six bag members | Ordinary Bend checker: `Laws.opening_drop`, explicit state witnesses; one turn only |
| Loss is exactly any occupied bit in rows 20..31, and play classifies after clearing | Ordinary Bend checker: `Laws.loss_matches_ceiling`, `Laws.clear_before_loss`; pipeline shares the game's merge/full-row/clear primitives |
| Reject false/open/unsafe claims, insufficient fuel, repeated pieces, forged histories and false closure | Nine negative controls in `make test`; inputs and diagnostics retained in `artifacts/` |
| Reject broken geometry, bag updates, clearing and loss behavior as well as existing geometric defects | Thirty-three isolated core mutations and fourteen certificate/spec mutations, each with a passing pre-mutation control, rejected by relevant proof contracts in `make test`; details in `RULES.md` |
| Packed game behavior on tested cases | Finite JS-backend comparison against an independent cell oracle: 896 bag cases, 32,599 placements, 10,000 trace steps |
| Native and JS behavior on benchmark trace | Empirical checksum and top-out-count comparison in `make bench` |
| Kernel recheck | Unrun: upstream requires Lean 4.34.0 or prebuilt `BENDTT`; neither available at setup |
| Additional skill lawcheck/broad mutation/statechart tools | Unrun: extra tools are not installed; targeted local mutations do not replace these checks |
| Native exhaustive/differential game coverage and GPU behavior | Unresolved; benchmark trace agreement is narrower than the JS oracle suite |

The checked source is this directory plus the compiler pinned in `toolchain.env`.
Successful commands do not certify any module, predicate or transition absent
from the stated laws. Coordinate catalog correspondence, bag step behavior and
ceiling loss now have explicit proofs, as does exact clearing with sufficient
fuel, and the four-step budget for normalized inputs. Canonical final-sprite
nonoverlap, legal four-cell addition, successful board/bag subset preservation,
whole-play/history conservation, parity and cycle counting are established.
Named-piece no-repeat and complete-bag exactly-once accounting are established;
continuous epoch concatenation is proved; game-to-bag trace projection is proved; automatic epoch partition remains separate. The
pipeline theorem shares spatial primitives with the executable, so it is not
complete independent engine verification. See `RULES.md` for exact quantifiers,
proof dependencies and limitations.

## Canonical source correspondence

Source inspected: clean Tetris Atlas `main`,
`d3c22f6d6ae6425f4952063235b57966c46a1208`.

| Rust source | Bend representation | Remaining obligation |
|---|---|---|
| `crates/tetris-game/src/config.rs`, `StandardTetris` | Fixed 20x10 dimensions, seven constructors | Formal configuration correspondence |
| `tetris.rs`, `TetrisPiece` and `tetris_piece_data` | Same O/I/S/Z/T/L/J order; geometry-named constants in `Game.shape` | Coordinate model correspondence, metadata and O symmetry proved. Formal bridge to Rust source, including its J labels, remains open |
| `TetrisPieceBagState::{contains,remove,fill}` | Seven-bit membership mask, consumption at `draw`, refill when exhausted | Exact accepted/absent/refilled step behavior proved for arbitrary masks. Whole-sequence bag invariant and formal Rust phase correspondence remain open |
| `TetrisBoard::{apply_piece_placement,clear_and_collapse_rows,is_lost}` | Column hard drop, bounded clear then overflow test | Ceiling, sequencing and exact Bend clearing after normalized-input merges proved. Final nonoverlap and whole-play/history conservation are proved; next-step contact is now established in Bend; the formal Rust bridge remains open |
| `TetrisGame::{draw_piece,apply_placement}` | Environment chooses the draw; policy receives `Turn`; `TopOut` stops play | Relate the pre-draw `State`/post-draw `Turn` phases to Rust's current-piece/RNG state |

The environment may choose any remaining piece, encompassing every bag ordering;
there is no probabilistic argument. There is no hold or future-piece field.
The core's internal constructors/helpers are not a validator for arbitrary
external data. Initial board/bag validity and successful board/bag subset preservation are now
established. Named-piece complete-bag accounting is proved; automatic epoch partition and formal Rust correspondence remain
distinct obligations. The finite checker validates every listed node.

## Next useful work

1. Integrate the established discrete descent path and local next-step contact
   with the full formal Rust correspondence. Canonical support, legal four-cell
   addition and exact clearing/conservation are established in Bend.
2. Automatically partition continuous bag traces into complete epochs and a
   final prefix. Exact game-to-bag projection, named-piece
   full-bag/prefix accounting and continuous refill concatenation are proved. Seven-bit
   preservation, full-bag length and exactly-once counts are established.
3. Prove correspondence to the canonical Rust engine and extend native backend
   differential coverage beyond the benchmark traces.
4. Expand beyond the rejected 70-state five-bag return seed using the exact
   existential controllable predecessor (see `FIVE-BAG.md`). Fixed-policy predecessor exactness, finite certificate checking and conditional
   closure/prefix safety are established, without a nonempty accepting witness.
5. Supply a concrete closed-set witness and checked init membership or safe entry
   (M3). A conditional theorem assuming that witness is not the witness.

The requested sequential implementation is recorded in `PROGRESS.md`.
Full-row mask, collapse and complete clearing with sufficient fuel are now
established, including stable compaction, exact counts and cell conservation.
Four-row fuel adequacy after normalized-input merging is now established
independently of the reported count. Concrete online-policy construction and automatic bag-epoch partition are next; successful board normalization and no-loss preservation are now
established, and seven-bit bag subset preservation is also established. Named-piece prefix/full-bag counts are established; continuous concatenation is established, while continuous projection from board-evolving histories is established; automatic
epoch partition remains separate.
The runtime remains byte-identical to `167ef832`.

`sparse_piece_cells` establishes exact four-cell support after legal horizontal
insertion for every canonical piece/rotation and every input window. The proof
checks clipped window slots are zero and connects actual fixed-field writing to
structural physical counting. It does not yet establish nonoverlap, four-cell
addition to the old board or maximal landing. `merge_union` also connects actual placement to whole-board OR with that sprite,
for arbitrary raw boards, shapes and columns; it does not assume disjointness.
`initial_board_valid` and `successful_board_preserved` establish the initial and
successful-successor board contract, with no existence-of-safe-move claim.
The initial and successful draw/play bags preserve their seven-bit subset range.
This is not yet a whole-history bag theorem or an existence-of-safe-move claim.
`draw_removes_one` establishes exact one-bit decrease for accepted draws after
refill, using structural counting, for arbitrary raw masks.
Whole-epoch count, the seven-draw bound and seven-draw exhaustion now lift actual
accepted draw steps to bag-only histories. Per-piece exactly-once accounting
is established; continuous concatenation is established; full-game bag-trace projection is proved; automatic partition remains separate.
`landing_sprite_disjoint` proves final canonical sprite nonoverlap on all live
boards, independently of normalization or reachability. It permits clipping;
discrete path clearance and next-step local contact are established separately.
`legal_merge_adds_four` now establishes exact four-cell pre-clear addition for
arbitrary live boards and legal canonical placement, using the executable union.
`successful_play_conserves_cells` now connects actual successful play to
`cells_after + 10*lines = cells_before + 4`, from live normalized inputs.
`game_history_conserves_cells` establishes whole successful draw/play history
balance and derived successor validity, without promising successful extension.
`new_game_cells_even` establishes even physical cell counts after any actual
successful new-game history, as a necessary reachability condition only.
`same_board_bag_cycle_multiple_five` establishes the necessary five-bag count
for a supplied successful same-board return of length `7*bags`. It does not
assume/establish actual bag-boundary alignment or construct a return witness.
`state_equality_exact` supplies soundness and completeness of the structural
whole-state comparator needed by finite certificate membership/lookup.
Finite selected-policy predecessor exactness and certificate-to-closure/prefix
soundness are now established, with initial membership an explicit premise of
the new-game corollary. No actual nonempty accepted certificate is supplied.
The fixed lookup uses only visible turns; illegal draw prefixes stop vacuously.
Existential online predecessor exactness and all-40-action catalog coverage are
now established. The checker preserves forall-current-piece/exists-response order
and still needs a concrete closed family and a selected policy witness.
Discrete descent-path nonoverlap and four-cell retention now cover every shift
from staging through landing on live boards at legal columns.
Canonical local blocking contact is now established at the immediately next
downward step, completing the discrete clear-path/stop characterization.
Named-piece prefix no-repeat and complete full-to-empty exactly-once accounting
are established, including derived length seven, for arbitrary supplied batches.
Complete batch histories now concatenate into actual continuous accepted draw
runs through automatic zero-mask refill. The converse partition/extraction theorem
is not claimed.
Complete initial-state validity and valid-state preservation through actual
successful board-evolving histories are now established, including bag range.
This remains conditional on a successful trace, not extension/survival.
Exact successful-play mask equality and projection of actual game histories
to continuous accepted bag traces are now established. Automatic epoch partition
is not claimed.
Two concrete 35-piece/14-line empty-board returns are checked for fixed canonical/
reverse orders. Their 70-state seed is formally rejected by existential online
predecessor at init; neither an accepted Atlas nor M2/M3 follows.
The same fixed visible-turn table now has a checked unbounded-repetition
theorem for either of two fixed periodic streams, with 35n actual successful
plays and 14n lines. It allows neither arbitrary order switching nor arbitrary
bag permutations, and its all-order seed remains rejected.
All 79 public laws/imports plus ten examples, 33 core mutations, fourteen certificate/spec
mutations, nine rejection controls and the unchanged JS oracle pass. Runtime
source and previously unrun optional gates remain unchanged.

## Validation boundary

Local ordinary proof checking, negative controls and the JS oracle suite passed
on Bend 2.0.40 / Bun 1.3.9. Native timing/checksum results are in ignored
`artifacts/bend-bench/`. The initial extended baseline on Apple M1 Pro,
macOS 26.6.2, Apple clang 21.0.0, single CPU thread/GPU off, measured five runs
of 10,000,000 attempts at 0.263070, 0.258995, 0.257651, 0.261028 and 0.256709
seconds; median throughput was 38.61 million attempts/second. Each matched the
JS workload result `1480284194 562830` (checksum and top-outs). This fixed-cycle,
columns-0..6 workload resets after top-out and establishes only an initial
throughput baseline. The retained JSON includes exact source SHA-256 identities.
Fresh pinned bootstrap and repeat bootstrap, shell/Python syntax checks and the
complete Git diff whitespace check also passed.

The refinement on `perf/bend-kernel` adds six geometric/transition laws while
retaining all starter laws and the ten-word board. `PERFORMANCE.md` records the
new paired measurements and rejected representations. During that experiment,
the original worktree was unchanged. The performance experiment is empirical; its eleven accepted laws
describe its original proof coverage.

The rule-proof extension on `feat/bend-rule-proofs`, based at `167ef832`, adds
eleven laws, for 22 total. The game core is byte-identical, SHA-256
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
Fresh pinned bootstrap, all 22 laws/imports, three original rejection controls,
eleven isolated mutations and the unchanged JS oracle suite pass. Mutation
development exposed a generic helper normalization failure ahead of the intended
absent-piece check; the harness now
copies the full closure, checks each original entry first and uses a concrete
absent-piece control. Rejected attempts remain in ignored artifacts. Python
syntax and Git whitespace checks pass. No performance rerun was performed for
this proof-only change. `RULES.md` describes the exact new claims and open gaps.

At the isolated experiment/proof stage no Rust files/manifests changed and no
merge was performed; root Cargo gates were not run at that stage. Remote CI,
the kernel recheck and the extra skill tools remain unrun. No survival milestone
is claimed.

## Integration into the primary Bend worktree

Kernel commit `167ef832` and rule-proof commit `4b7b0f6e` are consolidated into
`feat/tetris-proofs-bend` in `tetris-proofs-bend`, with the same game digest above.
The separate rule-proof worktree is retired; its branch history is retained.
Its ignored evidence and integration logs are preserved under the primary
worktree's `artifacts/integrated-rule-proofs-4b7b0f6e/`. The kernel experiment
worktree and its timing evidence remain intact. Initial commit `0dd1be04` remains
the benchmark baseline. No proof, runtime, toolchain or validation policy changed
during consolidation; the scoped `AGENTS.md` remains applicable without edits.

Pre-merge default workspace gates passed on the integrated Rust sources:
`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace --no-fail-fast` (including doctests), and
`RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps`.
Clippy and rustdoc emitted permitted long-running constant-evaluation progress
warnings for existing codec graphs; both exited successfully. No Rust source or
manifest changed. Rust/Bend performance benchmarks were not rerun for this
consolidation; the prior measurements remain the performance evidence. The
optional BendTT, external skill-tool and remote-CI gates remain unrun.

The consolidated Bend validation remains `make test`: 22 laws/imports, three
negative controls, eleven mutations and the existing 896 bag cases, 32,599
placements and 10,000 trace steps. No new mathematical claim is introduced.
