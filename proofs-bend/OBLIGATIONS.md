# Proof status and next obligations

## Exact target

For the canonical Rust 20x10 hard-drop engine, construct an online strategy
which, starting empty, never loses for **every** ordering of every seven-piece
bag. For each state in its invariant set and **every** permitted current piece,
choose a legal rotation/column **before any future draw is known**, such that
the complete successor (board plus bag state) remains in the set. Prove initial
membership, or guaranteed finite safe entry for every permitted draw sequence.

No policy, witness set, certificate checker or survival theorem is supplied yet.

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
| Reject false equations, open laws and unchecked recursion | Three negative controls in `make test`; inputs and diagnostics retained in `artifacts/` |
| Reject broken cells, offset, width, window write and bounds | Five isolated core mutations rejected in their corresponding laws by `make test` |
| Packed game behavior on tested cases | Finite JS-backend comparison against an independent cell oracle: 896 bag cases, 32,599 placements, 10,000 trace steps |
| Native and JS behavior on benchmark trace | Empirical checksum and top-out-count comparison in `make bench` |
| Kernel recheck | Unrun: upstream requires Lean 4.34.0 or prebuilt `BENDTT`; neither available at setup |
| Additional skill lawcheck/broad mutation/statechart tools | Unrun: extra tools are not installed; five targeted local mutations do not replace these checks |
| Native exhaustive/differential game coverage and GPU behavior | Unresolved; benchmark trace agreement is narrower than the JS oracle suite |

The checked source is this directory plus the compiler pinned in `toolchain.env`.
Successful commands do not certify any module, predicate or transition absent
from the stated laws. The geometric laws constrain cell count, width and stored
offsets, but do **not** establish the full canonical catalog, hard-drop maximality,
line clearing, bag consumption or preservation of valid states. Changes to those
uncovered properties can still leave every current law true.

## Canonical source correspondence

Source inspected: clean Tetris Atlas `main`,
`d3c22f6d6ae6425f4952063235b57966c46a1208`.

| Rust source | Bend representation | Remaining obligation |
|---|---|---|
| `crates/tetris-game/src/config.rs`, `StandardTetris` | Fixed 20x10 dimensions, seven constructors | Formal configuration correspondence |
| `tetris.rs`, `TetrisPiece` and `tetris_piece_data` | Same O/I/S/Z/T/L/J order; geometry-named constants in `Game.shape` | Cell count, encoded offsets, width and O outcome symmetry proved; full shape/rotation correspondence to Rust, including J's labels, remains open |
| `TetrisPieceBagState::{contains,remove,fill}` | Seven-bit membership mask, consumption at `draw`, refill when exhausted | Prove consumption, exactly-once-per-bag and refill timing for all masks |
| `TetrisBoard::{apply_piece_placement,clear_and_collapse_rows,is_lost}` | Column hard drop, bounded clear then overflow test | Prove legal placement, drop maximality, clear correspondence and loss agreement |
| `TetrisGame::{draw_piece,apply_placement}` | Environment chooses the draw; policy receives `Turn`; `TopOut` stops play | Relate the pre-draw `State`/post-draw `Turn` phases to Rust's current-piece/RNG state |

The environment may choose any remaining piece, encompassing every bag ordering;
there is no probabilistic argument. There is no hold or future-piece field.
The core's internal constructors/helpers are not a validator for arbitrary
external data. Initial-state validity and invariant preservation need proofs
before any certificate can rely on that representation contract.

## Next useful work

1. Establish the admitted board/mask invariant, including overflow normalization
   and absence of complete rows before a placement; prove initial validity.
2. State and prove bag consumption/refill and the board transition invariants.
   Extend law coverage and negative controls to full shape geometry, clears and landing heights.
   Use the established shape facts and window round-trip; the missing landing and
   clear lemmas must relate the optimized window operation to physical cells.
3. Prove correspondence to the canonical engine, keeping model equations and
   machine-word arithmetic aligned. Extend native backend differential coverage.
4. Define the online policy and finite certificate format; prove that checker
   acceptance implies every required legal successor remains in the set (M2).
5. Supply a concrete closed-set witness and safe empty-board membership/entry
   argument (M3). A conditional theorem assuming that witness is not the witness.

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
new paired measurements and rejected representations. The original worktree is
unchanged. The performance experiment is empirical; the eleven accepted laws are
the precise extent of new ordinary-checker proof coverage.

No Rust files/manifests changed and no merge is performed:
root Cargo fmt, Clippy, workspace tests/doctests, rustdoc and Rust benches were
not run for this isolated Bend-only initiative. Remote CI, the kernel recheck
and the extra skill tools remain unrun. No survival milestone is claimed.
