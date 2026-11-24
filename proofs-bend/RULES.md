# Tetris rule contracts

The executable remains `Tetris/Game.bend` from kernel commit `167ef832`, SHA-256
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
The original rule extension added eleven laws to the existing eleven. Subsequent
work now supplies 200 public laws and 71 checked example laws, with no changes
to the game kernel or new axioms. The ordinary checker uses pinned Bend 2.0.40
and Bun 1.3.9. The reflection extension passed `make check` and the targeted
reflection mutations. The complete `make test` suite and optional BendTT kernel
recheck were skipped for this extension.

Subsequent sequential work is tracked in `PROGRESS.md`. `full_rows_exact` now
proves that the executable full-row mask agrees with a structural cell read and
the conjunction of all ten cells, for every board and row index. This includes
rows 20..31; indices >=32 read false. Iterated clearing and placement are established by the subsequent laws below. `collapse_column_exact` and `collapse_board_exact` establish
single-row deletion independently of row selection, for every column/board and
row index. The original 22-law snapshot below is retained as provenance.

The five reflection laws establish that reversing the ten raw column words is
an involution, reflected canonical pieces match the entire packed shape
including its offsets, and column reversal preserves the exact full-row mask.
They prove that the actual clearing loop commutes with reflection for every
fuel, mask, initial line count and stop flag. The composed law supplies each
board's own full-row mask, initializes the count to zero and checks the actual
clearing stage. These laws include overflow bits and arbitrary pre-clear boards.
The sixth law preserves the exact overflow-based loss decision. The legal
placement law composes reflection of the actual hard-drop alignment, merge,
clearing and ceiling decision. Full-state reflection additionally permutes the
S/Z and L/J bag bits. It commutes with draw, refill and fitting placement.
Reflecting twice restores the complete state and piece, and the actual
initial state is fixed. A response checked on a reflected turn can now be
played on the physical board with the corresponding result and line count.
The reflected response preserves membership in the representative set or
its reflection. The representative closure checker verifies a reply for each
legal draw at each stored state. Three laws lift that check to physical steps,
arbitrary finite legal prefixes, and the actual initial state when its orbit
is included. The sharded version adds four laws for composition of local
checks, physical steps, arbitrary prefixes and actual initialization.
The entry-plan laws prove finite progress into a target and compose that
entry with recurring closure from `Game.init()`.
A checked bank of nonempty return trees can reuse one tree from each
exact return state. Two laws compose that bank with a checked finite
entry tree and specialize the result to the actual new game.
Two additional laws check opening and advancing a cursor over a
return DAG. The cursor follows checked rows and proves the exact
state and rank of each successor. The graph-bank laws use that
cursor to compose accepted programs at actual successors and cover
every legal prefix from an accepted new-game graph. The shared-row
laws prove closure after checking the row table once and matching
each root. They also compose checked contiguous row blocks.
Exact word comparison now uses `U32.is_eq` and carries a proof of
soundness on every bit. The policy laws also establish complete list
membership and priority for the first matching visible turn.
[SYMMETRIC-CATALOG.md](SYMMETRIC-CATALOG.md) records the search implications.

`collapse_column_count` and `collapse_full_row_count` additionally establish the
exact cell cost of that deletion: zero/one for a column and ten for a full row.
They use the structural physical count in `Cells`, independently of Base's SWAR
popcount. Later laws compose exact four-cell addition with clearing into whole-play
and whole-history conservation.
The actual `U32.ctz` now also agrees with the structural lowest-bit scan,
including zero -> 32, an occupied selected bit for nonzero masks and no lower
occupied bit.
One-step synchronization is now established by `clear_mask_synchronized`:
the board's recomputed full-row mask agrees with the actual cached-mask splice.
`clear_exact` now establishes repeated-loop exactness, including stable row
filtering, exact line count, no residual full rows and cell conservation, given
fuel at least the physical number of full rows. This premise remains explicit
for arbitrary raw boards.
`merge_changes_only_band` proves the needed placement frame: every bit outside
the common shifted spawn band is preserved. `merge_line_budget` now derives
the four-row full-mask count bound for normalized inputs, and
`placement_clearing_exact` proves the actual four-step clear is complete.
`height_exact` connects the optimized height calculation to a structural scan
of all 32 bits, including empty and overflow columns. Distance bounds and final
nonoverlap, local next-step contact and discrete descent-path clearance are
established.
`live_column_heights` now derives the 20-row height bounds directly from the
actual non-loss premise, with a reusable bridge for placement windows.
The exact common-shift placement bridge and shift bounds are also established.
`translated_piece_cells` now establishes vertical preservation of four canonical
sprite cells for every input window. Separate later laws establish horizontal
fit and disjointness from old cells, composing into exact four-cell addition.

The rules are the project's 20x10, hard-drop-only, seven-bag variant, with no
hold or future-piece preview. These contracts do not model wall kicks, a falling
piece controller or other modern Tetris features absent from that variant.

[OCCUPIED-ROWS.md](OCCUPIED-ROWS.md) adds exact collective occupied-row tracking
and preservation through arbitrary row collapse and actual clearing, conditional
on prefix-one collective coverage. [OCCUPIED-HISTORY.md](OCCUPIED-HISTORY.md)
adds canonical merge/play preservation and the invariant for every finite actual
successful history from init. [HEIGHT-TRANSITIONS.md](HEIGHT-TRANSITIONS.md) adds
height correspondence, exact full-row/clear height changes and fitting-merge/
successful-play height bounds. [HEIGHT-ENVELOPES.md](HEIGHT-ENVELOPES.md) adds
actual-history accumulation, exact successful merge height and the two-sided
parent/temporary envelopes. Individual holes remain allowed; applying the bounds
with complete inverse coverage and safe continuation remain open. Search data
and producers are unchanged.

[ROW-SUPPORT.md](ROW-SUPPORT.md) tightens the spawn-band bound to actual
landed-sprite rows: assumption-free generic OR framing, normalized merged-mask
inclusion, independent full-row/occupancy observation and the corresponding
reported-clear count bound. All 32 stored bits and raw clipping behavior remain
covered. These necessary inverse-search conditions do not establish completeness.

[PARENT-RESTORE.md](PARENT-RESTORE.md) composes row restoration with disjoint
sprite removal. It proves exact board recovery after live canonical merge and,
with normalization, actual four-fuel clearing and a specified successful play.
The original mask/sprite must be retained; coverage of their enumeration and
complete-state/bag inversion do not follow. Raw successful play alone does not
supply parent liveness.

[SUBMASKS.md](SUBMASKS.md) proves exact general submask membership and length,
actual normalized clear-mask coverage, and at most sixteen game candidates after
intersecting the actual sprite with the four-row band. All 32 original row bits
remain represented. This closes fixed-metadata mask enumeration, not the full
geometric/host predecessor enumeration or safe-set obligations.

[INVERSE-GRID.md](INVERSE-GRID.md) closes complete geometric candidate
coverage for actual successful plays from live normalized parents. The factored
carrier uses forty actions, twenty-four shifts and at most sixteen boards per
bucket, generated without the parent. It includes false positives; exact Game
replay/admission and complete-state inversion are subsequently covered in
[INVERSE-STATE.md](INVERSE-STATE.md); host correspondence and safe closure remain
separate obligations.

## New laws

All statements are in `LAWS.bend` and discharged by `PROOF.bend` and its imports.
Unless stated otherwise, board columns and masks are arbitrary `U32` values;
there is no hidden assumption that a tested board is reachable.

| Law | Exact coverage |
|---|---|
| `shape_geometry` | Every piece and rotation decodes to an independent four-coordinate diagram, including width. The diagram is generated from seven spawn descriptions and geometric quarter turns, rather than from the packed catalog. J's R90/R270 labels explicitly follow the Rust catalog's reversed convention. |
| `draw_effect` | If a draw succeeds, its board is unchanged, its current piece is the requested piece, and that piece's remaining-bag bit is zero. |
| `draw_refills` | Drawing any piece from mask zero equals drawing it from full mask 127, including the complete returned turn. |
| `reject_absent` | Given a nonzero mask and an absent piece bit, the actual draw returns `None`. |
| `accept_present` | Given a nonzero mask and a present piece bit, the actual draw returns exactly the old board, requested piece and `mask & ~piece_bit`. |
| `other_piece_preserved` | An accepted draw preserves every distinct piece's membership bit in the effective bag (refilled if empty). |
| `clear_no_full` | Given `full_rows(board) == 0`, the actual four-step clearing call returns exactly that board and zero lines. |
| `play_line_bound` | Every successful actual `play` reports at most four lines. This is a bound on the reported count, not yet a proof that it equals the number of complete rows. |
| `opening_drop` | For every piece and rotation, drawing from `init` and playing column zero returns a concrete non-losing state with four cells, zero lines and six remaining bag members. This is one opening move, not a multi-turn strategy. |
| `loss_matches_ceiling` | On every board, `is_lost` equals the disjunction of nonzero bits 20..31 in its ten columns. Row 19 alone is safe. |
| `clear_before_loss` | Actual `play` equals a pipeline that checks bounds, merges, clears, then classifies the returned board using the column-wise ceiling observation. The bag mask and line count are carried through. |

The last pipeline shares `Game.shape`, `merge`, `full_rows` and `clear` as
spatial primitives. Its classification uses the proved ceiling bridge, and its
bounds and sequencing are explicit. It does **not** independently specify those
spatial primitives or prove complete engine equivalence. Likewise, the no-full
clear theorem assumes the implementation's full-row observation is zero; the
new `full_rows_exact` theorem supplies its agreement with physical cells.

## Proof dependencies

`Rules/Geometry.bend` supplies the coordinate specification and packed decoder.
`Rules/State.bend` supplies result postconditions, cell/bag observations, a
column-wise overflow predicate and the pipeline specification. Neither changes
the runtime import graph.

`Proofs/Bits.bend` proves masking, AND associativity, nonzero-OR and shift-OR
facts by structural induction over words, lifting them to `U32`. Bag proofs use
these facts plus finite piece-constructor cases; they do not enumerate 2^32
masks. Loss proofs distribute the ceiling shift and nonzero observation over
the ten-column union. Clearing proofs induct over the fuel/count relationship.
`Proofs/Order.bend` composes the ceiling bridge with actual transition calls.
Geometry and opening witnesses use complete seven-piece/four-rotation cases.

The original eleven laws remain intact: dimensions, piece count, initial loss,
fresh/exhausted availability, four cells, offset validity, occupied width, window
round-trip, O-rotation outcome equality and right-wall rejection.

## Validation and remaining work

`make test` checks all public laws and their import closure, the original false/open/
unsafe rejection controls, the insufficient-fuel, repeated-bag-piece, forged-history, false-closure, premature-contact and false-universal-cycle controls and thirty-three well-typed core defects. These include
wrong geometry, missing consumption, an illegal repeat draw, spurious clearing,
a row-19 loss cutoff and omission of the clear-before-loss pipeline to the five
original controls, plus wrong clear-row selection, cached-mask updates and line
increments. Each distinct entry must pass on the run's frozen unmodified
sources before any matching mutation. Every independent case is checked against
those exact bytes; every mutant still receives its own proof check. See
`PROOF-TOOLING.md` for baseline reuse and the repeated-positive comparison mode.
The band controls additionally reject an incorrect packed mask and a misplaced
column shift; the window round-trip control now targets its reusable helper.
A play-fuel mutation additionally pins the actual pipeline to four steps.
Height controls reject incorrect empty-column and highest-cell conventions.
The loss controls also reject omission of the last physical column.
Shift/distance controls reject the wrong minimum, wrong height arithmetic and
incorrect treatment of inactive shape columns.
A right-edge control rejects dropping a physical destination column.
The sprite-floor control rejects metadata that clips canonical cells; cell-count
and independent-geometry controls target their reusable typed bridges.
The absent-piece control uses a concrete counterexample so rejection cannot be
caused merely by a different normalization path in the generic bag helper.
Scratch inputs and diagnostics stay in ignored `artifacts/`.

`sparse_piece_cells` additionally proves that legal horizontal insertion of the
canonical translated sprite retains all four physical cells, including at the
right wall. Its arbitrary input window need not be live or reachable; it counts
the sprite in an empty board, before merging or clearing. `merge_union` connects
the actual merge to the old board OR that sparse sprite, for arbitrary boards,
shapes and columns. Nonoverlap on live boards is established separately by `landing_sprite_disjoint`,
including all ten stored columns. It permits clipping and does not assert
maximality or path clearance. A bottom-offset mutation is rejected.

`initial_board_valid` and `successful_board_preserved` establish normalization
and no overflow for the initial board and every successful successor from a
normalized input. This does not assert a successful move exists.

The initial bag and successful draw/play successors preserve the seven-bit
subset range (including zero). This does not itself establish exact consumption
or a whole-history seven-bag theorem. Added controls reject high bag bits
introduced during either executable transition.

`draw_removes_one` proves accepted draws decrease the physical set-bit count
by exactly one relative to the effective (possibly refilled) bag, even for raw
invalid masks. An extra-consumption mutation is rejected. Rejected draws assert
no count postcondition; actual acceptance and membership are separate laws.

`bag_epoch_count`, `bag_epoch_bound` and `seven_draws_exhaust_bag` lift actual
accepted non-refilling draw steps to finite histories: draws plus remaining bits
equals the starting count; a full epoch lasts at most seven draws and is empty
after seven. A concrete full-epoch witness checks, and a repeat is rejected.
Per-named-piece exactly-once is now established; continuous epoch concatenation is now proved, while extraction from
board-evolving histories is now proved as exact continuous bag-trace projection.
Automatic complete/partial epoch partition is established below.

`legal_merge_adds_four` composes disjointness, executable union and legal sprite
support: the pre-clear physical count increases by exactly four for every live
board and legal canonical placement. Overflow bits are included; this does not
guarantee successful play.

`successful_play_conserves_cells` extends this through actual clearing and its
reported line count: successful outcomes from live normalized input satisfy
`cells_after + 10*lines = cells_before + 4`. It does not promise move success.

`game_history_conserves_cells` lifts conservation and board validity to actual
finite successful draw/play traces, using recorded executable successors and
line counts. It does not construct a successful trace or strategy. A two-step
witness checks and a forged line report is rejected.

`new_game_cells_even` uses structural parity and whole-history conservation to
exclude odd physical cell counts from successful reachability from `init`.
Evenness alone does not imply reachability.

`same_board_bag_cycle_multiple_five` proves that a successful same-board return
with `7*bags` plays has `bags mod 5 = 0`. It assumes that return history and its
length; it supplies neither a cycle witness nor a bag-boundary/repeatability
contract. Zero-length histories qualify.

`state_equality_exact` reflects proof-only Boolean equality into actual state
equality and back, including all ten 32-bit columns and the bag mask, for raw
as well as admitted states. This is finite-table infrastructure, not a policy.

The finite lookup checker and its exact selected-policy predecessor are proved
sound. Checked members have live normalized boards and seven-bit bags; each
available draw gets a successful response returning the complete successor to
the set. One fixed table protects every finite legal prefix. The new-game
corollary explicitly requires checked init membership; no concrete closed set
is supplied. Illegal draw prefixes return true without playing the remainder.
Examples distinguish local opening success, failed global closure, malformed
bag rejection and empty-set initial nonmembership. Twenty-nine certificate/spec mutation
controls protect invalid-result rejection, membership, all seven pieces and bags.

The existential controllable predecessor is also exact: after each available
current draw, some catalog action must actually play into the proposed set.
The catalog covers all four rotations and columns zero through nine; shape-invalid
actions fail through actual play. This local check does not validate states or
assemble a fixed policy. New controls cover empty choices, omitted J and missing
actions. The opening family passes locally; the singleton initial set fails.

`hard_drop_descent_clear` covers every integer shift from the encoded staging
position through landing, retaining four cells and avoiding the live input board
at every legal column. It includes staging/overflow rows; next-step contact is
established separately by the direct local count/bit witnesses of
`hard_drop_blocked_below`.

Named-piece prefix accounting now forbids repetition, and every complete
full-to-empty epoch has length seven with each queried tetromino once. A finite
batch theorem applies to each supplied fresh epoch. `bag_batches_are_continuous`
now concatenates them into actual draw calls with automatic zero-mask refill. Two differently ordered bag witnesses
check, and a name-conflation mutation is rejected.

`initial_state_valid` and `game_history_state_valid` combine board and bag range
contracts for the actual initial state and arbitrary successful game histories
from valid input. Zero remains an allowed exhausted mask. The history itself
already requires every recorded play to succeed; extension is not guaranteed.

`play_preserves_remaining` strengthens range preservation to exact equality of
the turn and returned masks. `game_history_bag_trace` projects actual successful
board-evolving histories to continuous accepted draw traces with exact endpoint
masks. A placement-extra-consumption mutation is rejected.

Two literal five-bag returns now check every actual transition and report 35
pieces, 14 lines and an empty exhausted board. They attain the necessary counting
bound for two fixed orders. The public existential witness is concrete, while
their 70-state seed is proved insufficient even for the existential predecessor
at init. A forged move and false universal closure claim are rejected. See
`FIVE-BAG.md`; no all-order survival witness is supplied.

`fixed_order_unbounded_play` additionally proves actual fixed-table execution
of any number of either fixed 35-piece block, with 35n plays and 14n lines.
Its reusable Follows certificates require every advance to return Some(Played).
Mode remains fixed for the whole run; arbitrary bag orders are not covered. The
standard all-order Atlas goal remains open, and the seed family is still rejected.
Wrong-policy, missing-repetition and unavailable-step mutations are rejected.

`continuous_bag_partition` constructs an exact ordered decomposition of any
accepted trace starting at mask 127 into full-to-empty epochs and a final prefix.
`game_history_bag_partition` applies it to actual successful new-game histories.
Existing epoch theorems give no repeats and length seven/exactly once for full
segments. The final prefix ends at `effective(end)`: exhausted zero is viewed as
an empty next-bag prefix at mask 127, without executing a draw. This one-way
certificate does not replace the exact trace premise or assert uniqueness; by
itself it identifies endpoints zero and 127. Three checked examples inspect the
algorithm's actual output at empty, exhausted and refilled-partial endpoints.
A well-typed mutation forgetting a partial mask is rejected by `refill_false`.

The unchanged JS cell oracle passes 896 bag cases, 32,599 placements and 10,000
trace steps. It remains finite empirical evidence. These additions do not prove:

- Formal Rust correspondence for the established Bend discrete clear-path
  and next-step local-contact characterization of hard drop.
- An all-order closed-family witness. Two fixed-order five-bag empty-board
  return witnesses and the necessary counting constraint are established.
- Formal correspondence to the Rust engine, an Atlas closed set or survival.

The BendTT recheck, additional external skill tools, remote CI and GPU/native
exhaustive checks remain unrun. No performance rerun was needed: runtime source
is byte-identical to the measured kernel. No Rust source changed. The kernel and
rule proofs are integrated in the original `tetris-proofs-bend` worktree; see
`OBLIGATIONS.md` for integration checks and the next mathematical obligations,
and `PERFORMANCE.md` for historical timing scope.

`return_tree_sound` establishes the meaning of an accepted finite online return
program: admitted states, actual successful piece-specific transitions with exact
complete successors, and targets at every reached leaf. The branch fixes its
move before the future draw is selected, and may retain finite history memory.
Targets are an exact supplied list or an exhausted-bag height predicate; neither
asserts closure. Four examples check opening membership and exhausted-boundary
semantics. Five mutations reject top-outs, forgotten successors/continuations,
omitted J and ignored targets. The streamed search/replay tests now run in
`make test`, including an offline-versus-online choice trap and resource UNKNOWN.
See `PARALLEL-RETURN.md` for the all-first-bag-order computational result, evidence
boundary and still-open safe-family/infinite-play obligations.

`return_tree_refills` proves that a nonempty Respond program has the same check
result from masks zero and 127, for every raw board, target and seven stored
edges. Board validity and successful acceptance are not assumed; both checks can
reject. The target and descendants remain unchanged. The statement excludes a
Finish root: a boundary target distinguishes an already exhausted state from
init. A negative control rejects that false extension, and a well-typed mutation
that skips the actual refill is rejected by the new proof. This is a reusable
boundary bridge, not an accepting return witness or infinite-play theorem.

The untrusted native producer uses actual Game.draw/play and emits finite online
programs for independent replay. The two-bag composition now covers all
25,401,600 bag-order pairs, after checking a continuation for each of the 1,638
first-bag endpoints. Every selected program also passes the compiled pure Bend
checker. This is computational acceptance with an unproved decoder/backend
bridge, not a new literal theorem or safe-family closure. The exact endpoint
census has 801,149 boards; `NATIVE-RETURN.md` records its phase, size, resource
bounds and open continuation obligations. Legacy entry certificates now reject
an injected origin, and native leaf exports are compared to actual replay.


`return_graph_sound` constructs a nonempty accepted online return tree, with a
structural response-depth bound, from any accepted typed postorder graph and
exact requested root. It reuses actual draw/play and the existing return-tree
checker, including complete successor state/bag and terminal target checks.
`GRAPH-RETURN.md` gives the statement, proof construction, blind review, two
literal partial-bag examples and large computational acceptances. Nine isolated
graph-spec mutations are rejected; total coverage is now 34 core and 33 spec
mutations, plus twelve negative controls. Typed graph soundness is an ordinary
Bend result; file/host/backend correspondence and a closed safe family remain
open. This does not extend the established two-bag survival horizon.

`return_graph_all_rows` exposes the constructive all-listed-row form: checking
the entire typed list supplies a separate nonempty finite checked ReturnTree
with structural depth at most each row's rank, including disconnected rows.
An empty list yields Unit and no root. It does not establish initial
reachability, one global memoryless policy, exact graph unfolding or target
closure. Blind statement review, the ordinary 115-law suite and a mutation that
forgets older-row checking pass. [PREDECESSOR-BANK.md](PREDECESSOR-BANK.md)
records the separate large-file computational checks and unproved host/backend
bridges; runtime Game and graph definitions are unchanged.

`Examples/JReturn.bend` supplies a literal eight-node exact-Atlas acceptance
instance for all six Z/T/L suffix orders and a separate four-record actual
`GameHistory` from init through J4/O1/I10/S7 to that root. The prefix records
each complete successor, actual bag consumption and zero reported lines; suffix
acceptance makes no explicit line-count claim. `J-RETURN.md` records blind
statement reviews, independent acceptance and literal-data equality. This is a
concrete partial-bag witness, not all J-first orders or safe target closure.


`solid_column_exact` proves the constant-time word test equals a structural low-
ones/high-zeros predicate on every raw U32, including zero and wrapping all-ones.
`solid_boundary_exact` lifts the exact interpretation through every column and
the exhausted height boundary. Actual checker admission remains separate from
target membership. `SOLID-BOUNDARY.md` records the blind statement/Base review,
86-law ordinary gate, four new spec mutations (33 total), twelve negative controls,
66,112 finite raw-word controls and explicit native/host/Bend target integration.
No closed solid family, new survival horizon or canonical-kernel change follows.


## Missing-cell potential and bounded solid returns

Ten ordinary Bend laws in `POTENTIAL.md` establish exact raw-column overhang,
physical deficit counting, full-row/actual-clear invariance and solid-implies-zero,
plus actual successful-placement/history bounds and strict depth-cutoff soundness.
An actual one-move example attains the coefficient four. The step proof uses
above-top landing geometry; arbitrary nonoverlapping insertion is insufficient.
Gates now cover 96 public laws / twenty examples / 34 core and 41 spec mutations /
fifteen negative controls, plus compiled finite checks. NativeDag now applies the
proved physical-count cutoff only to solid targets;
its native integration and paired finite-search checks pass. Optimized Base
popcount correspondence, optional kernel verdict and safe-family closure remain
open. The game kernel is unchanged.


## Bounded-duration return graphs

`BOUNDED-RETURN.md` records four additional public laws and two literal examples.
The separate checker allows terminal zero references at every positive rank,
but only at actual admitted target successors. Positive references still name
exact older states one rank smaller; every available draw needs a successful
response. A root cannot terminate without moving. Soundness constructs an
existential nonempty ReturnTree with an upper depth bound; graph-linked identity,
exact duration, completeness and target closure are not conclusions. Exact
acceptance implies bounded acceptance on unchanged inputs, not conversely.
Default gates now cover 100 laws / 22 examples / 34 core and 46 spec mutations /
seventeen negative controls, plus 7,786 dedicated compiled finite controls.
Exact duration remains the default; opt-in native/streamed/parallel bounded
replay now uses the new checker. `BOUNDED-RETURN.md` records integration controls
and limits. Game.bend is unchanged.


## Nonzero endpoint budgets

`RETURN-BUDGET.md` adds three ordinary laws for the strict cap-plus-four-depth
potential filter, with an actual I placement retaining a hole at positive
terminal potential. Soundness assumes an actual successful history, valid
starting board, terminal potential bound and play-count bound; it is necessary,
not sufficient, and does not establish a return strategy. Raw-board arithmetic
and zero-cap compatibility are exact. Gates now cover 103 laws / 23 examples /
34 core and 50 spec mutations / eighteen negative controls, plus 112,183 new
compiled finite assertions. Game and the canonical native producer are unchanged.


## Regional numeric contracts

`REGIONAL-BUDGET.md` adds two ordinary Nat height implications for explicit
local/raised budgets, plus one tight literal example law. These are arithmetic
contracts; the Game embedding and regional controllers are not established.
Full default checks pass with 105 public / 24 example laws, 34 core and 55 spec
mutations, and twenty negative controls. Game and producer sources are unchanged.


## Floor-hole obstruction

`FLOOR-BARRIER.md` adds two ordinary universal laws: live actual pre-clear merge
preserves a column with low bits `10`, and a blocked column forces any prefix
full-row mask to zero. This is a restriction on the rejected prefix-only model;
complete canonical plays can clear other rows and remove the cover. No safe-set
closure or full restricted-history impossibility theorem is supplied. Four new
spec mutations and two negative controls pin the helper contracts and scope.


## Normalized occupancy capacity

`normalized_occupancy_capacity` proves at most `9*height` physical cells for
every raw board with no full represented row and actual maximum height bounded
by that natural height. `NORMALIZED-CAPACITY.md` records the exact executable
bridges, row induction, sharp height8/20 examples, blind review and controls.
Full ordinary/native gates pass; totals are 108 public / 25 example laws, 34
core / 62 spec mutants and 24 negatives. The game is unchanged. This supplies
a necessary cell/line budget, not reachability, safety or infinite play.

## Exact auxiliary boundary encoding

`BOUNDARY-KEY.md` adds six ordinary laws establishing low-byte meaning, fixed
column order, both round trips, exact decoded range and exact checked packing.
The domain is raw complete states with bag zero and actual height at most eight;
it does not assert normalized rows or safety. Game.init's bag127 is rejected.
Full default/native checks pass with 114 public / 25 example laws, 34 core and
72 spec mutations and 26 negatives. Compiled wire checks cover all 880,772
recorded frontier states/program roots. The game and production formats are
unchanged; wire compatibility remains finite computational evidence.

## Literal online first-bag witness

`Examples/T24Return.bend` supplies an actual T/R180/column-four prefix law and
a compositional `D.Program` existence law into 41 exact exhausted states,
covering all 720 remaining first-bag orders. `T24-RETURN.md` distinguishes this
finite online result from safe-set closure, other initial pieces, a kernel
verdict and Rust correspondence. It has its own ordinary `make check` entry
with unchanged limits and three focused mutation controls. The J example and
generic all-row ReturnDag theorem remain unchanged. The complete default suite
passes for the final 115/29-law state, with 34 core/78 specification mutations
and 26 negative controls.

## Exact reconstruction of deleted full rows

`ROW-RESTORE.md` adds `restore_filtered_column`, `restore_filtered_board` and
`restore_actual_clear`. Selected original bits must be occupied; selected board
rows must be full. Actual clearing needs canonical initialization and enough
fuel. The proofs cover every raw 32-bit column/board, including holes and
overflow, by structural induction plus the established actual-clear/filter
bridge. Restoration uses the retained original mask and may discard high child
bits. A literal example checks row 31, all/empty masks and column order.
The full default gate passes: 135 public / 33 example laws, 34 Game / 106 spec
mutations and 36 negatives plus existing finite integrations. This does not
establish inverse enumeration completeness, legal predecessor existence or
survival. Game, banks, targets and checkpoints are unchanged.


## Complete entry coverage and isolated example checks

`PROOF-IMPORTS.md` retains every existing law and proof body while moving twelve
unreferenced example imports into `Examples/ALL.bend`. Four default entries
cover the full pure source corpus, 135 public laws and 33 example laws. Both
ordinary and optional kernel commands share that entry list; the kernel gate
remains unrun. An orphan-source preflight and actual false-literal control
protect coverage. The full final suite and independent source/body/claim-union
audit pass, retaining all 140 mutants and 36 negatives plus sixteen tooling
control groups.
No runtime or Tetris semantics change follows from reorganizing proof loading.


## Shared constructor proof terms

`PROOF-CONSTRUCTORS.md` adds two local congruence laws, preserving all 135 public
and 33 example statements. Eighty word-prefix and thirty U32-wrap congruences
use the new lemmas, with exact expansion to their original proof expressions.
The game remains unchanged. Seven typed canaries and three new helper-contract
mutants pass/reject as expected. The full final gate and independent expansion/
claim/mutation audit pass, as do fresh checks of all 54 latest finite Program
claims and their semantic controls. The suite now
has 143 mutants and 49 positive entries. Source shrinks, gzip grows slightly,
and no checking-time speedup is established. This completes the three requested
maintenance increments with final validation passed; survival remains open.


## Complete-state inverse coverage and exact replay

[INVERSE-STATE.md](INVERSE-STATE.md) adds five public laws without changing Game
or any old proof body. `inverse_draw_bag_covered` covers both previous masks,
including zero-refill, for arbitrary raw successful draws. `inverse_replay_sound`
and `inverse_replay_complete` characterize acceptance using parent validity and
actual draw/play with exact ten-column/full-bag successor equality.
`inverse_state_bucket_bound` bounds each raw supplied-bag bucket by sixteen.
`inverse_state_predecessor_covered` combines action/shift, bag and exact parent
membership with replay acceptance for every valid actual successful predecessor.
Buckets remain unfiltered. The factored arithmetic ceiling is 30,720 candidate
occurrences; this is neither a distinct-state count nor a hard memory bound.
Eleven scoped mutants and five closed negatives pin the new boundaries, with
all previous controls retained. The final default suite passes: 198 law declarations across 132 pure files, 192
mutants (34 Game / 158 specification), 55 fresh positive entries, 58 negative
controls, sixteen tooling-control groups and all existing finite integrations.
The independent source/review/evidence audit preserves every old claim, proof
body and mutation row.
Host traversal correspondence, Rust correspondence, safe closure and guaranteed
actual-init entry remain open. Optional kernel/external tools remain unrun.
