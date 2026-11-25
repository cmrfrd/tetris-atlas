# Checked rule contracts. Open research obligations live in OBLIGATIONS.md.
import Base
import ./Tetris/InversePartition.bend as InversePartition
import ./Tetris/InverseState.bend as InverseState
import ./Tetris/Game.bend as Game
import ./Tetris/Geometry.bend as Geometry
import ./Tetris/Reflection.bend as Reflection
import ./Tetris/ReflectionPolicy.bend as ReflectionPolicy
import ./Tetris/PolicyShards.bend as PolicyShards
import ./Tetris/PolicyEntry.bend as PolicyEntry
import ./Tetris/State.bend as State
import ./Tetris/Cells.bend as Cells
import ./Proofs/FullClear.bend as FullClear
import ./Tetris/Placement.bend as Placement
import ./Tetris/History.bend as History
import ./Proofs/Arithmetic.bend as ArithmeticSpec
import ./Tetris/Equality.bend as EqualitySpec
import ./Tetris/Policy.bend as Policy
import ./Tetris/Predecessor.bend as Predecessor
import ./Proofs/ContactColumns.bend as ContactSpec
import ./Proofs/BagHistory.bend as BagHistorySpec
import ./Tetris/BagRun.bend as BagRunSpec
import ./Proofs/BagPartition.bend as BagPartitionSpec
import ./Tetris/FiveBag.bend as FiveBagSpec
import ./Tetris/Return.bend as Return
import ./Tetris/ReturnDag.bend as ReturnDag
import ./Tetris/ReturnBank.bend as ReturnBank
import ./Tetris/ReturnCursor.bend as ReturnCursor
import ./Tetris/ReturnGraphBank.bend as ReturnGraphBank
import ./Tetris/SharedReturnGraph.bend as SharedReturnGraph
import ./Tetris/BoundedReturnDag.bend as BoundedReturnDag
import ./Tetris/Solid.bend as Solid
import ./Tetris/Potential.bend as Potential
import ./Proofs/RegionalBudget.bend as RegionalBudget
import ./Proofs/FloorBarrier.bend as FloorBarrier
import ./Tetris/BoundaryKey.bend as BoundaryKey
import ./Tetris/Occupancy.bend as Occupancy
import ./Tetris/HeightEnvelope.bend as HeightEnvelope
import ./Tetris/RowRestore.bend as RowRestore
import ./Tetris/ParentRestore.bend as ParentRestore
import ./Tetris/Submasks.bend as Submasks
import ./Tetris/InverseGrid.bend as Inverse
import ./Tetris/ReturnSearch.bend as ReturnSearch
import ./Tetris/ReturnSchedule.bend as ReturnSchedule
import ./Tetris/ReturnDeficit.bend as ReturnDeficit
import ./Tetris/ReturnRounds.bend as ReturnRounds
import ./Tetris/ReturnDiagnostics.bend as ReturnDiagnostics
import ./Proofs/ReturnDiagnostics.bend as ReturnDiagnosticsProof
import ./Proofs/ReturnTerminal.bend as ReturnTerminalProof
import ./Proofs/ReturnSchedule.bend as ReturnScheduleProof
import ./Proofs/ReturnRounds.bend as ReturnRoundsProof
import ./Proofs/ReturnChoice.bend as ReturnChoice

# 01. Game setup and shapes

# Guarantees: the target board has 20 playable rows and 10 columns.
# Why it matters: a theorem about a smaller board would solve a different task.
law standard_dimensions:
  {(Game.rows(), Game.cols()) == (20n, 10n) : Nat & Nat}

# Guarantees: the declared standard bag size is seven.
# Why it matters: the intended environment draws the seven standard tetrominoes.
law standard_piece_count:
  {Game.piece_count() == 7n : Nat}

# Guarantees: a new empty board has no cells above the playable ceiling.
# Why it matters: a survival policy needs a non-losing initial board.
law empty_not_lost:
  {Game.is_lost(Game.empty()) == False{} : Bool}

# Guarantees: every packed orientation is exactly the independent four-cell diagram.
# Why it matters: four cells and a plausible width alone do not identify a tetromino.
law shape_geometry:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Geometry.decode(Game.shape(piece, rotation)) == Geometry.raw(Geometry.diagram(piece, rotation)) : Geometry.RawShape}

# Guarantees: every tetromino and rotation contains exactly four occupied cells.
# Why it matters: cell conservation and line-clear arithmetic use this fact.
law shape_cells:
  for piece: Game.Piece
  for rotation: Game.Rotation
  {Geometry.cells(Game.shape(piece, rotation)) == 4n : Nat}

# Guarantees: each canonical sprite matches the two-color population of its orientation.
# Why it matters: a translated T contributes odd counts, and every other piece contributes two of each color.
law shape_checkerboard_counts:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Geometry.checkerboard_counts(Game.shape(piece, rotation))
    == Geometry.expected_checkerboard(piece, rotation) : Nat & Nat}

# Guarantees: each grid translation preserves every color or flips every color according to its offset parity.
# Why it matters: a hard drop and horizontal placement preserve each sprite's unordered color counts.
law checkerboard_translation:
  for +x: Nat
  for +y: Nat
  for +dx: Nat
  for +dy: Nat
  {ArithmeticSpec.parity(Nat.add(Nat.add(x, dx), Nat.add(y, dy))) ==
    Bool.xor(ArithmeticSpec.parity(Nat.add(x, y)), ArithmeticSpec.parity(Nat.add(dx, dy))) : Bool}

# Guarantees: every stored offset agrees with the actual column geometry.
# Why it matters: the fast landing calculation must use the true bottom cell.
law shape_offsets:
  for piece: Game.Piece
  for rotation: Game.Rotation
  {Geometry.offsets_valid(Game.shape(piece, rotation)) == True{} : Bool}

# Guarantees: width is 1..4 and exactly the columns below that width are occupied.
# Why it matters: the window method must not wrap any occupied cell past a wall.
law shape_width:
  for piece: Game.Piece
  for rotation: Game.Rotation
  {Geometry.width_valid(Game.shape(piece, rotation)) == True{} : Bool}

# Guarantees: every O rotation produces the same complete placement outcome.
# Why it matters: proofs and searches may fold O's four orientation aliases.
law o_rotation:
  for +board: Game.Board
  for +remaining: U32
  for rotation: Game.Rotation
  for +column: Nat
  {Game.play(Game.Turn{board, remaining, Game.O{}}, rotation, column)
    == Game.play(Game.Turn{board, remaining, Game.O{}}, Game.R0{}, column) : Game.Outcome}

# Guarantees: every opening piece and rotation has a safe drop in column zero,
#   leaving four cells, no cleared lines, and six pieces in the bag.
# Why it matters: bag draws and placement agree on a non-vacuous new-game step.
law opening_drop:
  for +piece: Game.Piece
  for rotation: Game.Rotation
  exs state: Game.State
  {State.play_draw(Game.draw(Game.init(), piece), rotation, 0n) == Game.Played{state, 0n} : Game.Outcome} &
  {State.state_cells(state) == 4n : Nat} & {State.state_bag_count(state) == 6n : Nat}

# 02. Placement and hard drop

# Guarantees: writing back a window just read preserves the complete board.
# Why it matters: local placement must preserve every other physical column.
law window_round_trip:
  for +column: Nat
  for +board: Game.Board
  {Game.put_window(column, board, Game.read_window(column, board)) == board : Game.Board}

# Guarantees: every placement extending past the right wall is rejected.
# Why it matters: a proof must not admit off-board cells as a legal response.
law right_wall:
  for board: Game.Board
  for remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for extra: Nat
  {Game.play(Game.Turn{board, remaining, piece}, rotation,
    Nat.add(Nat.sub(11n, Placement.shape_width(Game.shape(piece, rotation))), extra)) == Game.Invalid{} : Game.Outcome}

# Guarantees: merging changes no cell outside the common shifted four-row spawn band.
# Why it matters: a normalized board can only gain complete rows in that band, which will bound the clearing budget.
law merge_changes_only_band:
  for +board: Game.Board
  for +shape: Game.Shape
  for +column: Nat
  {Placement.mask_board(Game.merge(board, shape, column), U32.not(Placement.merge_band(board, shape, column))) ==
    Placement.mask_board(board, U32.not(Placement.merge_band(board, shape, column))) : Game.Board}

# Guarantees: the optimized column-height calculation is zero for empty, otherwise one plus the highest occupied row.
# Why it matters: hard-drop distances must be computed from physical column geometry, including overflow cells.
law height_exact:
  for +column: U32
  {Game.height(column) == Cells.column_height(column) : Nat}

# Guarantees: every physical column of a non-losing board has height at most 20.
# Why it matters: the hard-drop distance proof must obtain its height bounds from the actual live-board contract.
law live_column_heights:
  for +board: Game.Board
  for live: {Game.is_lost(board) == False{} : Bool}
  Placement.Heights(board)

# Guarantees: actual local placement is exactly the old window OR the packed sprite translated by the observed common shift.
# Why it matters: subsequent shift and cell-count proofs must describe the executable placement, not an unconnected model.
law placement_uses_common_shift:
  for +window: Game.Window4
  for +shape: Game.Shape
  {Game.place_window(window, shape) == Placement.or_window(window,
    Placement.sprite_window(shape, Placement.landing_shift(window, shape))) : Game.Window4}

# Guarantees: the observed landing shift is never greater than the same shape's shift in an empty window.
# Why it matters: the verified catalog can use this bound to show that translating a piece never clips cells through the floor.
law landing_shift_upper:
  for +window: Game.Window4
  for +shape: Game.Shape
  {Nat.is_le(Placement.landing_shift(window, shape), Placement.empty_shift(shape)) == True{} : Bool}

# Guarantees: on a non-losing board, the actual common bit shift is at least eight and at most its empty-window bound.
# Why it matters: these bounds keep canonical drops within stored overflow space and support the exact-cell placement proof.
law live_landing_shift_bounds:
  for +board: Game.Board
  for +shape: Game.Shape
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  Placement.ShiftBounds(Game.read_window(column, board), shape)

# Guarantees: every canonical tetromino keeps all four sprite cells after the computed vertical translation.
# Why it matters: the landing calculation must not silently clip piece cells through the floor; horizontal fit and overlap remain separate.
law translated_piece_cells:
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Cells.window_total(Placement.sprite_window(Game.shape(piece, rotation),
    Placement.landing_shift(window, Game.shape(piece, rotation)))) == 4n : Nat}

# Guarantees: a canonical piece at a legal horizontal column retains exactly four physical cells on the board after vertical translation.
# Why it matters: right-edge window clipping must discard only inactive columns; this is sprite counting, before overlap or clearing.
law sparse_piece_cells:
  for +window: Game.Window4
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  {Cells.total(Placement.sprite_board(Game.shape(piece, rotation), column,
    Placement.landing_shift(window, Game.shape(piece, rotation)))) == 4n : Nat}

# Guarantees: actual merging is exactly the old board OR the sparse sprite at the actual common shift.
# Why it matters: cell conservation and collision proofs can reason about a whole-board sprite while remaining tied to executable merging.
law merge_union:
  for +board: Game.Board
  for +shape: Game.Shape
  for +column: Nat
  {Game.merge(board, shape, column) == Placement.or_board(board,
    Placement.sprite_board(shape, column, Placement.landing_shift(Game.read_window(column, board), shape))) : Game.Board}

# Guarantees: on every non-losing board, the actual translated canonical sprite is disjoint from all existing physical cells.
# Why it matters: merging must add the entire sprite rather than hide occupied cells through overlap; maximality remains separate.
law landing_sprite_disjoint:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  Placement.BoardDisjoint(board, Placement.sprite_board(Game.shape(piece, rotation), column,
    Placement.landing_shift(Game.read_window(column, board), Game.shape(piece, rotation))))

# Guarantees: legal canonical placement on a non-losing board increases the physical stored-cell count by exactly four before clearing.
# Why it matters: disjointness, floor-safe translation, horizontal fit and executable union must compose into actual cell addition.
law legal_merge_adds_four:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  {Cells.total(Game.merge(board, Game.shape(piece, rotation), column)) == Nat.add(Cells.total(board), 4n) : Nat}

# Guarantees: Every rotation and starting column zero through nine occurs in the candidate catalog.
# Why it matters: All potentially legal horizontal actions are represented; actual play rejects candidates that do not fit the current shape.
law action_catalog_complete:
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: {Nat.is_le(column, 9n) == True{} : Bool}
  Predecessor.ActionMember(Policy.AtlasMove{rotation, column}, Predecessor.candidates())

# Each canonical representative keeps the same complete outcome at every column.
law play_representative_rotation:
  for +board: Game.Board
  for +bag: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  {Game.play(Game.Turn{board, bag, piece}, Predecessor.representative_rotation(piece, rotation), column) ==
    Game.play(Game.Turn{board, bag, piece}, rotation, column) : Game.Outcome}

# Guarantees: every in-bounds action has its equal-shape rotation representative in the reduced catalog.
# Why it matters: native search can omit duplicate rotations and invalid columns without losing a successor.
law reduced_action_catalog_complete:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: {Nat.is_le(column,Nat.sub(10n,Placement.shape_width(Game.shape(piece,rotation)))) == True{} : Bool}
  Predecessor.ActionMember(Policy.AtlasMove{Predecessor.representative_rotation(piece,rotation),column},Predecessor.actions(piece))

# Guarantees: every integer shift from spawn through the actual landing keeps all four canonical cells and avoids existing board cells at a legal column on a live board.
# Why it matters: final nonoverlap must extend to the entire downward path; maximal blocking contact is a separate obligation.
law hard_drop_descent_clear:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +shift: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  for +below: {Nat.is_le(shift, Placement.landing_shift(Game.read_window(column, board), Game.shape(piece, rotation))) == True{} : Bool}
  Placement.BoardDisjoint(board, Placement.sprite_board(Game.shape(piece, rotation), column, shift)) &
  {Cells.total(Placement.sprite_board(Game.shape(piece, rotation), column, shift)) == 4n : Nat}

# Guarantees: at a legal canonical landing on a live board, one more downward bit shift either clips a floor cell or overlaps an old cell in a selected window column.
# Why it matters: together with the clear four-cell descent path, this supplies blocking contact at the actual hard-drop stopping point.
law hard_drop_blocked_below:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  ContactSpec.DropStop(Game.read_window(column, board), Game.shape(piece, rotation),
    Placement.landing_shift(Game.read_window(column, board), Game.shape(piece, rotation)))

# 03. Row clearing and loss

# Guarantees: clearing a board with no full row changes neither board nor count.
# Why it matters: ordinary placements cannot lose cells to a nonexistent clear.
law clear_no_full:
  for +board: Game.Board
  for no_full: {Game.full_rows(board) == 0 : U32}
  {Game.clear(4n, Game.full_rows(board), board, 0n, U32.is_zero(Game.full_rows(board))) == (board, 0n) : Game.Board & Nat}

# Guarantees: a successful placement reports at most four cleared lines.
# Why it matters: one tetromino cannot be scored as clearing five or more rows.
law play_line_bound:
  for turn: Game.Turn
  for rotation: Game.Rotation
  for column: Nat
  State.LinesBound(Game.play(turn, rotation, column))

# Guarantees: loss means exactly that some column contains a cell in rows 20..31.
# Why it matters: playable row 19 is safe; overflow is assessed after line clears.
law loss_matches_ceiling:
  for +board: Game.Board
  {Game.is_lost(board) == State.overflow(board) : Bool}

# Guarantees: bounds are checked before placement and loss is checked on the
#   board returned by line clearing, with its bag mask and line count intact.
# Why it matters: a line clear can rescue cells that temporarily cross the ceiling.
law clear_before_loss:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  {Game.play(turn, rotation, column) == State.expected_play(turn, rotation, column) : Game.Outcome}

# Guarantees: a full-row mask bit is set exactly when all ten physical cells are occupied.
# Why it matters: clearing must identify complete rows, including overflow rows, without missing or inventing one.
law full_rows_exact:
  for board: Game.Board
  for row: Nat
  {Cells.cell(Game.full_rows(board), row) == Cells.full_at(board, row) : Bool}

# Guarantees: the bitwise column splice deletes the selected row, preserves lower cells and shifts higher cells down.
# Why it matters: line clearing must move actual cells rather than just decrementing a score; indices >=32 are identity.
law collapse_column_exact:
  for +column: U32
  for +row: Nat
  {Game.collapse_col(column, U32.sub(U32.shln(1, row), 1)) == Cells.erase_column(column, row) : U32}

# Guarantees: board collapse performs the same selected-row deletion in all ten physical columns.
# Why it matters: clearing a line must not reorder columns or shift different rows in different columns.
law collapse_board_exact:
  for +board: Game.Board
  for +row: Nat
  {Game.collapse(board, U32.sub(U32.shln(1, row), 1)) == Cells.erase_row(board, row) : Game.Board}

# Guarantees: a column splice loses exactly the cell at the selected row, if occupied, and no other cells.
# Why it matters: cell accounting must hold on arbitrary columns, including empty rows and overflow.
law collapse_column_count:
  for +column: U32
  for +row: Nat
  {Nat.add(Cells.column_count(Game.collapse_col(column, U32.sub(U32.shln(1, row), 1))),
    Cells.weight(Cells.cell(column, row))) == Cells.column_count(column) : Nat}

# Guarantees: stable column compaction removes exactly the occupied cells selected by the mask.
# Why it matters: when the mask selects only full rows, every column loses the same number of cells.
law filter_column_count:
  for +column: U32
  for +mask: U32
  {Nat.add(Cells.column_count(Cells.filter_column(column, mask)),
    Cells.column_count(U32.and(column, mask))) == Cells.column_count(column) : Nat}

# Guarantees: deleting a full physical row reduces the board's occupied-cell count by exactly ten.
# Why it matters: this is the line-removal term in Tetris cell conservation.
law collapse_full_row_count:
  for +board: Game.Board
  for +row: Nat
  for full: {Cells.full_at(board, row) == True{} : Bool}
  {Nat.add(Cells.total(Game.collapse(board, U32.sub(U32.shln(1, row), 1))), 10n) == Cells.total(board) : Nat}

# Guarantees: the clearing primitive's trailing-zero count is the physical lowest occupied row, or 32 for an empty mask.
# Why it matters: the optimized bit scan must agree with the independent cell model before it can choose a line to delete.
law clear_row_index:
  for +mask: U32
  {U32.ctz(mask) == Cells.first_row(mask) : Nat}

# Guarantees: the bit scan selects an occupied row whenever the mask is nonzero.
# Why it matters: an iteration of clearing must not delete an empty row.
law clear_row_selected:
  for +mask: U32
  for nonzero: {U32.is_zero(mask) == False{} : Bool}
  {Cells.cell(mask, U32.ctz(mask)) == True{} : Bool}

# Guarantees: every row below the selected clearing index is unoccupied in the mask.
# Why it matters: clearing from the bottom must not skip a lower complete row.
law clear_rows_below:
  for +mask: U32
  for +row: Nat
  for below: {Nat.is_lt(row, U32.ctz(mask)) == True{} : Bool}
  {Cells.cell(mask, row) == False{} : Bool}

# Guarantees: deleting a row from the board deletes exactly that row from its full-row mask too.
# Why it matters: the clearing loop can update its cached mask without losing agreement with physical rows.
law clear_mask_synchronized:
  for +board: Game.Board
  for +row: Nat
  {Game.full_rows(Game.collapse(board, U32.sub(U32.shln(1, row), 1))) ==
    Game.collapse_col(Game.full_rows(board), U32.sub(U32.shln(1, row), 1)) : U32}

# Guarantees: with fuel at least the physical number of full rows, actual clearing stably removes all and only those rows,
#   leaves no full row, reports their exact count, and loses exactly ten cells per removed row.
# Why it matters: this connects the optimized recursive clearing kernel to a complete independent row-filter specification.
law clear_exact:
  for +fuel: Nat
  for +board: Game.Board
  for enough: {Nat.is_le(Cells.column_count(Game.full_rows(board)), fuel) == True{} : Bool}
  FullClear.Complete(board, Game.full_rows(board), 0n,
    Game.clear(fuel, Game.full_rows(board), board, 0n, U32.is_zero(Game.full_rows(board))))

# Guarantees: merging into a board with no existing full row produces at most four full rows.
# Why it matters: this discharges the actual clearing kernel's four-step budget without assuming its reported count is accurate.
law merge_line_budget:
  for +board: Game.Board
  for +shape: Game.Shape
  for +column: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  {Nat.is_le(Cells.column_count(Game.full_rows(Game.merge(board, shape, column))), 4n) == True{} : Bool}

# Guarantees: the actual four-step clear after merging into a normalized board stably removes all full rows,
#   reports their exact count, and loses exactly ten cells per removed row.
# Why it matters: complete clearing is now guaranteed at the fuel value used by Game.play.
law placement_clearing_exact:
  for +board: Game.Board
  for +shape: Game.Shape
  for +column: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  FullClear.Complete(Game.merge(board, shape, column), Game.full_rows(Game.merge(board, shape, column)), 0n,
    Game.clear(4n, Game.full_rows(Game.merge(board, shape, column)), Game.merge(board, shape, column), 0n,
      U32.is_zero(Game.full_rows(Game.merge(board, shape, column)))))

# 04. State validity and conservation

# Guarantees: the actual initial board is normalized and below the loss ceiling.
# Why it matters: successful-state preservation must start from the real new-game board.
law initial_board_valid:
  State.BoardValid(Game.empty())

# Guarantees: every successful play from a board without full rows leaves no full rows and no cells above row 19.
# Why it matters: the executable four-step clear and loss classification preserve the board contract along successful histories.
law successful_board_preserved:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  for normalized: {Game.full_rows(State.turn_board(turn)) == 0 : U32}
  State.BoardPreserved(Game.play(turn, rotation, column))

# Guarantees: a successful move from a live normalized board satisfies cells_after + 10*cleared_lines = cells_before + 4.
# Why it matters: this composes physical addition and exact clearing through the actual play outcome and reported line count.
law successful_play_conserves_cells:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: State.BoardValid(State.turn_board(turn))
  State.PlayBalance(State.turn_board(turn), Game.play(turn, rotation, column))

# Guarantees: every actual successful game history from a live normalized board ends live/normalized and balances total cells, reported lines and piece count.
# Why it matters: whole-history conservation must follow executable draw/play steps and derived successor validity, not assumed per-step invariants.
law game_history_conserves_cells:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for initial: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records, start, end)
  State.BoardValid(State.state_board(end)) &
  {Nat.add(Cells.total(State.state_board(end)), Nat.mul(History.cleared(records), 10n)) ==
    Nat.add(Cells.total(State.state_board(start)), Nat.mul(History.plays(records), 4n)) : Nat}

# Guarantees: every board reached by an actual successful game history from init has an even physical occupied-cell count.
# Why it matters: four-cell additions and ten-cell line deletions exclude all odd-count states from new-game reachability.
law new_game_cells_even:
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for history: History.GameHistory(records, Game.init(), end)
  {ArithmeticSpec.parity(Cells.total(State.state_board(end))) == False{} : Bool}

# Guarantees: an actual successful history returning to the same board after 7*bags plays has a bag count divisible by five.
# Why it matters: 28 cells per bag and ten per line rule out one-through-four-bag exact board cycles; five-phase families meet the first counting constraint.
law same_board_bag_cycle_multiple_five:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for +bags: Nat
  for initial: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records, start, end)
  for same: {State.state_board(end) == State.state_board(start) : Game.Board}
  for pieces: {History.plays(records) == Nat.mul(bags, 7n) : Nat}
  {ArithmeticSpec.mod_five(bags) == 0n : Nat}

# Guarantees: The actual initial state has a normalized live board and a seven-bit bag.
# Why it matters: Successful-history preservation needs the complete real initial contract.
law initial_state_valid:
  State.StateValid(Game.init())

# Guarantees: Every actual successful draw/play history from a valid state ends with a normalized live board and a seven-bit bag.
# Why it matters: This composes draw and play bag/board preservation across board-evolving histories, without promising successful extension.
law game_history_state_valid:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for initial: State.StateValid(start)
  for history: History.GameHistory(records, start, end)
  State.StateValid(end)

# 05. Bags and draw histories

# Guarantees: every piece constructor is available in a fresh bag.
# Why it matters: the first response must cover every possible opening draw.
law full_contains:
  for piece: Game.Piece
  {Game.available(127, piece) == True{} : Bool}

# Guarantees: after exhaustion, any of the seven pieces may open the next bag.
# Why it matters: a policy cannot rule out an adversarial draw at bag boundaries.
law exhausted_refills:
  for piece: Game.Piece
  {Game.available(0, piece) == True{} : Bool}

# Guarantees: an accepted draw preserves the board, reveals the requested piece,
#   and removes its bit from the remaining bag.
# Why it matters: a piece cannot remain available within the same unexhausted bag.
law draw_effect:
  for +board: Game.Board
  for +mask: U32
  for +piece: Game.Piece
  State.DrawEffect(board, piece, Game.draw(Game.State{board, mask}, piece))

# Guarantees: drawing from an exhausted bag behaves exactly like a fresh full bag.
# Why it matters: the next bag must begin only after the previous bag is exhausted.
law draw_refills:
  for +board: Game.Board
  for +piece: Game.Piece
  {Game.draw(Game.State{board, 0}, piece) == Game.draw(Game.State{board, 127}, piece) : Maybe<&2, Game.Turn>}

# Guarantees: an absent piece cannot be drawn from a nonempty bag.
# Why it matters: a legal seven-bag ordering cannot repeat a consumed piece early.
law reject_absent:
  for board: Game.Board
  for +mask: U32
  for +piece: Game.Piece
  for +nonempty: {U32.is_zero(mask) == False{} : Bool}
  for absent: {U32.and(mask, Game.piece_mask(piece)) == 0 : U32}
  {Game.draw(Game.State{board, mask}, piece) == None{} : Maybe<&2, Game.Turn>}

# Guarantees: every present piece in a nonempty bag is accepted, with exact state.
# Why it matters: a checker must cover every permitted adversarial current piece.
law accept_present:
  for +board: Game.Board
  for +mask: U32
  for +piece: Game.Piece
  for +nonempty: {U32.is_zero(mask) == False{} : Bool}
  for present: {U32.is_ne(U32.and(mask, Game.piece_mask(piece)), 0) == True{} : Bool}
  {Game.draw(Game.State{board, mask}, piece) == Some{Game.Turn{board, U32.and(mask, U32.not(Game.piece_mask(piece))), piece}} : Maybe<&2, Game.Turn>}

# Guarantees: an accepted draw preserves every other piece's effective-bag bit.
# Why it matters: consuming one tetromino must not silently remove another.
law other_piece_preserved:
  for board: Game.Board
  for +mask: U32
  for +piece: Game.Piece
  for +other: Game.Piece
  for different: {piece != other : Game.Piece}
  State.OtherPiece(Game.refill(mask, U32.is_zero(mask)), other, Game.draw(Game.State{board, mask}, piece))

# Guarantees: the real initial bag contains only the seven standard piece bits.
# Why it matters: subset preservation needs a valid starting point.
law initial_bag_valid:
  State.BagValid(State.state_bag(Game.init()))

# Guarantees: a successful draw from a seven-bit bag leaves a seven-bit remaining bag, including refill.
# Why it matters: internal raw constructors must not introduce extra pieces along admitted draws.
law draw_bag_preserved:
  for +state: Game.State
  for +piece: Game.Piece
  for valid: State.BagValid(State.state_bag(state))
  State.DrawBagValid(Game.draw(state, piece))

# Guarantees: a successful play retains the seven-bit bag subset contract supplied by its turn.
# Why it matters: board placement and clearing must not corrupt draw bookkeeping.
law play_bag_preserved:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: State.BagValid(State.turn_bag(turn))
  State.PlayBagValid(Game.play(turn, rotation, column))

# Guarantees: every accepted draw removes exactly one physical set bit from the effective bag, after any refill.
# Why it matters: exact seven-draw accounting needs a decreasing count tied to actual draw, rather than a popcount assumption.
law draw_removes_one:
  for +state: Game.State
  for +piece: Game.Piece
  State.DrawCount(Game.refill(State.state_bag(state), U32.is_zero(State.state_bag(state))), Game.draw(state, piece))

# Guarantees: Every recorded accepted draw within one non-refilling epoch consumes one bit, across the whole history.
# Why it matters: This lifts exact executable draw counting by induction; the remaining count is not assumed.
law bag_epoch_count:
  for +records: +List<History.BagDraw>
  for +start: U32
  for +end: U32
  for epoch: History.Epoch(start, records, end)
  {Nat.add(History.length(records), Cells.column_count(end)) == Cells.column_count(start) : Nat}

# Guarantees: Any accepted non-refilling epoch starting from a full bag has at most seven draws.
# Why it matters: The count bounds the whole epoch, not only a single draw.
law bag_epoch_bound:
  for +records: +List<History.BagDraw>
  for +end: U32
  for epoch: History.Epoch(127, records, end)
  {Nat.is_le(History.length(records), 7n) == True{} : Bool}

# Guarantees: After seven accepted draws in a full-bag epoch, the remaining physical mask is exactly zero.
# Why it matters: A new refill can begin only after the entire seven-piece bag is consumed.
law seven_draws_exhaust_bag:
  for +records: +List<History.BagDraw>
  for +end: U32
  for epoch: History.Epoch(127, records, end)
  for seven: {History.length(records) == 7n : Nat}
  {end == 0 : U32}

# Guarantees: A named tetromino occurs at most once in every actual non-refilling prefix beginning with a full bag.
# Why it matters: This lifts selected-bit removal and other-bit preservation to arbitrary accepted draw histories.
law bag_prefix_no_repeat:
  for +records: +List<History.BagDraw>
  for +query: Game.Piece
  for +end: U32
  for epoch: History.Epoch(127, records, end)
  {Nat.is_le(BagHistorySpec.occurrences(records, query), 1n) == True{} : Bool}

# Guarantees: Every actual complete full-to-empty bag has seven draws and exactly one occurrence of every named tetromino.
# Why it matters: Neither length seven nor a permutation premise is assumed; both are derived from executable draw facts.
law full_bag_exactly_once:
  for +records: +List<History.BagDraw>
  for +query: Game.Piece
  for epoch: History.Epoch(127, records, 0)
  BagHistorySpec.BagSummary(records, query)

# Guarantees: Every complete bag in an arbitrary finite sequence of full-to-empty epochs has seven draws and each named piece exactly once.
# Why it matters: The exhausted-to-fresh draw equality supplies the bag-boundary refill contract; this remains bag-only history, separate from board survival.
law all_bags_exactly_once:
  for +records: +List<+List<History.BagDraw>>
  for +query: Game.Piece
  for history: BagHistorySpec.Batches(records)
  BagHistorySpec.AllOnce(records, query)

# Guarantees: concatenating supplied complete fresh epochs is an actual continuous accepted draw trace, using automatic refill at each zero mask.
# Why it matters: batch exactly-once summaries must connect to executable exhausted-to-full transitions instead of resetting a second model by assumption.
law bag_batches_are_continuous:
  for +batches: +List<+List<History.BagDraw>>
  for history: BagHistorySpec.Batches(batches)
  BagRunSpec.Run(BagRunSpec.flatten(batches), 127, BagRunSpec.end_mask(batches))

# Guarantees: Every successful placement preserves the turn remaining mask exactly, not only its seven-bit range.
# Why it matters: A piece is consumed once at draw; placement/clearing must not consume another bit or change bag phase.
law play_preserves_remaining:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  State.PlayMask(State.turn_bag(turn), Game.play(turn, rotation, column))

# Guarantees: Projecting any actual successful game history yields an exact continuous accepted bag draw trace with the actual endpoint masks.
# Why it matters: This connects bag-only observations to board-evolving draw/play execution; it does not itself partition complete and partial bags.
law game_history_bag_trace:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for history: History.GameHistory(records, start, end)
  BagRunSpec.Run(BagRunSpec.project(records), State.state_bag(start), State.state_bag(end))

# Guarantees: Every continuous accepted draw trace starting at a fresh mask decomposes in order into complete seven-piece epochs and one final unexhausted prefix, with automatic refill at exhaustion.
# Why it matters: Complete-bag exactly-once facts now apply to arbitrary accepted traces, without supplying a bag partition as a premise; exhausted endpoints have an empty prefix viewed before refill.
law continuous_bag_partition:
  for +records: +List<History.BagDraw>
  for +end: U32
  for run: BagRunSpec.Run(records, 127, end)
  BagPartitionSpec.BagPartition<records, end>

# Guarantees: Every actual successful new-game history has an exact ordered partition of its projected draws into complete bags and a final prefix ending at the normalized pre-draw mask.
# Why it matters: This attaches whole-sequence seven-bag accounting to the executable board-evolving game; it assumes successful play rather than guaranteeing a next successful move.
law game_history_bag_partition:
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for history: History.GameHistory(records, Game.init(), end)
  BagPartitionSpec.BagPartition<BagRunSpec.project(records), State.state_bag(end)>

# 06. Occupancy and height

# Guarantees: The fast column predicate accepts exactly a low run of occupied bits followed only by zero bits, for every raw U32 including zero and all ones.
# Why it matters: Compact boundary profiles must not silently accept buried holes; the proof covers increment wrap rather than assuming a live-column bound.
law solid_column_exact:
  for +column: U32
  {Solid.column(column) == Solid.column_prefix(column) : Bool}

# Guarantees: SolidBoundary membership is exactly an exhausted bag, a maximum-height bound, and contiguous floor prefixes in all ten raw columns.
# Why it matters: Stronger search targets need a proved interpretation; valid-board admission and safe continuation remain separate checks.
law solid_boundary_exact:
  for +height: Nat
  for +board: Game.Board
  for +remaining: U32
  {Return.target(Return.SolidBoundary{height},Game.State{board,remaining}) ==
    Bool.and(Return.boundary(height,Game.State{board,remaining}),Solid.prefixes(board)) : Bool}

# Guarantees: Every raw ten-column board with no complete row and actual maximum column height at most height contains at most nine times height physical cells.
# Why it matters: Successful normalized endpoints at height eight can hold at most seventy-two cells, so return searches cannot budget for eighty occupied cells there.
law normalized_occupancy_capacity:
  for +board: Game.Board
  for +height: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  for within: {Nat.is_le(Return.board_height(board),height) == True{} : Bool}
  {Nat.is_le(Cells.total(board),Nat.mul(9n,height)) == True{} : Bool}

# Guarantees: the occupied-row mask marks exactly the rows with a cell in any of the ten columns, including overflow.
# Why it matters: height reasoning must observe every column and every physical row.
law occupied_rows_exact:
  for +board: Game.Board
  for +row: Nat
  {Cells.cell(Occupancy.rows(board),row) == Occupancy.at(board,row) : Bool}

# Guarantees: deleting any physical row commutes with taking the occupied-row mask; indices >=32 are identity.
# Why it matters: clearing must transform collective row coverage in the same way as the actual board.
law occupied_rows_collapse:
  for +board: Game.Board
  for +row: Nat
  {Occupancy.rows(Game.collapse(board,U32.sub(U32.shln(1,row),1))) ==
    Game.collapse_col(Occupancy.rows(board),U32.sub(U32.shln(1,row),1)) : U32}

# Guarantees: if every row below the highest cell is occupied somewhere, deleting any row preserves that property.
# Why it matters: a height envelope based on collective coverage must survive each clearing splice; individual holes are allowed.
law packed_rows_collapse:
  for +board: Game.Board
  for +row: Nat
  for packed: {Occupancy.packed(board) == True{} : Bool}
  {Occupancy.packed(Game.collapse(board,U32.sub(U32.shln(1,row),1))) == True{} : Bool}

# Guarantees: actual clearing preserves collective packed-row coverage, given it on entry, for all clearing parameters.
# Why it matters: this establishes the clearing half of a proposed reachable-board invariant; it does not establish placement preservation.
law packed_rows_clear:
  for fuel: Nat
  for mask: U32
  for +board: Game.Board
  for count: Nat
  for done: Bool
  for packed: {Occupancy.packed(board) == True{} : Bool}
  {Occupancy.packed(Occupancy.result(Game.clear(fuel,mask,board,count,done))) == True{} : Bool}

# Guarantees: a horizontally fitting canonical hard drop from a live board preserves collective row coverage, given it on entry.
# Why it matters: temporary overflow and individual column holes must not invalidate a reachable-board invariant.
law packed_rows_merge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for packed: {Occupancy.packed(board) == True{} : Bool}
  for fits: {Nat.is_le(column,Nat.sub(10n,Placement.shape_width(Game.shape(piece,rotation)))) == True{} : Bool}
  {Occupancy.packed(Game.merge(board,Game.shape(piece,rotation),column)) == True{} : Bool}

# Guarantees: every successful canonical play from a live collectively packed board returns a collectively packed successor.
# Why it matters: the invariant must compose actual placement, clearing and success classification without assuming future move availability.
law packed_rows_play:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for packed: {Occupancy.packed(board) == True{} : Bool}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  {Occupancy.packed(State.state_board(next)) == True{} : Bool}

# Guarantees: every finite actual successful draw/play history starting at init ends with collective prefix-one row coverage.
# Why it matters: this excludes globally gapped raw boards from reachable states while leaving safe continuation and survival open.
law packed_rows_history:
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for history: History.GameHistory(records,Game.init(),end)
  {Occupancy.packed(State.state_board(end)) == True{} : Bool}

# Guarantees: the maximum column height equals the height of their complete occupied-row OR, including overflow.
# Why it matters: search height bounds and collective-row proofs must measure the same physical board.
law occupied_height_exact:
  for +board: Game.Board
  {Game.height(Occupancy.rows(board)) == Return.board_height(board) : Nat}

# Guarantees: a raw prefix-one word has height equal to its structural set-bit count, including zero and all ones.
# Why it matters: deleting an occupied level must lower collective height by one on a packed board.
law packed_height_count:
  for +column: U32
  for packed: {Solid.column_prefix(column) == True{} : Bool}
  {Game.height(column) == Cells.column_count(column) : Nat}

# Guarantees: deleting any actual full row from a collectively packed board lowers height by exactly one.
# Why it matters: globally gapped raw boards must not silently justify a one-row height-change bound.
law packed_full_row_height:
  for +board: Game.Board
  for +row: Nat
  for packed: {Occupancy.packed(board) == True{} : Bool}
  for full: {Cells.full_at(board,row) == True{} : Bool}
  {1n+Return.board_height(Game.collapse(board,U32.sub(U32.shln(1,row),1))) == Return.board_height(board) : Nat}

# Guarantees: actual clear initialized from a packed board and its correct full-row mask satisfies after-height plus reported-lines equals before-height, for every fuel.
# Why it matters: finite-horizon bounds need exact height arithmetic even when fuel stops clearing early.
law packed_clear_height:
  for +fuel: Nat
  for +board: Game.Board
  for packed: {Occupancy.packed(board) == True{} : Bool}
  {Nat.add(Return.board_height(Occupancy.result(Game.clear(fuel,Game.full_rows(board),board,0n,U32.is_zero(Game.full_rows(board))))),
    State.lines(Game.clear(fuel,Game.full_rows(board),board,0n,U32.is_zero(Game.full_rows(board))))) == Return.board_height(board) : Nat}

# Guarantees: a fitting canonical hard drop from a live board keeps height between its old height and four more, before clearing.
# Why it matters: temporary overflow must be included in complete search envelopes.
law hard_drop_height_bounds:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for fits: {Nat.is_le(column,Nat.sub(10n,Placement.shape_width(Game.shape(piece,rotation)))) == True{} : Bool}
  {Nat.is_le(Return.board_height(board),Return.board_height(Game.merge(board,Game.shape(piece,rotation),column))) == True{} : Bool} &
  {Nat.is_le(Return.board_height(Game.merge(board,Game.shape(piece,rotation),column)),Nat.add(Return.board_height(board),4n)) == True{} : Bool}

# Guarantees: for successful play from a live packed board, successor-height plus actual reported-lines lies between old-height and four more.
# Why it matters: height bounds must compose placement and clearing without assuming that a safe response exists.
law successful_height_bounds:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for packed: {Occupancy.packed(board) == True{} : Bool}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  {Nat.is_le(Return.board_height(board),Nat.add(Return.board_height(State.state_board(next)),lines)) == True{} : Bool} &
  {Nat.is_le(Nat.add(Return.board_height(State.state_board(next)),lines),Nat.add(Return.board_height(board),4n)) == True{} : Bool}

# Guarantees: successful play from a live packed board has pre-clear merged height equal to successor height plus actual reported lines.
# Why it matters: temporary-height bounds must refer to the actual merged board, rather than an unrelated or guessed line count.
law successful_merge_height:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for packed: {Occupancy.packed(board) == True{} : Bool}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  {Return.board_height(Game.merge(board,Game.shape(piece,rotation),column)) == Nat.add(Return.board_height(State.state_board(next)),lines) : Nat}

# Guarantees: in any actual successful history from a valid packed start, either endpoint height is at most the other plus four per placement.
# Why it matters: fixed-memory horizon bounds must accumulate through actual draws, including bag refill.
law history_height_bounds:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for valid: State.StateValid(start)
  for packed: {Occupancy.packed(State.state_board(start)) == True{} : Bool}
  for history: History.GameHistory(records,start,end)
  {Nat.is_le(Return.board_height(State.state_board(end)),Nat.add(Return.board_height(State.state_board(start)),Nat.mul(4n,History.plays(records)))) == True{} : Bool} &
  {Nat.is_le(Return.board_height(State.state_board(start)),Nat.add(Return.board_height(State.state_board(end)),Nat.mul(4n,History.plays(records)))) == True{} : Bool}

# Guarantees: a middle state on two actual successful history segments from a valid packed start obeys the 20-row and both endpoint-cap envelopes.
# Why it matters: excluding a parent above the bound must preserve every history with the supplied endpoint caps and actual segment lengths.
law history_parent_envelope:
  for +prefix: +List<History.PlayRecord>
  for +suffix: +List<History.PlayRecord>
  for +start: Game.State
  for +middle: Game.State
  for +end: Game.State
  for +start_cap: Nat
  for +end_cap: Nat
  for valid: State.StateValid(start)
  for packed: {Occupancy.packed(State.state_board(start)) == True{} : Bool}
  for first: History.GameHistory(prefix,start,middle)
  for last: History.GameHistory(suffix,middle,end)
  for start_bound: {Nat.is_le(Return.board_height(State.state_board(start)),start_cap) == True{} : Bool}
  for end_bound: {Nat.is_le(Return.board_height(State.state_board(end)),end_cap) == True{} : Bool}
  {Nat.is_le(Return.board_height(State.state_board(middle)),HeightEnvelope.parent(start_cap,end_cap,History.plays(prefix),History.plays(suffix))) == True{} : Bool}

# Guarantees: the actual current merged board on a successful capped-endpoint history obeys the 24-row and both directional envelopes; remaining includes the current placement.
# Why it matters: inverse search must not discard a valid transient board by omitting the current drop from either horizon count.
law history_temporary_envelope:
  for +prefix: +List<History.PlayRecord>
  for +suffix: +List<History.PlayRecord>
  for +start: Game.State
  for +middle: Game.State
  for +next: Game.State
  for +end: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +lines: Nat
  for +start_cap: Nat
  for +end_cap: Nat
  for valid: State.StateValid(start)
  for packed: {Occupancy.packed(State.state_board(start)) == True{} : Bool}
  for first: History.GameHistory(prefix,start,middle)
  for accepted: {State.play_draw(Game.draw(middle,piece),rotation,column) == Game.Played{next,lines} : Game.Outcome}
  for last: History.GameHistory(suffix,next,end)
  for start_bound: {Nat.is_le(Return.board_height(State.state_board(start)),start_cap) == True{} : Bool}
  for end_bound: {Nat.is_le(Return.board_height(State.state_board(end)),end_cap) == True{} : Bool}
  {Nat.is_le(Return.board_height(Game.merge(State.state_board(middle),Game.shape(piece,rotation),column)),HeightEnvelope.temporary(start_cap,end_cap,History.plays(prefix),1n+History.plays(suffix))) == True{} : Bool}

# 07. Reflection

# Guarantees: reversing all ten board columns twice restores every original word.
# Why it matters: mirrored states can be mapped back without losing board data.
law reflection_board_involution:
  for value: Game.Board
  {Reflection.board(Reflection.board(value)) == value : Game.Board}

# Guarantees: canonical mirrored moves use the reversed packed shape columns.
# Why it matters: piece aliases and J rotation labels must preserve actual geometry.
law reflection_shape:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Reflection.shape(Game.shape(piece, rotation))
    == Game.shape(Reflection.piece(piece), Reflection.rotation(piece, rotation)) : Game.Shape}

# Guarantees: the exact full-row mask is invariant under column reversal.
# Why it matters: the actual engine supplies the same clearing mask after reflection.
law reflection_full_rows:
  for +value: Game.Board
  {Game.full_rows(value) == Game.full_rows(Reflection.board(value)) : U32}

# Guarantees: clearing with the same row mask preserves the mirror and line count.
# Why it matters: row removal must work in both orientations, including overflow.
law reflection_clear:
  for +fuel: Nat
  for +mask: U32
  for +value: Game.Board
  for +count: Nat
  for +done: Bool
  {Reflection.cleared(Game.clear(fuel, mask, value, count, done))
    == Game.clear(fuel, mask, Reflection.board(value), count, done) : Game.Board & Nat}

# Guarantees: clearing the actual detected rows commutes with board reflection.
# Why it matters: the complete clearing stage applies to arbitrary pre-clear boards.
law reflection_clear_full_rows:
  for +fuel: Nat
  for +value: Game.Board
  {Reflection.cleared(Game.clear(fuel, Game.full_rows(value), value, 0n, U32.is_zero(Game.full_rows(value))))
    == Game.clear(fuel, Game.full_rows(Reflection.board(value)), Reflection.board(value), 0n,
                  U32.is_zero(Game.full_rows(Reflection.board(value)))) : Game.Board & Nat}

# Guarantees: reflection preserves the actual post-clear ceiling decision.
# Why it matters: mirrored placements must agree on whether the game has ended.
law reflection_loss:
  for +value: Game.Board
  {Game.is_lost(value) == Game.is_lost(Reflection.board(value)) : Bool}

# Guarantees: a fitting canonical hard drop reflects its board, lines and terminal outcome.
# Why it matters: a mirrored search must preserve actual placements and ceiling behavior.
law reflection_legal_play:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  {Reflection.placement_outcome(Game.play(Game.Turn{board, remaining, piece}, rotation, column)) ==
    Game.play(Game.Turn{Reflection.board(board), remaining, Reflection.piece(piece)},
      Reflection.rotation(piece, rotation), Reflection.column(Placement.shape_width(Game.shape(piece, rotation)), column)) : Game.Outcome}

# Guarantees: reflection is its own inverse on the complete board and bag state.
# Why it matters: either orientation represents the same state pair for search.
law reflection_state_involution:
  for value: Game.State
  {Reflection.state(Reflection.state(value)) == value : Game.State}

# Guarantees: each reflected piece maps back to its original identity.
# Why it matters: available adversarial draws correspond in both directions.
law reflection_piece_involution:
  for piece: Game.Piece
  {Reflection.piece(Reflection.piece(piece)) == piece : Game.Piece}

# Guarantees: the actual new game is fixed by reflection.
# Why it matters: a proof starting in the quotient still starts at Game.init.
law reflection_initial_state:
  {Reflection.state(Game.init()) == Game.init() : Game.State}

# Guarantees: the mirrored state accepts or rejects the mirrored draw symmetrically.
# Why it matters: available draws, exhaustion and consumption define the adversary.
law reflection_draw:
  for +state: Game.State
  for +piece: Game.Piece
  {Reflection.drawn(Game.draw(state, piece)) ==
    Game.draw(Reflection.state(state), Reflection.piece(piece)) : Maybe<&2, Game.Turn>}

# Guarantees: a fitting canonical move commutes with full game reflection.
# Why it matters: both the physical board and the remaining bag must be reflected.
law reflection_play:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  {Reflection.outcome(Game.play(Game.Turn{board, remaining, piece}, rotation, column)) ==
    Game.play(Reflection.turn(Game.Turn{board, remaining, piece}),
      Reflection.rotation(piece, rotation), Reflection.column(Placement.shape_width(Game.shape(piece, rotation)), column)) : Game.Outcome}

# 08. Online policies and entry

# Guarantees: a successful response chosen on a reflected turn plays on the physical board.
# Why it matters: one stored response can cover either orientation without future-piece input.
law reflection_policy_reply:
  for +state: Game.State
  for +piece: Game.Piece
  for +proxy: Game.Turn
  for +choice: Policy.AtlasMove
  for +next: Game.State
  for +lines: Nat
  for drawn: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>}
  for played: {Policy.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome}
  {ReflectionPolicy.replay(state, piece, choice) == Some{Game.Played{Reflection.state(next), lines}} : Maybe<&2, Game.Outcome>}

# Guarantees: a successful reflected reply inherits orbit membership of the representative successor.
# Why it matters: checking successors needs one stored state per mirrored pair.
law reflection_policy_orbit_step:
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for +proxy: Game.Turn
  for +choice: Policy.AtlasMove
  for +next: Game.State
  for +lines: Nat
  for drawn: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>}
  for played: {Policy.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome}
  for member: {ReflectionPolicy.orbit_member(next, representatives) == True{} : Bool}
  ReflectionPolicy.OrbitStep(representatives, ReflectionPolicy.replay(state, piece, choice))

# A checked representative policy covers the physical step after every legal draw.
law reflection_policy_closed_step:
  for +policy: +List<Policy.AtlasRule>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {ReflectionPolicy.closed(policy, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  ReflectionPolicy.OrbitContinuation(representatives, ReflectionPolicy.advance(policy, representatives, state, piece))

# Every finite legal prefix stays safe from any state in the checked orbits.
law reflection_policy_closed_prefix:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +checked: {ReflectionPolicy.closed(policy, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  {ReflectionPolicy.run(pieces, policy, representatives)(state) == True{} : Bool}

# New-game safety uses the actual empty board and full bag.
law reflection_policy_closed_new_game:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +representatives: +List<Game.State>
  for +checked: {ReflectionPolicy.closed(policy, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(Game.init(), representatives) == True{} : Bool}
  {ReflectionPolicy.run(pieces, policy, representatives)(Game.init()) == True{} : Bool}

# Check results from one policy shard and the remaining shards combine over the same universe.
# Why it matters: a coordinator can combine independently checked local obligations.
law policy_shards_join:
  for +local: +List<Game.State>
  for +policy: +List<Policy.AtlasRule>
  for +rest: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for head: {ReflectionPolicy.check_entries(local, policy, representatives) == True{} : Bool}
  for tail: {PolicyShards.check_shards(rest, representatives) == True{} : Bool}
  {PolicyShards.check_shards(Con{PolicyShards.Shard{local, policy}, rest}, representatives) == True{} : Bool}

# Each legal draw from a covered orbit plays safely using a checked local shard.
# Why it matters: reply tables can be checked separately against the same global set.
law policy_shards_closed_step:
  for +shards: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {PolicyShards.closed(shards, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  ReflectionPolicy.OrbitContinuation(representatives, PolicyShards.advance(shards, state, piece))

# Every finite legal prefix from an included orbit stays safe across shard changes.
# Why it matters: local policy proofs compose for arbitrary sequences of bags.
law policy_shards_closed_prefix:
  for +pieces: +List<Game.Piece>
  for +shards: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +checked: {PolicyShards.closed(shards, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  {PolicyShards.run(pieces, shards)(state) == True{} : Bool}

# A checked partitioned policy covers the actual empty board when its orbit is included.
# Why it matters: the opening needs the canonical full bag.
law policy_shards_closed_new_game:
  for +pieces: +List<Game.Piece>
  for +shards: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for +checked: {PolicyShards.closed(shards, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(Game.init(), representatives) == True{} : Bool}
  {PolicyShards.run(pieces, shards)(Game.init()) == True{} : Bool}

# A checked entry plan reaches the target orbit set after enough legal draws.
# A shorter prefix may wait. A rejected draw must come from the actual bag.
law policy_entry_arrival:
  for +plan: PolicyEntry.Plan
  for +pieces: +List<Game.Piece>
  for +safe: +List<Game.State>
  for +state: Game.State
  for +checked: {PolicyEntry.checked(plan, safe) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, PolicyEntry.start(plan, safe)) == True{} : Bool}
  PolicyEntry.Entered(safe, PolicyEntry.enough(plan, pieces), PolicyEntry.enter(plan, pieces)(state))

# An entry plan and a closed policy together cover every legal prefix from a new game.
# Why it matters: the empty board can be outside the recurring set.
law policy_entry_new_game:
  for +plan: PolicyEntry.Plan
  for +pieces: +List<Game.Piece>
  for +safe: +List<Game.State>
  for +shards: +List<PolicyShards.Shard>
  for checked: {PolicyEntry.checked(plan, safe) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(Game.init(), PolicyEntry.start(plan, safe)) == True{} : Bool}
  for closed: {PolicyShards.closed(shards, safe) == True{} : Bool}
  {PolicyEntry.survives(PolicyEntry.enter(plan, pieces)(Game.init()), shards) == True{} : Bool}

# A stored exact state is found anywhere in the policy's representative list.
law policy_member_complete:
  for +nodes: +List<Game.State>
  for +state: Game.State
  for found: Policy.Member(state, nodes)
  {Policy.member(state, nodes) == True{} : Bool}

# The head response takes priority whenever it matches the current visible turn.
law policy_choose_first_match:
  for +turn: Game.Turn
  for +key: Game.Turn
  for +move: Policy.AtlasMove
  for +rest: +List<Policy.AtlasRule>
  for same: {Policy.turn_same(turn, key) == True{} : Bool}
  {Policy.choose(Con{Policy.AtlasRule{key, move}, rest}, turn) == move : Policy.AtlasMove}

# Guarantees: the finite-certificate state comparator accepts exactly equal boards and remaining masks, across all stored bits.
# Why it matters: finite membership and policy closure must not silently identify distinct physical or bag states.
law state_equality_exact:
  for +left: Game.State
  for +right: Game.State
  ({EqualitySpec.state_same(left, right) == True{} : Bool} -> {left == right : Game.State}) &
  ({left == right : Game.State} -> {EqualitySpec.state_same(left, right) == True{} : Bool})

# Guarantees: The selected-policy predecessor Boolean is equivalent to successful in-set responses for all seven current-piece cases.
# Why it matters: A policy table fixes each response from the visible turn, before any later draw; this checks that witness policy, not existence over all possible policies.
law policy_predecessor_exact:
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  ({Policy.predecessor(policy, nodes, state) == True{} : Bool} -> Policy.Local(policy, nodes, state)) &
  (Policy.Local(policy, nodes, state) -> {Policy.predecessor(policy, nodes, state) == True{} : Bool})

# Guarantees: Every member of an accepted finite certificate has a live normalized board and a seven-bit bag subset.
# Why it matters: Malformed or terminal bag encodings must not pass by rejecting every draw.
law closed_policy_admitted:
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  for checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for membership: {Policy.member(state, nodes) == True{} : Bool}
  Policy.Admitted(state)

# Guarantees: Every available current draw from a member of an accepted certificate receives a successful policy move returning a member.
# Why it matters: This is actual executable online closure, including bag consumption/refill and complete successor state.
law closed_policy_response:
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for membership: {Policy.member(state, nodes) == True{} : Bool}
  Policy.GoodDraw(policy, nodes, Game.draw(state, piece))

# Guarantees: One fixed accepted lookup policy survives every finite legal draw prefix from every member.
# Why it matters: Induction uses the same table at every step; illegal draw prefixes impose no future obligation.
law closed_policy_all_prefixes:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  for +checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for membership: {Policy.member(state, nodes) == True{} : Bool}
  {Policy.run(pieces, policy)(state) == True{} : Bool}

# Guarantees: An accepted certificate containing init protects every finite legal prefix from the actual new game under one fixed policy.
# Why it matters: This is conditional certificate soundness; an actual nonempty accepting certificate and initial membership still must be supplied.
law closed_policy_new_game:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for initial: {Policy.member(Game.init(), nodes) == True{} : Bool}
  {Policy.run(pieces, policy)(Game.init()) == True{} : Bool}

# Guarantees: The existential predecessor accepts exactly when each available current piece has a successful in-set response among the 40 candidate actions.
# Why it matters: The environment chooses the current piece before a move is chosen; unavailable draws are excluded and no later draw enters the check.
law controllable_predecessor_exact:
  for +nodes: +List<Game.State>
  for +state: Game.State
  ({Predecessor.cpre(nodes, state) == True{} : Bool} -> Predecessor.Meaning(nodes, state)) &
  (Predecessor.Meaning(nodes, state) -> {Predecessor.cpre(nodes, state) == True{} : Bool})

# 09. Return certificates

# Guarantees: Accepting a finite return tree gives admitted states, successful actual responses for every legal next piece, and a target at every reached leaf.
# Why it matters: Parallel producers must supply one online branching strategy; separate plans chosen with knowledge of future bag orders cannot satisfy this contract. Target closure is a separate obligation.
law return_tree_sound:
  for +tree: Return.ReturnTree
  for +goal: Return.ReturnTarget
  for +state: Game.State
  for checked: {Return.check(tree, goal, state) == True{} : Bool}
  Return.Meaning(tree, goal, state)

# Guarantees: For any board and target, a nonempty Respond program has the same checker result from an exhausted mask as from a full bag, with identical edges and descendants.
# Why it matters: A reusable return program must take its next draw through the actual refill transition. This equality does not assert acceptance, and does not apply to an immediately finishing program.
law return_tree_refills:
  for +board: Game.Board
  for +goal: Return.ReturnTarget
  for +o: Return.ReturnEdge
  for +i: Return.ReturnEdge
  for +s: Return.ReturnEdge
  for +z: Return.ReturnEdge
  for +t: Return.ReturnEdge
  for +l: Return.ReturnEdge
  for +j: Return.ReturnEdge
  {Return.check(Return.Respond{o, i, s, z, t, l, j}, goal, Game.State{board, 0}) ==
   Return.check(Return.Respond{o, i, s, z, t, l, j}, goal, Game.State{board, 127}) : Bool}

# Guarantees: Every accepted postorder graph supplies a nonempty checked online return tree from the exact requested state, with structural response depth at most the supplied bound.
# Why it matters: Shared finite certificates must justify real online play and finite progress before their target can be used in a continuing strategy; target closure is still separate.
law return_graph_sound:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  for checked: {ReturnDag.accepts(nodes, goal, root, state, depth) == True{} : Bool}
  ReturnDag.Program(goal, state, depth)

# Guarantees: Checking a postorder graph supplies a separate nonempty finite return program for every listed row, including rows unreachable from another selected root. An empty list supplies Unit and no root.
# Why it matters: A suffix bank may expose many independent roots; checking only one root must not leave the other stored policies unjustified. Initial reachability and target closure remain separate.
law return_graph_all_rows:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for checked: {ReturnDag.check(nodes, goal) == True{} : Bool}
  ReturnDag.Programs(nodes, goal)

# A checked entry tree and a closed bank of nonempty return programs cover every legal prefix.
# Why it matters: verified finite programs can be reused after reaching any bank state.
law return_bank_prefix:
  for +pieces: +List<Game.Piece>
  for +rows: +List<ReturnBank.Row>
  for +entry: Return.ReturnTree
  for +state: Game.State
  for closed: {ReturnBank.closed(rows) == True{} : Bool}
  for accepted: {Return.check(entry, Return.Atlas{ReturnBank.starts(rows)}, state) == True{} : Bool}
  {ReturnBank.run(pieces, rows, entry)(state) == True{} : Bool}

# A checked entry from actual init can use the bank once it reaches a bank state.
law return_bank_new_game:
  for +pieces: +List<Game.Piece>
  for +rows: +List<ReturnBank.Row>
  for +entry: Return.ReturnTree
  for closed: {ReturnBank.closed(rows) == True{} : Bool}
  for accepted: {Return.check(entry, Return.Atlas{ReturnBank.starts(rows)}, Game.init()) == True{} : Bool}
  {ReturnBank.run(pieces, rows, entry)(Game.init()) == True{} : Bool}

# An accepted graph exposes a checked cursor at the requested physical state and rank.
law return_cursor_root:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +id: Nat
  for +state: Game.State
  for +depth: Nat
  for accepted: {ReturnDag.accepts(nodes, goal, id, state, depth) == True{} : Bool}
  ReturnCursor.Selected(ReturnCursor.find(nodes, id), goal, state, depth)

# An actual reply at a checked cursor either reaches the target at rank one or follows a checked lower-rank row.
# Why it matters: replay follows shared rows without expanding their descendants into a tree.
law return_cursor_step:
  for +cursor: ReturnCursor.Cursor
  for +piece: Game.Piece
  for +goal: Return.ReturnTarget
  for checked: {ReturnCursor.valid(cursor, goal) == True{} : Bool}
  ReturnCursor.Good(ReturnCursor.advance(cursor, piece), goal, ReturnDag.rank(ReturnCursor.node(cursor)))

# Completing a graph in a closed bank opens another checked cursor at the exact successor.
law return_graph_bank_restart:
  for +bank: +List<ReturnGraphBank.Program>
  for +state: Game.State
  for closed: {ReturnGraphBank.closed(bank) == True{} : Bool}
  for arrived: {Return.check(Return.Finish{}, Return.Atlas{ReturnGraphBank.starts(bank)}, state) == True{} : Bool}
  ReturnGraphBank.Ready(ReturnGraphBank.lookup(bank, state), state, Return.Atlas{ReturnGraphBank.starts(bank)})

# Accepted entry and closure cover every legal prefix using shared graph rows.
law return_graph_bank_prefix:
  for +pieces: +List<Game.Piece>
  for +bank: +List<ReturnGraphBank.Program>
  for +graph: +List<ReturnDag.DagNode>
  for +root: Nat
  for +depth: Nat
  for +state: Game.State
  for closed: {ReturnGraphBank.closed(bank) == True{} : Bool}
  for accepted: {ReturnDag.accepts(graph, Return.Atlas{ReturnGraphBank.starts(bank)}, root, state, depth) == True{} : Bool}
  {ReturnGraphBank.run(pieces, bank, ReturnCursor.find(graph, root)) == True{} : Bool}

# An accepted graph from actual init gives a new-game strategy when paired with a closed graph bank.
law return_graph_bank_new_game:
  for +pieces: +List<Game.Piece>
  for +bank: +List<ReturnGraphBank.Program>
  for +graph: +List<ReturnDag.DagNode>
  for +root: Nat
  for +depth: Nat
  for closed: {ReturnGraphBank.closed(bank) == True{} : Bool}
  for accepted: {ReturnDag.accepts(graph, Return.Atlas{ReturnGraphBank.starts(bank)}, root, Game.init(), depth) == True{} : Bool}
  {ReturnGraphBank.run(pieces, bank, ReturnCursor.find(graph, root)) == True{} : Bool}

# A checked block of newest rows and its checked suffix compose over the exact original row table.
law return_graph_prefix_join:
  for +count: Nat
  for +rows: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +head: {SharedReturnGraph.check_prefix(count, rows, goal) == True{} : Bool}
  for tail: {ReturnDag.check(SharedReturnGraph.suffix(count, rows), goal) == True{} : Bool}
  {ReturnDag.check(rows, goal) == True{} : Bool}

# A single shared row check and checked roots prove bank closure.
law shared_return_graph_closed:
  for +roots: +List<SharedReturnGraph.Root>
  for +graph: +List<ReturnDag.DagNode>
  for +checked: {SharedReturnGraph.closed(graph, roots) == True{} : Bool}
  {ReturnGraphBank.closed(SharedReturnGraph.attach(roots, graph)) == True{} : Bool}

# The shared-row closure checker and an accepted actual entry cover every legal prefix.
law shared_return_graph_new_game:
  for +pieces: +List<Game.Piece>
  for +roots: +List<SharedReturnGraph.Root>
  for +graph: +List<ReturnDag.DagNode>
  for +entry: +List<ReturnDag.DagNode>
  for +id: Nat
  for +depth: Nat
  for closed: {SharedReturnGraph.closed(graph, roots) == True{} : Bool}
  for accepted: {ReturnDag.accepts(entry, Return.Atlas{SharedReturnGraph.starts(roots)}, id, Game.init(), depth) == True{} : Bool}
  {ReturnGraphBank.run(pieces, SharedReturnGraph.attach(roots, graph), ReturnCursor.find(entry, id)) == True{} : Bool}

# For a checked table with N rows, a positive ID in range selects the same cursor
# as slot N minus ID in the newest-first proof list, including the exact older suffix.
law return_graph_row_address:
  for +newer: Nat
  for +rows: +List<ReturnDag.DagNode>
  for +zero_based_id: Nat
  for +goal: Return.ReturnTarget
  for checked: {ReturnDag.check(rows, goal) == True{} : Bool}
  for sized: {ReturnCursor.length(rows) == Nat.add(newer, 1n+zero_based_id) : Nat}
  {ReturnCursor.find(rows, 1n+zero_based_id) ==
    ReturnCursor.at(Nat.sub(ReturnCursor.length(rows), 1n+zero_based_id), rows) : Maybe<&2, ReturnCursor.Cursor>}

# Guarantees: Every accepted bounded graph yields a nonempty checked online return tree from the exact requested state, with structural depth at most the supplied bound.
# Why it matters: Early admitted target leaves may save work; existence of a finite return still does not establish safe-family closure.
law bounded_graph_sound:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  for checked: {BoundedReturnDag.accepts(nodes,goal,root,state,depth) == True{} : Bool}
  ReturnDag.Program(goal,state,depth)

# Guarantees: Every exact-checker success is accepted by the bounded checker with the same graph, target, root, state and depth.
# Why it matters: The additional lane preserves all existing exact certificates; the converse is intentionally not claimed.
law bounded_graph_refines_exact:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  for checked: {ReturnDag.accepts(nodes,goal,root,state,depth) == True{} : Bool}
  {BoundedReturnDag.accepts(nodes,goal,root,state,depth) == True{} : Bool}

# Guarantees: No empty node list is accepted, even if the requested state already satisfies the target.
# Why it matters: A return certificate must make at least one successful response before terminating.
law bounded_graph_rejects_empty:
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  {BoundedReturnDag.accepts([],goal,root,state,depth) == False{} : Bool}

# Guarantees: A zero reference at every positive continuation rank equals the admitted Finish check at the actual successor.
# Why it matters: Ending before the budget runs out still requires both state admission and the complete target predicate.
law bounded_terminal_exact:
  for +depth: Nat
  for +state: Game.State
  for +older: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  {BoundedReturnDag.continuation(1n+depth,0n,state,older,goal) == Return.check(Return.Finish{},goal,state) : Bool}

# 10. Potential and budgets

# Guarantees: The arithmetic overhang mask retains exactly the occupied cells above a column's first empty bit, for every raw U32.
# Why it matters: A return-search cost must identify the intended rows, including increment wrap, rather than merely detect some non-prefix columns.
law potential_overhang_exact:
  for +column: U32
  {Potential.overhang(column) == Potential.overhang_spec(column) : U32}

# Guarantees: Removing an occupied row from a raw column commutes with extracting its overhang cells.
# Why it matters: A full-row clear cannot change which surviving old cells lie above gaps; no playable-height assumption is needed for this scalar fact.
law potential_overhang_full_row:
  for +column: U32
  for +row: Nat
  for full: {Cells.cell(column,row) == True{} : Bool}
  {Potential.overhang(Game.collapse_col(column,U32.sub(U32.shln(1,row),1))) ==
    Game.collapse_col(Potential.overhang(column),U32.sub(U32.shln(1,row),1)) : U32}

# Guarantees: The potential is exactly the physical number of empty cells at rows containing any structurally specified overhang, across all ten raw columns.
# Why it matters: A zero or incomplete cost implementation must not satisfy only preservation and zero-on-target claims; the row-mask and counting interpretation are fixed separately.
law potential_exact:
  for +board: Game.Board
  {Potential.value(board) == Potential.value_spec(board) : Nat}

# Guarantees: Deleting a row that is occupied in all ten raw columns preserves the potential exactly.
# Why it matters: The search cost cannot be discharged for free by a genuine full-row clear; deleting a nonfull row is deliberately outside the premise.
law potential_full_row:
  for +board: Game.Board
  for +row: Nat
  for full: {Cells.full_at(board,row) == True{} : Bool}
  {Potential.value(Game.collapse(board,U32.sub(U32.shln(1,row),1))) == Potential.value(board) : Nat}

# Guarantees: Actual clearing from the board's true full-row mask preserves potential for every fuel limit and initial line count, even if clearing stops early.
# Why it matters: A later per-placement cost bound can reason through the real engine clear loop without assuming a complete clear or a supplied mask's correctness.
law potential_clear:
  for +fuel: Nat
  for +board: Game.Board
  for +count: Nat
  {Potential.cleared_value(Game.clear(fuel,Game.full_rows(board),board,count,U32.is_zero(Game.full_rows(board)))) ==
    Potential.value(board) : Nat}

# Guarantees: Every raw board whose columns are contiguous floor prefixes has zero potential; no converse or validity claim is made.
# Why it matters: Solid return targets are a zero-cost endpoint for the proposed necessary-work bound, while full-row boards still require separate admission checks.
law potential_solid_zero:
  for +board: Game.Board
  for solid: {Solid.columns(board) == True{} : Bool}
  {Potential.value(board) == 0n : Nat}

# Guarantees: From any normalized live starting board, an actual successful Game.play decreases potential by at most four; invalid and losing outcomes assert no bound.
# Why it matters: A return-search cutoff needs the real hard-drop geometry as well as four-cell addition and clearing invariance; this law does not promise a safe move.
law potential_play_bound:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: State.BoardValid(State.turn_board(turn))
  Potential.PlayBound(State.turn_board(turn),Game.play(turn,rotation,column))

# Guarantees: Every actual successful history from a valid board to solid columns has initial potential at most four times its number of placements.
# Why it matters: Reaching a solid target in a finite placement horizon requires enough new cells; the theorem neither constructs a history nor proves an online survival strategy.
law potential_history_bound:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for valid: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records,start,end)
  for solid: {Solid.columns(State.state_board(end)) == True{} : Bool}
  {Nat.is_le(Potential.value(State.state_board(start)),Nat.mul(History.plays(records),4n)) == True{} : Bool}

# Guarantees: Every actual successful history from a valid board to solid columns within the placement-depth limit has prunable(start,depth) equal to false.
# Why it matters: A true cutoff excludes this finite solid-return goal; it does not classify the board as losing in general or guarantee that an unpruned board has a return.
law potential_pruning_sound:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for +depth: Nat
  for valid: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records,start,end)
  for solid: {Solid.columns(State.state_board(end)) == True{} : Bool}
  for within: {Nat.is_le(History.plays(records),depth) == True{} : Bool}
  {Potential.prunable(State.state_board(start),depth) == False{} : Bool}

# Guarantees: For every raw board and natural depth, pruning is exactly the strict comparison of four times depth against the independently specified physical potential.
# Why it matters: An always-false filter or an off-by-one cutoff must not satisfy only the no-false-rejection theorem; equality at the placement budget remains unpruned.
law potential_pruning_exact:
  for +board: Game.Board
  for +depth: Nat
  {Potential.prunable(board,depth) == Nat.is_lt(Nat.mul(depth,4n),Potential.value_spec(board)) : Bool}

# Guarantees: Every successful history from a valid starting board, ending with potential at most cap and using at most depth placements, is not pruned by the endpoint-budget filter.
# Why it matters: First-bag searches may finish at admitted hole-containing bridge roots; their allowed terminal potential cannot be silently replaced by zero.
law return_budget_sound:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for +depth: Nat
  for +cap: Nat
  for valid: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records,start,end)
  for terminal: {Nat.is_le(Potential.value(State.state_board(end)),cap) == True{} : Bool}
  for within: {Nat.is_le(History.plays(records),depth) == True{} : Bool}
  {Potential.prunable_to(State.state_board(start),depth,cap) == False{} : Bool}

# Guarantees: On every raw board and natural depth/cap, the filter is exactly cap plus four times depth strictly below the physical potential specification.
# Why it matters: Equality remains unpruned, and an always-false filter must not satisfy only the no-false-rejection claim.
law return_budget_exact:
  for +board: Game.Board
  for +depth: Nat
  for +cap: Nat
  {Potential.prunable_to(board,depth,cap) == Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),Potential.value_spec(board)) : Bool}

# Guarantees: At terminal cap zero the new filter equals the existing solid-return potential cutoff on every raw board and depth.
# Why it matters: The generalized interface preserves the earlier proved pruning contract.
law return_budget_zero:
  for +board: Game.Board
  for +depth: Nat
  {Potential.prunable_to(board,depth,0n) == Potential.prunable(board,depth) : Bool}

# Guarantees: Every natural-number local height/cell/deficit tuple satisfying the density equation and caps 40/48 has height at most seventeen.
# Why it matters: This establishes the numeric local bound; deriving that contract from a regional controller and embedding it in Game remain separate obligations.
law regional_local_height:
  for +height: Nat
  for +cells: Nat
  for +deficit: Nat
  for budget: RegionalBudget.LocalBudget(height,cells,deficit)
  {Nat.is_le(height,17n) == True{} : Bool}

# Guarantees: Every natural-number raised-region tuple satisfying the explicit local budget, other-cell cap, piece-imbalance bound and conservation equation has height plus offset at most twenty.
# Why it matters: The proposed two-region strategy needs this arithmetic bound, but this claim supplies neither a closed controller nor the actual Game refinement establishing its hypotheses.
law regional_raised_height:
  for +height: Nat
  for +offset: Nat
  for +cells: Nat
  for +other: Nat
  for +deficit: Nat
  for +played: Nat
  for +other_played: Nat
  for budget: RegionalBudget.RaisedBudget(height,offset,cells,other,deficit,played,other_played)
  {Nat.is_le(Nat.add(height,offset),20n) == True{} : Bool}

# Guarantees: On every live board, every catalog piece/rotation and drop column preserve a selected column's empty bottom cell and occupied next cell during the actual pre-clear merge.
# Why it matters: Hard drops cannot fill underneath this cover; this concerns merge before row clearing, not the complete play transition.
law floor_barrier_merge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +index: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for blocked: FloorBarrier.Blocked(FloorBarrier.at(board,index))
  FloorBarrier.Blocked(FloorBarrier.at(Game.merge(board,Game.shape(piece,rotation),column),index))

# Guarantees: On every raw board with a selected column's low bits equal to binary ten, a bottom-prefix full-row mask must be zero.
# Why it matters: Together with merge preservation, this identifies the obstruction in the experimental prefix-only restriction; canonical Tetris permits other row masks.
law floor_barrier_prefix:
  for +board: Game.Board
  for +index: Nat
  for blocked: FloorBarrier.Blocked(FloorBarrier.at(board,index))
  for prefix: FloorBarrier.Prefix(Game.full_rows(board))
  {Game.full_rows(board) == 0 : U32}

# 11. Inverse transitions and partitions

# Guarantees: filtering selected one bits from any raw U32 column and restoring ones in those original row positions recovers it exactly.
# Why it matters: inverse row reconstruction must retain every original cell, including overflow and column holes.
law restore_filtered_column:
  for +column: U32
  for +removed: U32
  for covered: {U32.and(column,removed) == removed : U32}
  {RowRestore.column(Cells.filter_column(column,removed),removed) == column : U32}

# Guarantees: deleting any subset of a raw board's full rows and restoring them recovers all ten original columns.
# Why it matters: an inverse candidate may reconstruct an entire predecessor without assuming packedness or liveness.
law restore_filtered_board:
  for +board: Game.Board
  for +removed: U32
  for covered: {U32.and(Game.full_rows(board),removed) == removed : U32}
  {RowRestore.board(Cells.filter_board(board,removed),removed) == board : Game.Board}

# Guarantees: actual clearing with enough fuel and its canonical initial mask/done/count can be reversed using the original full-row mask.
# Why it matters: inverse row reconstruction must describe the executable clearing operation, not just a separate filter.
law restore_actual_clear:
  for +fuel: Nat
  for +board: Game.Board
  for enough: {Nat.is_le(Cells.column_count(Game.full_rows(board)),fuel) == True{} : Bool}
  {RowRestore.board(Occupancy.result(Game.clear(fuel,Game.full_rows(board),board,0n,U32.is_zero(Game.full_rows(board)))),Game.full_rows(board)) == board : Game.Board}

# Guarantees: cellwise OR cannot change full-row status outside the overlay's actual occupied rows.
# Why it matters: the inverse support argument must preserve untouched rows even on raw overflow boards.
law overlay_full_rows_frame:
  for +board: Game.Board
  for +sprite: Game.Board
  {U32.and(Game.full_rows(Placement.or_board(board,sprite)),U32.not(Occupancy.rows(sprite))) ==
    U32.and(Game.full_rows(board),U32.not(Occupancy.rows(sprite))) : U32}

# Guarantees: on a board without full rows, every merged full row lies in the landed sprite's actual occupied-row mask.
# Why it matters: inverse clear masks can be restricted to actual sprite rows rather than a four-row envelope.
law merge_rows_touch_sprite:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  {U32.and(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    U32.not(Occupancy.rows(Placement.sprite(board,Game.shape(piece,rotation),column)))) == 0 : U32}

# Guarantees: every full pre-clear merged row on a normalized board contains a cell from the actual landed sprite.
# Why it matters: the mask inclusion also agrees with independent per-cell row observations.
law merge_full_row_touched:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +row: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  for full: {Cells.full_at(Game.merge(board,Game.shape(piece,rotation),column),row) == True{} : Bool}
  {Occupancy.at(Placement.sprite(board,Game.shape(piece,rotation),column),row) == True{} : Bool}

# Guarantees: correctly initialized four-fuel clearing after a normalized merge reports no more lines than the sprite occupies distinct rows.
# Why it matters: orientation-sensitive bounds count rows before compaction rather than tetromino cells.
law clear_sprite_row_bound:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +normalized: {Game.full_rows(board) == 0 : U32}
  {Nat.is_le(State.lines(Game.clear(4n,Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    Game.merge(board,Game.shape(piece,rotation),column),0n,
    U32.is_zero(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column))))),
    Cells.column_count(Occupancy.rows(Placement.sprite(board,Game.shape(piece,rotation),column)))) == True{} : Bool}

# Guarantees: erasing a disjoint sprite from a raw cellwise OR overlay recovers the exact original board.
# Why it matters: inverse placement must remove only added cells while preserving every old cell.
law erase_disjoint_overlay:
  for +board: Game.Board
  for +sprite: Game.Board
  for disjoint: Placement.BoardDisjoint(board,sprite)
  {ParentRestore.erase(Placement.or_board(board,sprite),sprite) == board : Game.Board}

# Guarantees: erasing the actual landed sprite after a canonical merge recovers every live parent board.
# Why it matters: the inverse merge bridge must account for actual landing and raw window clipping.
law erase_actual_merge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  {ParentRestore.erase(Game.merge(board,Game.shape(piece,rotation),column),
    Placement.sprite(board,Game.shape(piece,rotation),column)) == board : Game.Board}

# Guarantees: on a live normalized parent, restoring the actual four-fuel clear using its original full mask and landed sprite recovers that parent.
# Why it matters: inverse search must insert deleted full rows before removing the placed piece.
law restore_parent_after_clear:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for normalized: {Game.full_rows(board) == 0 : U32}
  {ParentRestore.restore(Occupancy.result(Game.clear(4n,Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    Game.merge(board,Game.shape(piece,rotation),column),0n,U32.is_zero(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column))))),
    Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),Placement.sprite(board,Game.shape(piece,rotation),column)) == board : Game.Board}

# Guarantees: an actual successful play from a live normalized parent can be reversed to that board using its original merged full mask and sprite.
# Why it matters: actual Played successor boards must agree with the conditional inverse geometry.
law restore_parent_after_play:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for normalized: {Game.full_rows(board) == 0 : U32}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  {ParentRestore.restore(State.state_board(next),Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    Placement.sprite(board,Game.shape(piece,rotation),column)) == board : Game.Board}

# Guarantees: every mask using only allowed row bits occurs in the structural enumeration.
# Why it matters: finite inverse masks must not omit a supported clear pattern.
law submask_enumeration_complete:
  for +allowed: U32
  for +mask: U32
  for included: {U32.and(mask,U32.not(allowed)) == 0 : U32}
  Submasks.Member(mask,Submasks.masks(allowed))

# Guarantees: every structural member uses only allowed row bits.
# Why it matters: enumeration must not invent rows outside its supplied support.
law submask_enumeration_sound:
  for +allowed: U32
  for +mask: U32
  for member: Submasks.Member(mask,Submasks.masks(allowed))
  {U32.and(mask,U32.not(allowed)) == 0 : U32}

# Guarantees: the general enumeration has exactly two to the structural set-bit count entries.
# Why it matters: output size must be explicit before a general enumerator is used in bounded search.
law submask_enumeration_size:
  for +allowed: U32
  {List.length(&2,U32,Submasks.masks(allowed)) == Nat.pow(2n,Cells.column_count(allowed)) : Nat}

# Guarantees: on a normalized board the actual merged full-row mask occurs in the sprite/band intersection enumeration.
# Why it matters: the finite candidate carrier must retain the actual clear mask in original coordinates.
law actual_clear_mask_enumerated:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  Submasks.Member(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),Submasks.actual(board,Game.shape(piece,rotation),column))

# Guarantees: the actual placement-mask list has at most sixteen entries on every raw board and Nat column.
# Why it matters: inverse mask work per fixed placement must have a board-independent bound.
law actual_clear_mask_candidates_bound:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  {Nat.is_le(List.length(&2,U32,Submasks.actual(board,Game.shape(piece,rotation),column)),16n) == True{} : Bool}

# Guarantees: any specified actual successful play uses a rotation and column in the forty-action catalog.
# Why it matters: finite inverse action traversal must include every accepted move.
law successful_action_in_catalog:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  Predecessor.ActionMember(Policy.AtlasMove{rotation,column},Inverse.actions())

# Guarantees: every live canonical landing shift occurs in the explicit eight-through-thirty-one grid.
# Why it matters: inverse vertical placement traversal must include the actual live drop.
law live_landing_shift_in_grid:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  Inverse.ShiftMember(Placement.landing_shift(Game.read_window(column,board),Game.shape(piece,rotation)),Inverse.shifts())

# Guarantees: the parent-independent mask list at the actual landing shift equals the established actual mask list.
# Why it matters: static shift buckets must agree with actual placement metadata including list contents.
law inverse_mask_grid_bridge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  {Inverse.masks(piece,Policy.AtlasMove{rotation,column},Placement.landing_shift(Game.read_window(column,board),Game.shape(piece,rotation))) ==
    Submasks.actual(board,Game.shape(piece,rotation),column) : +List<U32>}

# A response into a merged target supplies a response into one chunk and the same guard for the other draws.
law inverse_partition_split:
  for +turn: Game.Turn
  for +chunks: +List<+List<Game.State>>
  for +other_draws: Bool
  for checked: InversePartition.Guarded(turn, InversePartition.merged(chunks), other_draws)
  InversePartition.PartReply(turn, chunks, other_draws)

# A chunk response and the other-draw guard supply a response into the full target.
law inverse_partition_join:
  for +turn: Game.Turn
  for +chunks: +List<+List<Game.State>>
  for +other_draws: Bool
  for checked: InversePartition.PartReply(turn, chunks, other_draws)
  InversePartition.Guarded(turn, InversePartition.merged(chunks), other_draws)

# An expanded predecessor was already covered or can answer one draw into an added layer.
law inverse_incremental_split:
  for +draws: +List<InversePartition.DrawLayer>
  for replies: InversePartition.ExpandedReplies(draws)
  InversePartition.ReusedReplies(draws)

# An old predecessor or a guarded added response is a predecessor of the expanded layers.
law inverse_incremental_join:
  for +draws: +List<InversePartition.DrawLayer>
  for replies: InversePartition.ReusedReplies(draws)
  InversePartition.ExpandedReplies(draws)

# Guarantees: every child and static piece/move/shift bucket produces at most sixteen parent entries.
# Why it matters: inverse work can be scheduled one small bucket at a time.
law inverse_parent_bucket_bound:
  for +child: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +shift: Nat
  {Nat.is_le(List.length(&2,Game.Board,Inverse.parents(child,piece,Policy.AtlasMove{rotation,column},shift)),16n) == True{} : Bool}

# Guarantees: every actual successful move from a live normalized parent has its action, shift and exact parent represented in the factored grid.
# Why it matters: complete geometric board-predecessor coverage must precede exhaustive inverse claims.
law geometric_predecessor_covered:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for normalized: {Game.full_rows(board) == 0 : U32}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  Inverse.Covered(State.state_board(next),piece,board,Policy.AtlasMove{rotation,column},Placement.landing_shift(Game.read_window(column,board),Game.shape(piece,rotation)))

# Guarantees: every successful draw restores its exact previous bag from zero or the child mask with the piece bit restored.
# Why it matters: inverse traversal must retain both exhausted-bag refill and nonempty-bag cases.
law inverse_draw_bag_covered:
  for +before: U32
  for +piece: Game.Piece
  for +after: U32
  for drawn: {Game.draw(Game.State{Game.empty(),before},piece) == Some{Game.Turn{Game.empty(),after,piece}} : Maybe<&2,Game.Turn>}
  InverseState.BagMember(before,InverseState.bags(after,piece))

# Guarantees: an accepted inverse edge has a valid parent and an exact actual draw/play result equal to the whole child state.
# Why it matters: an inverse search must reject invalid parents and incorrect board or bag successors.
law inverse_replay_sound:
  for +child: Game.State
  for +parent: Game.State
  for +piece: Game.Piece
  for +move: Policy.AtlasMove
  for checked: {InverseState.accept(child,parent,piece,move) == True{} : Bool}
  InverseState.Edge(child,parent,piece,move)

# Guarantees: every actual successful draw/play edge from a valid parent passes the replay gate.
# Why it matters: a sound inverse filter must also retain every admitted actual predecessor.
law inverse_replay_complete:
  for +child: Game.State
  for +parent: Game.State
  for +piece: Game.Piece
  for +move: Policy.AtlasMove
  for +lines: Nat
  for valid: State.StateValid(parent)
  for accepted: {InverseState.replay(parent,piece,move) == Game.Played{child,lines} : Game.Outcome}
  {InverseState.accept(child,parent,piece,move) == True{} : Bool}

# Guarantees: every raw child, supplied previous bag and static placement bucket contains at most sixteen states.
# Why it matters: complete-state traversal can retain one bounded bucket at a time.
law inverse_state_bucket_bound:
  for +child: Game.State
  for +before: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +shift: Nat
  {Nat.is_le(List.length(&2,Game.State,InverseState.bucket(child,before,piece,Policy.AtlasMove{rotation,column},shift)),16n) == True{} : Bool}

# Guarantees: every actual successful draw/play from a valid parent occurs in the action, shift, bag and exact-state carrier and passes replay.
# Why it matters: complete inverse reference traversal must contain every admitted predecessor without knowing it in advance.
law inverse_state_predecessor_covered:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +child: Game.State
  for +lines: Nat
  for valid: State.StateValid(parent)
  for accepted: {InverseState.replay(parent,piece,Policy.AtlasMove{rotation,column}) == Game.Played{child,lines} : Game.Outcome}
  InverseState.Covered(child,piece,parent,Policy.AtlasMove{rotation,column},Placement.landing_shift(Game.read_window(column,State.state_board(parent)),Game.shape(piece,rotation)))

# 12. Boundary-key encoding

# Guarantees: Narrowing and widening any raw U32 keeps exactly its low eight cell bits.
# Why it matters: The artifact byte cannot shift the floor, retain overflow or alter a low cell.
law boundary_key_byte_exact:
  for +column: U32
  {BoundaryKey.widen_byte(BoundaryKey.narrow_byte(column)) == U32.and(column,255) : U32}

# Guarantees: Encoding places the low byte of each actual column in its corresponding a through j key field, independent of the bag.
# Why it matters: The wire adapter stores columns in physical order rather than an unproved permutation.
law boundary_key_column_order:
  for +a: U32
  for +b: U32
  for +c: U32
  for +d: U32
  for +e: U32
  for +f: U32
  for +g: U32
  for +h: U32
  for +i: U32
  for +j: U32
  for remaining: U32
  {BoundaryKey.encode(Game.State{Game.Board{a,b,c,d,e,f,g,h,i,j},remaining}) ==
    BoundaryKey.BoardKey{BoundaryKey.narrow_byte(a),BoundaryKey.narrow_byte(b),BoundaryKey.narrow_byte(c),
      BoundaryKey.narrow_byte(d),BoundaryKey.narrow_byte(e),BoundaryKey.narrow_byte(f),
      BoundaryKey.narrow_byte(g),BoundaryKey.narrow_byte(h),BoundaryKey.narrow_byte(i),BoundaryKey.narrow_byte(j)} : BoundaryKey.BoardKey}

# Guarantees: Every raw key is recovered exactly by decoding it and encoding the resulting complete state.
# Why it matters: No unused key bits or alternative encodings silently duplicate a represented boundary board.
law boundary_key_reencode:
  for +key: BoundaryKey.BoardKey
  {BoundaryKey.encode(BoundaryKey.decode(key)) == key : BoundaryKey.BoardKey}

# Guarantees: Every decoded key has an exhausted bag and actual maximum board height at most eight.
# Why it matters: Compact keys describe the recorded boundary domain, without asserting normalization, reachability or safety.
law boundary_key_range:
  for +key: BoundaryKey.BoardKey
  {Return.boundary(8n,BoundaryKey.decode(key)) == True{} : Bool}

# Guarantees: Encoding and decoding preserves every raw complete state whose bag is zero and whose actual maximum height is at most eight.
# Why it matters: Deduplication must preserve the exact board and bag at the researched frontier without truncation collisions.
law boundary_key_round_trip:
  for +state: Game.State
  for exhausted: {State.state_bag(state) == 0 : U32}
  for within: {Nat.is_le(Return.board_height(State.state_board(state)),8n) == True{} : Bool}
  {BoundaryKey.decode(BoundaryKey.encode(state)) == state : Game.State}

# Guarantees: For every raw state, packing rejects exactly an out-of-domain bag or height; every accepted key decodes to that exact state and satisfies the boundary domain.
# Why it matters: The artifact interface cannot silently erase a nonzero bag or an occupied cell above row seven; it does not replace Game admission.
law boundary_key_pack_exact:
  for +state: Game.State
  BoundaryKey.Packed(state,BoundaryKey.pack(state))

# 13. Finite witnesses and fixed streams

# Guarantees: There is an actual legal 35-piece successful new-game trace returning to an empty exhausted board with 14 line clears.
# Why it matters: This supplies a concrete five-bag return witness and makes the necessary counting bound attainable for a fixed ordering, not every ordering.
law five_bag_return_exists:
  exs records: +List<History.PlayRecord>
  History.GameHistory(records, Game.init(), Game.State{Game.empty(), 0}) &
  {History.plays(records) == 35n : Nat} & {History.cleared(records) == 14n : Nat}

# Guarantees: The 70-state seed family from two five-bag return traces fails the existential predecessor test at init.
# Why it matters: Successful fixed-order cycles do not automatically give an all-order online closed family; this concrete candidate is insufficient.
law five_phase_seed_not_controllable:
  {Predecessor.cpre(FiveBagSpec.trace_nodes(), Game.init()) == False{} : Bool}

# Guarantees: one fixed visible-turn lookup plays any number of repetitions of either fixed five-bag order, with actual successful execution, 35n pieces and 14n lines.
# Why it matters: this is unbounded constructive play for two fixed periodic environments; the chosen order stays fixed for the whole run, and arbitrary bag permutations remain outside this theorem.
law fixed_order_unbounded_play:
  for +reverse: Bool
  for +repetitions: Nat
  Policy.Follows(FiveBagSpec.repeat_records(repetitions, FiveBagSpec.records(reverse)),
    FiveBagSpec.trace_policy(), Game.init(), FiveBagSpec.end_state(repetitions)) &
  {History.plays(FiveBagSpec.repeat_records(repetitions, FiveBagSpec.records(reverse))) == Nat.mul(repetitions, 35n) : Nat} &
  {History.cleared(FiveBagSpec.repeat_records(repetitions, FiveBagSpec.records(reverse))) == Nat.mul(repetitions, 14n) : Nat}

# 14. Bounded low-band renewal experiment

# Guarantees: A return episode permits five bags, or 35 completed placements.
# Why it matters: the search cannot silently relax the return horizon.
law return_search_caps:
  {ReturnSearch.bag_cap() == 5n : Nat} &
  {ReturnSearch.placement_cap() == 35n : Nat}

# Guarantees: at the horizon with enough fuel to check the boundary, the solver finishes exactly at a low exhausted-bag state.
# Why it matters: the fifth bag can complete a return, and any other outcome cannot start a sixth bag.
law return_search_at_horizon:
  for fuel: Nat
  for beam: Nat
  for +state: Game.State
  {ReturnSearch.solve(2n+fuel, beam, ReturnSearch.Node{state, True{}, 0n}) ==
    Bool.pick(ReturnSearch.Answer, ReturnSearch.low_boundary(state),
      ReturnSearch.Tree{Return.Finish{}}, ReturnSearch.Missing{}) : ReturnSearch.Answer}

# Guarantees: the direct move scan equals scanning the complete reduced action catalog in the same order.
# Why it matters: search throughput can improve without silently dropping a legal action.
law return_search_direct_catalog_equiv:
  for +piece: Game.Piece
  for +turn: Game.Turn
  {ReturnSearch.unique_placements(turn, piece) ==
    ReturnSearch.scan(Predecessor.actions(piece), turn, []) : +List<ReturnSearch.Placement>}

# Guarantees: two deduplicated placements have identical full successors and clear counts.
# Why it matters: duplicate removal cannot merge different game outcomes.
law return_search_duplicate_sound:
  for +state: Game.State
  for +other: Game.State
  for +move: Policy.AtlasMove
  for +lines: Nat
  for +count: Nat
  for checked: {ReturnSearch.same_result(state, lines,
    ReturnSearch.Placement{move, other, count}) == True{} : Bool}
  {state == other : Game.State} & {lines == count : Nat}

# Guarantees: an accepted response tree has the existing exact online-return meaning.
# Why it matters: a positive search result must replay every legal next piece through the game, rather than rely on its producer.
law return_search_replays:
  for +tree: Return.ReturnTree
  for +state: Game.State
  for accepted: {ReturnSearch.accept(tree, state) == True{} : Bool}
  Return.Meaning(tree, Return.Boundary{1n}, state)

# Guarantees: an accepted tree starts within six rows and every stored child stays within six rows.
# Why it matters: the return checker alone does not impose the experiment's global height cap.
law return_search_height:
  for +tree: Return.ReturnTree
  for +state: Game.State
  for +accepted: {ReturnSearch.accept(tree, state) == True{} : Bool}
  {ReturnSearch.within(state) == True{} : Bool} &
  {ReturnSearch.edges_within(tree) == True{} : Bool}

# Guarantees: an accepted return tree makes a move and has depth at most 35 placements.
# Why it matters: an accepted episode has positive length and fits inside five bags.
law return_search_progress_cap:
  for +tree: Return.ReturnTree
  for +state: Game.State
  for +accepted: {ReturnSearch.accept(tree, state) == True{} : Bool}
  {ReturnDag.nonempty(tree) == True{} : Bool} &
  {ReturnDag.bounded(tree, ReturnSearch.placement_cap()) == True{} : Bool}

# Guarantees: a verified candidate includes an accepted entry from the real initial state.
# Why it matters: closure of exhausted-bag roots alone does not cover a new game.
law return_search_verified_entry:
  for +roots: +List<ReturnSearch.RootWitness>
  for checked: {ReturnSearch.verified(ReturnSearch.Candidate{roots}) == True{} : Bool}
  {ReturnSearch.entry(roots) == True{} : Bool}

# Guarantees: a verified candidate rechecks every discovered root and requires every leaf board to belong to the root family.
# Why it matters: adding a low-board leaf is only a pending obligation until its own return program succeeds.
law return_search_verified_roots:
  for +roots: +List<ReturnSearch.RootWitness>
  for checked: {ReturnSearch.verified(ReturnSearch.Candidate{roots}) == True{} : Bool}
  {ReturnSearch.check_roots(roots, ReturnSearch.root_target(roots)) == True{} : Bool}

# Guarantees: every verified return root is an exhausted-bag board of height at most one.
# Why it matters: a valid return program rooted above the target band cannot silently enter the renewal family.
law return_search_verified_low_roots:
  for +roots: +List<ReturnSearch.RootWitness>
  for checked: {ReturnSearch.verified(ReturnSearch.Candidate{roots}) == True{} : Bool}
  {ReturnSearch.low_roots(roots) == True{} : Bool}

# Guarantees: a positive Boolean board lookup in return closure is exact list membership.
# Why it matters: discovered leaf coverage cannot be satisfied by an unrelated board.
law return_search_contains_exact:
  for +board: Game.Board
  for +boards: +List<Game.Board>
  for checked: {ReturnSearch.contains(board, boards) == True{} : Bool}
  EqualitySpec.Member(Game.Board, board, boards)

# Guarantees: a verified candidate assigns the same placement to repeated visible turns across all return programs.
# Why it matters: branch-local placements cannot masquerade as one board/bag/current-piece policy.
law return_search_verified_choices:
  for +roots: +List<ReturnSearch.RootWitness>
  for checked: {ReturnSearch.verified(ReturnSearch.Candidate{roots}) == True{} : Bool}
  {ReturnSearch.consistent(ReturnSearch.all_choices(roots, [])) == True{} : Bool}

# Guarantees: each horizontally legal successful move inside the height budget retains its complete outcome.
# Why it matters: the reduced catalog and deduplication cannot discard that successor.
law return_search_placement_coverage:
  for +board: Game.Board
  for +bag: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +state: Game.State
  for +lines: Nat
  for valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  for played: {Game.play(Game.Turn{board, bag, piece}, rotation, column) == Game.Played{state, lines} : Game.Outcome}
  for fits: {ReturnSearch.within(state) == True{} : Bool}
  {ReturnSearch.seen(state, lines, ReturnSearch.unique_placements(Game.Turn{board, bag, piece}, piece)) == True{} : Bool}

# Guarantees: the placement list contains no repeated complete successor and line count.
# Why it matters: the search expands each result only once for each visible turn.
law return_search_placement_unique:
  for +turn: Game.Turn
  for +piece: Game.Piece
  {ReturnSearch.distinct(ReturnSearch.unique_placements(turn, piece)) == True{} : Bool}

# Guarantees: one verified return bank plays every finite legal draw prefix from actual new game.
# Why it matters: each completed return finds a nonempty checked continuation for its exact state.
law return_search_verified_new_game:
  for +pieces: +List<Game.Piece>
  for +roots: +List<ReturnSearch.RootWitness>
  for checked: {ReturnSearch.verified(ReturnSearch.Candidate{roots}) == True{} : Bool}
  {ReturnBank.run(pieces, ReturnSearch.root_rows(roots), ReturnSearch.entry_tree(roots))(Game.init()) == True{} : Bool}

# Guarantees: a single first-match policy reproduces every recorded move in a verified family.
# Why it matters: its selected placement depends only on the board, remaining bag and current piece.
law return_search_verified_lookup:
  for +roots: +List<ReturnSearch.RootWitness>
  for +turn: Game.Turn
  for +move: Policy.AtlasMove
  for checked: {ReturnSearch.verified(ReturnSearch.Candidate{roots}) == True{} : Bool}
  for recorded: EqualitySpec.Member(ReturnSearch.Choice, ReturnSearch.Choice{turn, move}, ReturnSearch.all_choices(roots, []))
  {Policy.choose(ReturnChoice.rules(ReturnSearch.all_choices(roots, [])), turn) == move : Policy.AtlasMove}

# Guarantees: replaying the empty-board entry from a new game exposes exactly
# the same visible turns and moves as replaying it from an exhausted bag.
# Why it matters: the policy recorded for the empty restart covers actual init.
law return_search_entry_choices:
  for +tree: Return.ReturnTree
  for +prior: +List<ReturnSearch.Choice>
  {ReturnSearch.choices(tree, Game.init(), prior) ==
    ReturnSearch.choices(tree, Game.State{Game.empty(), 0}, prior) : +List<ReturnSearch.Choice>}

# Guarantees: the first-piece checkpoint starts with the solver's draw result at the selected beam width.
# Why it matters: telemetry does not change bag choice, move order or fuel.
law return_rounds_start_equiv:
  for +fuel: Nat
  for +beam: Nat
  for +piece: Game.Piece
  for +state: Game.State
  {ReturnRoundsProof.remaining(beam, ReturnRounds.lane(piece, 1n+fuel, beam, state)) ==
    ReturnSearch.solve(fuel, beam, ReturnSearch.Drawn{piece, Game.draw(state, piece), ReturnSearch.placement_cap()}) : ReturnSearch.Answer}

# Guarantees: every checkpoint batch preserves the exact pending branch answer.
# Why it matters: stopping to report work does not change the return tree.
law return_rounds_batch_equiv:
  for +steps: Nat
  for +beam: Nat
  for +lane: ReturnRounds.Lane
  {ReturnRoundsProof.remaining(beam, ReturnRounds.lane_batch(steps, beam, lane)) ==
    ReturnRoundsProof.remaining(beam, lane) : ReturnSearch.Answer}

# Guarantees: a positive placement beam respects its width for every revealed turn.
# Why it matters: the search gives each player choice a fixed branching cap.
law return_beam_width:
  for +room: Nat
  for +turn: Game.Turn
  for +piece: Game.Piece
  {Nat.is_le(List.length(&2, ReturnSearch.Placement,
    ReturnSearch.search_placements(1n+room, turn, piece)), 1n+room) == True{} : Bool}

# Guarantees: stopping at a missing draw preserves the complete join result.
# Why it matters: pruning an already failed node never skips a required branch in a witness.
law return_join_short_circuit:
  for +o: ReturnSearch.Answer
  for +i: ReturnSearch.Answer
  for +s: ReturnSearch.Answer
  for +z: ReturnSearch.Answer
  for +t: ReturnSearch.Answer
  for +l: ReturnSearch.Answer
  for +j: ReturnSearch.Answer
  {ReturnSearch.assemble_draws(unit => o, unit => i, unit => s, unit => z,
    unit => t, unit => l, unit => j) == ReturnSearch.assemble(o, i, s, z, t, l, j) : ReturnSearch.Answer}

# Guarantees: the seven-way parallel batch equals serial evaluation of the entire checkpoint.
# Why it matters: scheduling cannot change a selected edge, witness tree, or progress count.
law return_rounds_parallel_equals_serial:
  for +split: Bool
  for +steps: Nat
  for +beam: Nat
  for +root: ReturnRounds.Root
  {ReturnRounds.batch(split, steps, beam, root) == ReturnRoundsProof.serial_batch(steps, beam, root) : ReturnRounds.Root}

# Guarantees: the faster six-row check agrees with the original admission and maximum column height.
# Why it matters: the bitwise occupancy fold cannot change which successors are searched.
law return_fast_height_filter:
  for +state: Game.State
  {ReturnSearch.within(state) == Bool.and(Policy.node_valid(state),
    Nat.is_le(Return.board_height(Return.state_board(state)), 6n)) : Bool}

# Guarantees: skipping the height computation on a nonempty bag preserves the low return predicate.
# Why it matters: a fast boundary test cannot admit a mid-bag return.
law return_fast_boundary_filter:
  for +state: Game.State
  {ReturnSearch.low_boundary(state) == Return.boundary(1n, state) : Bool}

# Guarantees: skipping move generation at very low structural fuel preserves the solver answer.
# Why it matters: early work elimination cannot remove a return witness.
law return_skip_dead_draw:
  for +fuel: Nat
  for +beam: Nat
  for +turn: Game.Turn
  for +piece: Game.Piece
  for +left: Nat
  {ReturnSearch.solve(fuel, beam, ReturnSearch.Moves{ReturnSearch.draw_choices(fuel, beam, turn, piece, left), left}) ==
    ReturnSearch.solve(fuel, beam, ReturnSearch.Moves{ReturnSearch.search_placements_at(left, beam, turn, piece), left}) : ReturnSearch.Answer}

# Guarantees: the diagnostic placement funnel selects the same ordered beam as the timed search.
# Why it matters: counting generated and admitted moves cannot silently change candidate order.
law return_diagnostic_selection:
  for +beam: Nat
  for +turn: Game.Turn
  for +piece: Game.Piece
  {ReturnDiagnostics.select(beam, ReturnDiagnosticsProof.placements(ReturnDiagnostics.scan_turn(piece, turn))) ==
    ReturnSearch.search_placements(beam, turn, piece) : +List<ReturnSearch.Placement>}

# Guarantees: a final turn with no target successor fails under the original beam at every width and fuel.
# Why it matters: skipping ranking and trying no placements cannot discard a bounded return witness.
law return_final_skip_rank:
  for fuel: Nat
  for +beam: Nat
  for +choices: +List<ReturnSearch.Placement>
  for missing: {ReturnDiagnostics.has_target(choices) == False{} : Bool}
  {ReturnSearch.solve(fuel, beam, ReturnSearch.Moves{ReturnDiagnostics.select(beam, choices), 1n}) ==
    ReturnSearch.Missing{} : ReturnSearch.Answer}

# Guarantees: the final-piece cell budget cannot reject a turn with a canonical drop to the low boundary.
# Why it matters: the cutoff runs before move generation and must exclude every possible return.
law return_final_deficit_sound:
  for +turn: Game.Turn
  for rotation: Game.Rotation
  for column: Nat
  for +next: Game.State
  for lines: Nat
  for played: {Game.play(turn, rotation, column) == Game.Played{next, lines} : Game.Outcome}
  for low: {ReturnSearch.low_boundary(next) == True{} : Bool}
  {ReturnDeficit.impossible(State.turn_board(turn)) == False{} : Bool}

# Guarantees: the original solver returns Missing whenever the final-piece cell budget rejects the turn.
# Why it matters: the proof covers the actual scan, deduplication and ordered beam for every width and fuel.
law return_final_skip_deficit:
  for fuel: Nat
  for +beam: Nat
  for +turn: Game.Turn
  for piece: Game.Piece
  for rejected: {ReturnDeficit.impossible(State.turn_board(turn)) == True{} : Bool}
  {ReturnSearch.solve(fuel, beam, ReturnSearch.Moves{ReturnSearch.search_placements(beam, turn, piece), 1n}) ==
    ReturnSearch.Missing{} : ReturnSearch.Answer}

# Guarantees: the actual diagnostic final-turn preparation preserves the reference answer and witness.
# Why it matters: the two cutoffs must compose in the running evaluator with the same beam and fuel.
law return_final_prepare_preserves_answer:
  for +fuel: Nat
  for +beam: Nat
  for +turn: Game.Turn
  for +piece: Game.Piece
  for at: ReturnDiagnostics.Position
  for stack: +List<ReturnDiagnostics.Frame>
  {ReturnTerminalProof.prepared_answer(beam, ReturnDiagnostics.generate(3n+fuel, beam, turn, piece, 1n, at, stack)) ==
    ReturnSearch.solve(3n+fuel, beam, ReturnSearch.Moves{ReturnSearch.search_placements(beam, turn, piece), 1n}) :
    ReturnSearch.Answer}

# Guarantees: independently resolving the opening jobs in rank order produces the original draw answer.
# Why it matters: lower ranks must use exactly the fuel remaining after every earlier miss.
law return_opening_partition:
  for +fuel: Nat
  for +beam: Nat
  for +piece: Game.Piece
  for +state: Game.State
  {ReturnSchedule.reference_plan(beam, ReturnSchedule.plan(fuel, beam, piece, state)) ==
    ReturnSearch.solve(Nat.sub(fuel, 1n), beam, ReturnSearch.Drawn{piece, Game.draw(state, piece), ReturnSearch.placement_cap()}) :
    ReturnSearch.Answer}

# Guarantees: a fresh diagnostic opening job starts at the one-placement reference computation.
# Why it matters: the job partition must match the actual resumable worker's initial search.
law return_opening_seed:
  for +beam: Nat
  for position: ReturnDiagnostics.Position
  for +job: ReturnSchedule.Job
  {ReturnTerminalProof.pending_answer(beam, ReturnSchedule.seed(position, job)) ==
    ReturnSchedule.reference(beam, job) : ReturnSearch.Answer}

# Guarantees: an ordered publication from aligned partial reports equals the unsplit move answer.
# Why it matters: a fast lower-ranked witness must wait for unresolved higher-ranked placements.
law return_opening_publication:
  for +fuel: Nat
  for +beam: Nat
  for +choices: +List<ReturnSearch.Placement>
  for +reports: +List<Maybe<&2, ReturnSearch.Answer>>
  for aligned: ReturnScheduleProof.Aligned(reports, ReturnSchedule.reference_list(beam, ReturnSchedule.jobs(fuel, choices)))
  ReturnScheduleProof.Publication(ReturnSchedule.ordered(reports),
    ReturnSearch.solve(fuel, beam, ReturnSearch.Moves{choices, ReturnSearch.placement_cap()}))

# Guarantees: the goal-aware ranking stays within positive beam width and preserves width-zero enumeration.
# Why it matters: late ranking changes priority without changing the size of the benchmark's beam.
law return_goal_beam:
  for +left: Nat
  for +room: Nat
  for +choices: +List<ReturnSearch.Placement>
  {Nat.is_le(List.length(&2, ReturnSearch.Placement, ReturnSearch.select_at(left, 1n+room, choices)), 1n+room) == True{} : Bool} &
  {ReturnSearch.select_at(left, 0n, choices) == choices : +List<ReturnSearch.Placement>}

# Guarantees: the counted scan and the reference select the same ordered placements at every horizon.
# Why it matters: the timing runner and the instrumented search use the same beam.
law return_goal_diag_selection:
  for +left: Nat
  for +beam: Nat
  for +turn: Game.Turn
  for +piece: Game.Piece
  {ReturnSearch.select_at(left, beam, ReturnDiagnosticsProof.placements(ReturnDiagnostics.scan_turn(piece, turn))) ==
    ReturnSearch.search_placements_at(left, beam, turn, piece) : +List<ReturnSearch.Placement>}

# Guarantees: skipping an unavailable draw at positive fuel yields the original machine after its two quiet steps.
# Why it matters: omitting a dummy branch cannot change the fuel or drop a real draw obligation.
law return_diag_skip_absent_draw:
  for +fuel: Nat
  for +beam: Nat
  for +state: Game.State
  for +left: Nat
  for +piece: Game.Piece
  for +todo: +List<Game.Piece>
  for +edges: +List<Return.ReturnEdge>
  for +stack: +List<ReturnDiagnostics.Frame>
  for absent: {None{} == Game.draw(state, piece) : Maybe<&2, Game.Turn>}
  {ReturnDiagnosticsProof.second_step(beam, ReturnDiagnostics.step(beam,
     ReturnDiagnosticsProof.original_draw(1n+fuel, state, left, piece, todo, edges, stack))) ==
    (ReturnDiagnostics.next_draw(1n+fuel, state, left, Con{piece, todo}, edges, stack), ReturnDiagnostics.Quiet{}) :
    ReturnDiagnostics.Machine & ReturnDiagnostics.Observation}

# Guarantees: selecting an available draw at positive fuel preserves its original work, and zero fuel keeps the original cut.
# Why it matters: the fast path cannot bypass a real draw or extend the search budget.
law return_diag_keeps_draws:
  for +fuel: Nat
  for +state: Game.State
  for +left: Nat
  for +piece: Game.Piece
  for +todo: +List<Game.Piece>
  for +edges: +List<Return.ReturnEdge>
  for +stack: +List<ReturnDiagnostics.Frame>
  for +turn: Game.Turn
  for present: {Some{turn} == Game.draw(state, piece) : Maybe<&2, Game.Turn>}
  {ReturnDiagnosticsProof.original_draw(1n+fuel, state, left, piece, todo, edges, stack) ==
    ReturnDiagnostics.next_draw(1n+fuel, state, left, Con{piece, todo}, edges, stack) : ReturnDiagnostics.Machine} &
  {ReturnDiagnosticsProof.original_draw(0n, state, left, piece, todo, edges, stack) ==
    ReturnDiagnostics.next_draw(0n, state, left, Con{piece, todo}, edges, stack) : ReturnDiagnostics.Machine}

# Guarantees: the direct ten-field cell count equals the original list-based native count.
# Why it matters: scoring and the final-piece cutoff can avoid allocating a column list.
law return_fixed_cell_count:
  for +board: Game.Board
  {ReturnDeficit.board_cells(board) == ReturnDeficit.cells(Cells.columns(board)) : Nat}
