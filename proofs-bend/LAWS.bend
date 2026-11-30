# Checked rule contracts. Open research obligations live in OBLIGATIONS.md.
import Base
import ./Tetris/Game.bend as Game
import ./Tetris/Geometry.bend as Geometry
import ./Tetris/Reflection.bend as Reflection
import ./Tetris/State.bend as State
import ./Tetris/Cells.bend as Cells
import ./Proofs/FullClear.bend as FullClear
import ./Tetris/Placement.bend as Placement
import ./Tetris/History.bend as History
import ./Proofs/Arithmetic.bend as ArithmeticSpec
import ./Tetris/Policy.bend as Policy
import ./Tetris/Predecessor.bend as Predecessor
import ./Proofs/ContactColumns.bend as ContactSpec
import ./Proofs/BagHistory.bend as BagHistorySpec
import ./Tetris/BagRun.bend as BagRunSpec
import ./Proofs/BagPartition.bend as BagPartitionSpec
import ./Tetris/Return.bend as Return
import ./Tetris/Solid.bend as Solid
import ./Proofs/FloorBarrier.bend as FloorBarrier
import ./Tetris/Occupancy.bend as Occupancy
import ./Tetris/HeightEnvelope.bend as HeightEnvelope
import ./Proofs/SpriteColumns.bend as SpriteColumns
import ./Proofs/CapRowShape.bend as CapRowShape
import ./Proofs/CapStrip.bend as CapStrip
import ./Proofs/CapCoverage.bend as CapCoverage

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

# Guarantees: each packed sprite's four stored physical rows has no gap between occupied lanes.
# Why it matters: a local top-cell argument can attribute a separated row's cells to the sprite only after this finite catalog fact.
law shape_sprite_rows_contiguous:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {Cells.sprite_row_runs(Placement.sprite_window(Game.shape(piece, rotation), 0n))
    == Cells.SpriteRowRuns{True{}, True{}, True{}, True{}} : Cells.SpriteRowRuns}

# Guarantees: every row of every vertically shifted canonical sprite has no gap between occupied lanes.
# Why it matters: post-clear source rows can be arbitrary original indices, not only the four packed rows.
law shape_sprite_row_contiguous_after_shift:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +shift: Nat
  for +row: Nat
  {Cells.sprite_row_run(Placement.sprite_window(Game.shape(piece, rotation), shift), row)
    == True{} : Bool}

# Guarantees: occupied lanes of a canonical packed sprite have no empty lane between them, adjacent nonempty lanes share a set row, and one occupied lane occurs exactly for vertical I.
# Why it matters: capped-column arguments can use exact local sprite geometry without a second piece table.
law canonical_sprite_column_geometry:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  {SpriteColumns.lanes_consecutive(Placement.sprite_window(Game.shape(piece, rotation), 0n)) == True{} : Bool} &
  ({SpriteColumns.adjacent_nonempty_columns_overlap(Placement.sprite_window(Game.shape(piece, rotation), 0n)) == True{} : Bool} &
   {SpriteColumns.one_occupied_lane(Placement.sprite_window(Game.shape(piece, rotation), 0n)) ==
     SpriteColumns.is_vertical_i(piece, rotation) : Bool})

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

# Guarantees: under an explicit encoded-bottom fact, a shifted sprite lane is empty below the old column's height.
# Why it matters: instantiating the lane distance bounds rules out a new cell below the parent column height.
law shifted_packed_lane_below_parent_top:
  for +sprite_column: U32
  for +old_column: U32
  for +shift: Nat
  for +row: Nat
  for nonzero: {U32.is_zero(sprite_column) == False{} : Bool}
  for encoded_bottom: {U32.ctz(Game.packed_cells(sprite_column)) == 28n+Game.bottom(sprite_column) : Nat}
  for height_bound: {Nat.is_le(Game.height(old_column), 20n) == True{} : Bool}
  for shift_bound: {Nat.is_le(shift, Game.distance(sprite_column, old_column)) == True{} : Bool}
  for below: {Nat.is_lt(row, Game.height(old_column)) == True{} : Bool}
  {Cells.cell(U32.shrn(Game.packed_cells(sprite_column), shift), row) == False{} : Bool}

# Guarantees: shifting the zero lane contributes no cells at any row.
# Why it matters: zero columns are the remaining case when applying the scalar lane support law to a piece.
law zero_lane_shifted_cell_false:
  for +shift: Nat
  for +row: Nat
  {Cells.cell(U32.shrn(Game.packed_cells(0), shift), row) == False{} : Bool}

# Guarantees: the actual canonical hard-drop sprite has no cell strictly below the parent height in the same physical column.
# Why it matters: a zero-clear predecessor with a cell already at row 19 cannot have supplied extra cells within that ceiling column.
law landed_sprite_below_parent_column:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +index: Nat
  for +row: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for below: {Nat.is_lt(row, Game.height(FloorBarrier.at(board, index))) == True{} : Bool}
  {Cells.cell(FloorBarrier.at(Placement.sprite(board, Game.shape(piece, rotation), column), index), row)
    == False{} : Bool}

# Guarantees: a fitting landed tetromino cannot supply an isolated ceiling cell above a hole at row 16, 17 or 18, with no cell above the ceiling in its column and no adjacent sprite cell above that hole.
# Why it matters: a separated ceiling cap cannot get its top cell from a sprite trapped above the hole in a strip of at most three cells.
law landed_sprite_no_short_ceiling_strip:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for fit: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(Game.shape(piece, rotation)))) == True{} : Bool}
  {CapStrip.board_has_short_ceiling_strip(Placement.sprite(board, Game.shape(piece, rotation), column))
    == False{} : Bool}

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

# Guarantees: an accepted draw/play from a normalized parent returns the exact engine clear board and exact number of full rows removed.
# Why it matters: later geometric obstruction arguments can reason about the actual successful state and the actual clear count.
law successful_draw_clear_exact:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, lines} : Game.Outcome}
  {State.state_board(next) == Occupancy.result(Game.clear(4n,
    Game.full_rows(Game.merge(State.state_board(parent), Game.shape(piece, rotation), column)),
    Game.merge(State.state_board(parent), Game.shape(piece, rotation), column), 0n,
    U32.is_zero(Game.full_rows(Game.merge(State.state_board(parent), Game.shape(piece, rotation), column))))) : Game.Board} &
  {lines == Cells.column_count(Game.full_rows(Game.merge(State.state_board(parent),
    Game.shape(piece, rotation), column))) : Nat}

# Guarantees: if an accepted draw/play clears zero rows from a normalized parent, the merged board has no full row and the successor is exactly that merge.
# Why it matters: zero-clear moves preserve every merged cell for symbolic cap and family arguments.
law successful_zero_clear_is_merge:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, 0n} : Game.Outcome}
  {Game.full_rows(Game.merge(State.state_board(parent), Game.shape(piece, rotation), column)) == 0 : U32} &
  {State.state_board(next) == Game.merge(State.state_board(parent), Game.shape(piece, rotation), column) : Game.Board}

# Guarantees: the same zero-clear successor is exactly the parent OR the canonical placed sprite.
# Why it matters: cap-family proofs can reason directly about the parent support and newly placed cells.
law successful_zero_clear_is_union:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, 0n} : Game.Outcome}
  {State.state_board(next) == Placement.or_board(State.state_board(parent),
    Placement.sprite(State.state_board(parent), Game.shape(piece, rotation), column)) : Game.Board}

# Guarantees: a full-row mask bit is set exactly when all ten physical cells are occupied.
# Why it matters: clearing must identify complete rows, including overflow rows, without missing or inventing one.
law full_rows_exact:
  for board: Game.Board
  for row: Nat
  {Cells.cell(Game.full_rows(board), row) == Cells.full_at(board, row) : Bool}

# Guarantees: a piece merge on any live raw board has no complete row at or above physical row 20.
# Why it matters: one untouched edge column witnesses every overflow row as incomplete before clearing.
law placement_full_rows_stay_below_ceiling:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  {U32.shrn(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column)), 20n) == 0 : U32}

# Guarantees: every merged cell observation at or above the physical ceiling comes from the placed sprite alone.
# Why it matters: overflow rows cannot inherit cells from a live parent board.
law placement_overflow_row_sprite:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +row: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for row_high: {Nat.is_le(20n, row) == True{} : Bool}
  {Cells.row_observation(Game.merge(board, Game.shape(piece, rotation), column), row) ==
    Cells.row_observation(Placement.sprite(board, Game.shape(piece, rotation), column), row) : +List<Bool>}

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

# Guarantees: if all marked removals lie below a source row, it appears at its original index minus the removal count.
# Why it matters: a clear can move a surviving overflow cell into a lower row, so later proofs need the exact source index.
law filter_row_provenance:
  for +n: Nat
  for +word: Word(n)
  for +mask: Word(n)
  for +row: Nat
  for within: {Nat.is_lt(row, n) == True{} : Bool}
  for retained: {Cells.bit(n, mask, row) == False{} : Bool}
  for below: {Cells.count(n, mask) ==
    Cells.count(n, Word.and(n, mask, Cells.low_mask(n, row))) : Nat}
  {Cells.bit(n, Cells.filter(n, word, mask),
    Nat.sub(row, Cells.count(n, mask))) == Cells.bit(n, word, row) : Bool}

# Guarantees: reading a shifted column at a row reads the original bit at that row plus the shift count.
# Why it matters: shape-window row scans can use absolute row indices without a separate shifted-word encoding.
law u32_shrn_cell_index:
  for +column: U32
  for +row: Nat
  for +shift: Nat
  {Cells.cell(U32.shrn(column, shift), row) == Cells.cell(column, Nat.add(row, shift)) : Bool}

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

# Guarantees: after at least one row clears, child row 19 comes from merged row 19 plus the clear count in every column.
# Why it matters: this identifies the exact pre-clear source of a top-row child bit for later reachability exclusions.
law placement_clear_row_19_source:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for +normalized: {Game.full_rows(board) == 0 : U32}
  for positive: {Nat.is_le(1n, Cells.column_count(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column)))) == True{} : Bool}
  {Cells.row_observation(Occupancy.result(Game.clear(4n,
      Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column)),
      Game.merge(board, Game.shape(piece, rotation), column), 0n,
      U32.is_zero(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column))))), 19n) ==
    Cells.row_observation(Game.merge(board, Game.shape(piece, rotation), column),
      Nat.add(19n, Cells.column_count(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column))))) : +List<Bool>}

# Guarantees: after a positive clear, child row 19 equals the placed sprite's row 19 plus the clear count.
# Why it matters: cells in this source row are new piece cells, with no contribution from the parent board.
law placement_clear_row_19_is_sprite:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +live: {Game.is_lost(board) == False{} : Bool}
  for +normalized: {Game.full_rows(board) == 0 : U32}
  for +positive: {Nat.is_le(1n, Cells.column_count(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column)))) == True{} : Bool}
  {Cells.row_observation(Occupancy.result(Game.clear(4n,
      Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column)),
      Game.merge(board, Game.shape(piece, rotation), column), 0n,
      U32.is_zero(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column))))), 19n) ==
    Cells.row_observation(Placement.sprite(board, Game.shape(piece, rotation), column),
      Nat.add(19n, Cells.column_count(Game.full_rows(Game.merge(board, Game.shape(piece, rotation), column))))) : +List<Bool>}

# Guarantees: after a successful positive clear from a live normalized parent, the successor's row 19 is the placed sprite row at 19 plus the reported line count.
# Why it matters: this lifts exact clear provenance to an actual accepted draw/play transition.
law successful_draw_positive_clear_row_19_is_sprite:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for positive_lines: {Nat.is_le(1n, lines) == True{} : Bool}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, lines} : Game.Outcome}
  {Cells.row_observation(State.state_board(next), 19n) ==
    Cells.row_observation(Placement.sprite(State.state_board(parent), Game.shape(piece, rotation), column),
      Nat.add(19n, lines)) : +List<Bool>}

# Guarantees: after a successful positive clear from a live normalized parent, row 19 has at most one run of occupied cells.
# Why it matters: a gap in this row rules out every successful positive-clear predecessor.
law successful_draw_positive_clear_row_19_one_run:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for positive_lines: {Nat.is_le(1n, lines) == True{} : Bool}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, lines} : Game.Outcome}
  {Cells.row_at_most_one_run(Cells.row_observation(State.state_board(next), 19n)) == True{} : Bool}

# Guarantees: if accepted row 19 has two runs separated by a gap, the play cleared no lines.
# Why it matters: excluded-row arguments need only distinguish positive clears from the no-clear case.
law successful_draw_row_19_gap_implies_zero_lines:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, lines} : Game.Outcome}
  for gap: {Cells.row_at_most_one_run(Cells.row_observation(State.state_board(next), 19n)) == False{} : Bool}
  {lines == 0n : Nat}

# Guarantees: an exact row-19 pattern with two true cells separated by at least one false cell rules out positive clears.
# Why it matters: the structural gap shape can feed the accepted-transition consequence without a family predicate.
law successful_draw_row_19_two_cell_gap_implies_zero_lines:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for +prefix: Nat
  for +gap: Nat
  for +suffix: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for +normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, lines} : Game.Outcome}
  for row_shape: {Cells.row_observation(State.state_board(next), 19n) ==
    Cells.row_zero_prefix(prefix, Con{True{}, Cells.row_zero_prefix(1n+gap,
      Con{True{}, Cells.bool_zeros(suffix)})}) : +List<Bool>}
  {lines == 0n : Nat}

# Guarantees: an accepted zero-clear drop from a live normalized parent preserves the entire selected column if the parent already occupies its top cell at row 19.
# Why it matters: a cap whose top cell comes from the parent keeps its exact column mask, including its holes.
law successful_zero_clear_keeps_ceiling_column:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +index: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, 0n} : Game.Outcome}
  for already_top: {Cells.cell(FloorBarrier.at(State.state_board(parent), index), 19n) == True{} : Bool}
  {FloorBarrier.at(State.state_board(next), index) == FloorBarrier.at(State.state_board(parent), index) : U32}

# Guarantees: a live normalized parent has the exact successor column whenever an accepted zero-clear drop produces a top cell at row 19, a hole at row 16–18 in that column and no neighbor cells above that hole.
# Why it matters: a gapped cap surrounded by short columns already existed with the same holes before the last drop.
law successful_zero_clear_keeps_isolated_gapped_cap:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +index: Nat
  for +offset: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, 0n} : Game.Outcome}
  for within: {Nat.is_le(offset, 2n) == True{} : Bool}
  for top: {Cells.cell(FloorBarrier.at(State.state_board(next), index), 19n) == True{} : Bool}
  for left_bound: {Nat.is_le(Game.height(CapStrip.left_column(State.state_board(next), index)), 17n+offset) == True{} : Bool}
  for right_bound: {Nat.is_le(Game.height(FloorBarrier.at(State.state_board(next), 1n+index)), 17n+offset) == True{} : Bool}
  for gap: {Cells.cell(FloorBarrier.at(State.state_board(next), index), 16n+offset) == False{} : Bool}
  {FloorBarrier.at(State.state_board(next), index) == FloorBarrier.at(State.state_board(parent), index) : U32}

# Guarantees: an isolated ceiling column in a zero-clear successor is unchanged if the packed parent must supply the cut row through that column.
# Why it matters: after preserving the gapped cap, parent row coverage can force the other cap to keep its whole mask.
law successful_zero_clear_keeps_cap_supported_by_packed_parent:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +index: Nat
  for +offset: Nat
  for +before: +List<U32>
  for +after: +List<U32>
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, 0n} : Game.Outcome}
  for within: {Nat.is_le(offset, 2n) == True{} : Bool}
  for top: {Cells.cell(FloorBarrier.at(State.state_board(next), index), 19n) == True{} : Bool}
  for left_bound: {Nat.is_le(Game.height(CapStrip.left_column(State.state_board(next), index)), 17n+offset) == True{} : Bool}
  for right_bound: {Nat.is_le(Game.height(FloorBarrier.at(State.state_board(next), 1n+index)), 17n+offset) == True{} : Bool}
  for layout: {Cells.columns(State.state_board(parent)) == List.append(&2, U32, before,
    Con{FloorBarrier.at(State.state_board(parent), index), after}) : +List<U32>}
  for packed: {Occupancy.packed(State.state_board(parent)) == True{} : Bool}
  for occupied: {Cells.cell(Occupancy.rows(State.state_board(parent)), 19n) == True{} : Bool}
  for prefix: CapCoverage.NoRowCells(before, 16n+offset)
  for suffix: CapCoverage.NoRowCells(after, 16n+offset)
  {FloorBarrier.at(State.state_board(next), index) == FloorBarrier.at(State.state_board(parent), index) : U32}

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

# Guarantees: after an accepted zero-clear drop on a live normalized parent, solidity at any child column implies solidity in the corresponding parent column.
# Why it matters: a local cap proof can reason at its chosen column without assuming that every column of the child is solid.
law successful_zero_clear_solid_column_predecessor:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +index: Nat
  for live: {Game.is_lost(State.state_board(parent)) == False{} : Bool}
  for normalized: {Game.full_rows(State.state_board(parent)) == 0 : U32}
  for accepted: {State.play_draw(Game.draw(parent, piece), rotation, column) == Game.Played{next, 0n} : Game.Outcome}
  for child_solid: {Solid.column_prefix(FloorBarrier.at(State.state_board(next), index)) == True{} : Bool}
  {Solid.column_prefix(FloorBarrier.at(State.state_board(parent), index)) == True{} : Bool}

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

# Guarantees: if a packed board occupies a higher row and every other column is empty at a lower row, the selected column occupies that lower row.
# Why it matters: the solid cap is forced to supply the row of the gapped cap's highest hole once the other parent columns are ruled out.
law packed_coverage_forces_only_column:
  for +board: Game.Board
  for +before: +List<U32>
  for +selected: U32
  for +after: +List<U32>
  for +row: Nat
  for +upper: Nat
  for layout: {Cells.columns(board) == List.append(&2, U32, before, Con{selected, after}) : +List<U32>}
  for packed: {Occupancy.packed(board) == True{} : Bool}
  for ordered: {Nat.is_le(row, upper) == True{} : Bool}
  for occupied: {Cells.cell(Occupancy.rows(board), upper) == True{} : Bool}
  for prefix: CapCoverage.NoRowCells(before, row)
  for suffix: CapCoverage.NoRowCells(after, row)
  {Cells.cell(selected, row) == True{} : Bool}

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

# 08. Horizontal row-run support

# Guarantees: on a four-cell sprite row, the list recognizer agrees with the four-lane predicate.
# Why it matters: shifted sprite rows can be embedded in a board row with zero padding and clipping.
law row_run_four_lane_agreement:
  for +a: Bool
  for +b: Bool
  for +c: Bool
  for +d: Bool
  {Cells.row_at_most_one_run([a, b, c, d]) == Cells.contiguous_row4(a, b, c, d) : Bool}

# Guarantees: adding any number of empty cells on the left preserves row contiguity.
# Why it matters: a horizontal placement starts with zero columns before its sprite window.
law row_run_zero_prefix:
  for +bits: +List<Bool>
  for +count: Nat
  {Cells.row_at_most_one_run(Cells.row_zero_prefix(count, bits)) ==
    Cells.row_at_most_one_run(bits) : Bool}

# Guarantees: two true cells separated by at least one false cell cannot form a single run, regardless of zero margins.
# Why it matters: row-shape exclusions can use an exact symbolic prefix, gap and suffix.
law row_two_cell_gap_not_contiguous:
  for +prefix: Nat
  for +gap: Nat
  for +suffix: Nat
  {Cells.row_at_most_one_run(Cells.row_zero_prefix(prefix,
    Con{True{}, Cells.row_zero_prefix(1n+gap, Con{True{}, Cells.bool_zeros(suffix)})})) == False{} : Bool}

# Guarantees: two row-19 tops separated by at least one ordinary column produce the exact two-cell-gap row shape.
# Why it matters: the row-shape exclusion can be obtained from local column bounds without a candidate-family predicate.
law two_caps_row_19_exact_shape:
  for +board: Game.Board
  for +before: +List<U32>
  for +left: U32
  for +between_head: U32
  for +between_tail: +List<U32>
  for +right: U32
  for +after: +List<U32>
  for columns_exact: {Cells.columns(board) == List.append(&2, U32, before,
    Con{left, List.append(&2, U32, Con{between_head, between_tail}, Con{right, after})}) : +List<U32>}
  for before_low: CapRowShape.LowColumns(before, 19n)
  for middle_low: CapRowShape.LowColumns(Con{between_head, between_tail}, 19n)
  for after_low: CapRowShape.LowColumns(after, 19n)
  for left_top: {Cells.cell(left, 19n) == True{} : Bool}
  for right_top: {Cells.cell(right, 19n) == True{} : Bool}
  {Cells.row_observation(board, 19n) == Cells.row_zero_prefix(List.length(&2, U32, before),
    Con{True{}, Cells.row_zero_prefix(1n+List.length(&2, U32, between_tail),
      Con{True{}, Cells.bool_zeros(List.length(&2, U32, after))})}) : +List<Bool>}

# Guarantees: adding any number of empty cells on the right preserves row contiguity.
# Why it matters: a sprite window may end before the board's right edge.
law row_run_zero_suffix:
  for +count: Nat
  for +bits: +List<Bool>
  {Cells.row_at_most_one_run(Cells.row_zero_suffix(count, bits)) ==
    Cells.row_at_most_one_run(bits) : Bool}

# Guarantees: taking a prefix of a row with at most one run retains at most one run.
# Why it matters: right-edge placement clips the sprite window to the ten board columns.
law row_run_right_truncation:
  for +count: Nat
  for +bits: +List<Bool>
  for run: {Cells.row_at_most_one_run(bits) == True{} : Bool}
  {Cells.row_at_most_one_run(Cells.row_take(count, bits)) == True{} : Bool}

# Guarantees: a four-lane row with at most one run stays contiguous in the ten-column window placement.
# Why it matters: every horizontal selector, including right-edge clipping and columns beyond the board, preserves the sprite-row shape.
law row_run_window_embedding:
  for +column: Nat
  for +window: Game.Window4
  for +row: Nat
  for sprite_run: {Cells.sprite_row_run(window, row) == True{} : Bool}
  {Cells.row_at_most_one_run(Cells.row_observation(Game.put_window(column, Game.empty(), window), row)) == True{} : Bool}

# Guarantees: every shifted canonical sprite row remains contiguous after horizontal placement.
# Why it matters: overflow-row shape can be transported through hard drop and each board-edge selector.
law row_run_canonical_sprite_placement:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +shift: Nat
  for +column: Nat
  for +row: Nat
  {Cells.row_at_most_one_run(Cells.row_observation(
    Placement.sprite_board(Game.shape(piece, rotation), column, shift), row)) == True{} : Bool}
