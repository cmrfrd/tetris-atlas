import Base
import ./LAWS.bend as Laws
import ./Tetris/Game.bend as Game
import ./Tetris/Cells.bend as Cells
import ./Proofs/Bag.bend as Bag
import ./Proofs/Clearing.bend as Clearing
import ./Proofs/Loss.bend as Loss
import ./Proofs/Order.bend as Order
import ./Proofs/Rows.bend as Rows
import ./Proofs/Collapse.bend as Collapse
import ./Proofs/Count.bend as Count
import ./Proofs/FilterIndex.bend as FilterIndex
import ./Proofs/ClearProvenance.bend as ClearProvenance
import ./Proofs/OverflowAttribution.bend as OverflowAttribution
import ./Proofs/Scan.bend as Scan
import ./Proofs/Mask.bend as Mask
import ./Proofs/FullClear.bend as FullClear
import ./Proofs/Window.bend as Window
import ./Proofs/Band.bend as Band
import ./Proofs/Budget.bend as Budget
import ./Proofs/Height.bend as Height
import ./Proofs/RowRunLists.bend as RowRunLists
import ./Proofs/CapRowShape.bend as CapRowShape
import ./Proofs/Limits.bend as Limits
import ./Proofs/Shift.bend as Shift
import ./Proofs/Geometry.bend as GeometryProof
import ./Proofs/SpriteRows.bend as SpriteRows
import ./Proofs/SpriteColumns.bend as SpriteColumns
import ./Proofs/LandedSupport.bend as LandedSupport
import ./Proofs/CapPersistence.bend as CapPersistence
import ./Proofs/CapStrip.bend as CapStrip
import ./Proofs/CapCoverage.bend as CapCoverage
import ./Proofs/Reflection.bend as ReflectionProof
import ./Proofs/ReflectionPlacement.bend as ReflectionPlacement
import ./Proofs/ReflectionBag.bend as ReflectionBag
import ./Proofs/ReflectionGame.bend as ReflectionGame
import ./Proofs/Sprite.bend as Sprite
import ./Proofs/Horizontal.bend as Horizontal
import ./Proofs/Merge.bend as Merge
import ./Proofs/Preservation.bend as Preservation
import ./Proofs/BagValid.bend as BagValid
import ./Proofs/BagCount.bend as BagCount
import ./Proofs/History.bend as History
import ./Proofs/Collision.bend as Collision
import ./Proofs/Addition.bend as Addition
import ./Proofs/Conservation.bend as Conservation
import ./Proofs/GameHistory.bend as GameHistory
import ./Proofs/Parity.bend as Parity
import ./Proofs/Cycles.bend as Cycles
import ./Proofs/Predecessor.bend as PredecessorProof
import ./Proofs/Descent.bend as Descent
import ./Proofs/Contact.bend as Contact
import ./Proofs/BagHistory.bend as BagHistory
import ./Proofs/BagRun.bend as BagRun
import ./Proofs/BagPartition.bend as BagPartition
import ./Proofs/Solid.bend as SolidProof
import ./Proofs/SolidTransfer.bend as SolidTransfer
import ./Proofs/Capacity.bend as CapacityProof
import ./Proofs/Occupancy.bend as OccupancyProof
import ./Proofs/OccupancyDrop.bend as OccupancyDrop
import ./Proofs/BoardHeight.bend as BoardHeight
import ./Proofs/HeightEnvelope.bend as HeightEnvelopeProof
import ./Proofs/StateHistory.bend as StateHistory
import ./Proofs/MaskHistory.bend as MaskHistory
import ./Proofs/GeometryBridge.bend as GeometryBridge
import ./Proofs/InverseGrid.bend as InverseGridProof

# 01. Game setup and shapes

def Laws.standard_dimensions():
  {==}

def Laws.standard_piece_count():
  {==}

def Laws.empty_not_lost():
  {==}

def Laws.shape_geometry(piece, rotation):
  GeometryProof.exact(piece, rotation)

def Laws.shape_sprite_rows_contiguous(piece, rotation):
  SpriteRows.exact(piece, rotation)

def Laws.shape_sprite_row_contiguous_after_shift(piece, rotation, shift, row):
  SpriteRows.exact_shifted(piece, rotation, shift, row)

def Laws.canonical_sprite_column_geometry(piece, rotation):
  SpriteColumns.canonical_column_facts(piece, rotation)

def Laws.shape_cells(piece, rotation):
  GeometryProof.cells(piece, rotation, GeometryProof.catalog(piece, rotation))

def Laws.shape_checkerboard_counts(piece, rotation):
  GeometryProof.colors(piece, rotation, GeometryProof.catalog(piece, rotation))

def Laws.checkerboard_translation(x, y, dx, dy):
  Parity.translate_grid(x, y, dx, dy)

def Laws.shape_offsets(piece, rotation):
  GeometryProof.offsets(piece, rotation, GeometryProof.catalog(piece, rotation))

def Laws.shape_width(piece, rotation):
  GeometryProof.width(piece, rotation, GeometryProof.catalog(piece, rotation))

def Laws.o_rotation(board, remaining, rotation, column):
  {==}

def Laws.opening_drop(piece, rotation):
  match piece rotation:
    case Game.O{} Game.R0{}:
      (Game.State{Game.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, ({==}, {==}, {==}))
    case Game.O{} Game.R90{}:
      (Game.State{Game.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, ({==}, {==}, {==}))
    case Game.O{} Game.R180{}:
      (Game.State{Game.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, ({==}, {==}, {==}))
    case Game.O{} Game.R270{}:
      (Game.State{Game.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, ({==}, {==}, {==}))
    case Game.I{} Game.R0{}:
      (Game.State{Game.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}, 125}, ({==}, {==}, {==}))
    case Game.I{} Game.R90{}:
      (Game.State{Game.Board{15, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 125}, ({==}, {==}, {==}))
    case Game.I{} Game.R180{}:
      (Game.State{Game.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}, 125}, ({==}, {==}, {==}))
    case Game.I{} Game.R270{}:
      (Game.State{Game.Board{15, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 125}, ({==}, {==}, {==}))
    case Game.S{} Game.R0{}:
      (Game.State{Game.Board{1, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 123}, ({==}, {==}, {==}))
    case Game.S{} Game.R90{}:
      (Game.State{Game.Board{6, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 123}, ({==}, {==}, {==}))
    case Game.S{} Game.R180{}:
      (Game.State{Game.Board{1, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 123}, ({==}, {==}, {==}))
    case Game.S{} Game.R270{}:
      (Game.State{Game.Board{6, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 123}, ({==}, {==}, {==}))
    case Game.Z{} Game.R0{}:
      (Game.State{Game.Board{2, 3, 1, 0, 0, 0, 0, 0, 0, 0}, 119}, ({==}, {==}, {==}))
    case Game.Z{} Game.R90{}:
      (Game.State{Game.Board{3, 6, 0, 0, 0, 0, 0, 0, 0, 0}, 119}, ({==}, {==}, {==}))
    case Game.Z{} Game.R180{}:
      (Game.State{Game.Board{2, 3, 1, 0, 0, 0, 0, 0, 0, 0}, 119}, ({==}, {==}, {==}))
    case Game.Z{} Game.R270{}:
      (Game.State{Game.Board{3, 6, 0, 0, 0, 0, 0, 0, 0, 0}, 119}, ({==}, {==}, {==}))
    case Game.T{} Game.R0{}:
      (Game.State{Game.Board{2, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 111}, ({==}, {==}, {==}))
    case Game.T{} Game.R90{}:
      (Game.State{Game.Board{2, 7, 0, 0, 0, 0, 0, 0, 0, 0}, 111}, ({==}, {==}, {==}))
    case Game.T{} Game.R180{}:
      (Game.State{Game.Board{1, 3, 1, 0, 0, 0, 0, 0, 0, 0}, 111}, ({==}, {==}, {==}))
    case Game.T{} Game.R270{}:
      (Game.State{Game.Board{7, 2, 0, 0, 0, 0, 0, 0, 0, 0}, 111}, ({==}, {==}, {==}))
    case Game.L{} Game.R0{}:
      (Game.State{Game.Board{1, 1, 3, 0, 0, 0, 0, 0, 0, 0}, 95}, ({==}, {==}, {==}))
    case Game.L{} Game.R90{}:
      (Game.State{Game.Board{7, 1, 0, 0, 0, 0, 0, 0, 0, 0}, 95}, ({==}, {==}, {==}))
    case Game.L{} Game.R180{}:
      (Game.State{Game.Board{3, 2, 2, 0, 0, 0, 0, 0, 0, 0}, 95}, ({==}, {==}, {==}))
    case Game.L{} Game.R270{}:
      (Game.State{Game.Board{4, 7, 0, 0, 0, 0, 0, 0, 0, 0}, 95}, ({==}, {==}, {==}))
    case Game.J{} Game.R0{}:
      (Game.State{Game.Board{3, 1, 1, 0, 0, 0, 0, 0, 0, 0}, 63}, ({==}, {==}, {==}))
    case Game.J{} Game.R90{}:
      (Game.State{Game.Board{1, 7, 0, 0, 0, 0, 0, 0, 0, 0}, 63}, ({==}, {==}, {==}))
    case Game.J{} Game.R180{}:
      (Game.State{Game.Board{2, 2, 3, 0, 0, 0, 0, 0, 0, 0}, 63}, ({==}, {==}, {==}))
    case Game.J{} Game.R270{}:
      (Game.State{Game.Board{7, 4, 0, 0, 0, 0, 0, 0, 0, 0}, 63}, ({==}, {==}, {==}))

# 02. Placement and hard drop

def Laws.window_round_trip(column, board):
  Window.round_trip(column, board)

def Laws.right_wall(board, remaining, piece, rotation, extra):
  match piece rotation:
    case Game.O{} _: {==}
    case Game.I{} Game.R0{}: {==}
    case Game.I{} Game.R90{}: {==}
    case Game.I{} Game.R180{}: {==}
    case Game.I{} Game.R270{}: {==}
    case Game.S{} Game.R0{}: {==}
    case Game.S{} Game.R90{}: {==}
    case Game.S{} Game.R180{}: {==}
    case Game.S{} Game.R270{}: {==}
    case Game.Z{} Game.R0{}: {==}
    case Game.Z{} Game.R90{}: {==}
    case Game.Z{} Game.R180{}: {==}
    case Game.Z{} Game.R270{}: {==}
    case Game.T{} Game.R0{}: {==}
    case Game.T{} Game.R90{}: {==}
    case Game.T{} Game.R180{}: {==}
    case Game.T{} Game.R270{}: {==}
    case Game.L{} Game.R0{}: {==}
    case Game.L{} Game.R90{}: {==}
    case Game.L{} Game.R180{}: {==}
    case Game.L{} Game.R270{}: {==}
    case Game.J{} Game.R0{}: {==}
    case Game.J{} Game.R90{}: {==}
    case Game.J{} Game.R180{}: {==}
    case Game.J{} Game.R270{}: {==}

def Laws.merge_changes_only_band(board, shape, column):
  Band.merge_frame(board, shape, column)

def Laws.height_exact(column):
  Height.exact(column)

def Laws.live_column_heights(board, live):
  Limits.of_board(board, live)

def Laws.placement_uses_common_shift(window, shape):
  Shift.mapped(window, shape)

def Laws.landing_shift_upper(window, shape):
  Shift.upper(window, shape)

def Laws.live_landing_shift_bounds(board, shape, column, live):
  Shift.live_bounds(board, shape, column, live)

def Laws.translated_piece_cells(window, piece, rotation):
  Sprite.actual(window, piece, rotation)

def Laws.sparse_piece_cells(window, piece, rotation, column, valid):
  Horizontal.actual(window, piece, rotation, column, valid)

def Laws.merge_union(board, shape, column):
  Merge.actual(board, shape, column)

def Laws.landing_sprite_disjoint(board, piece, rotation, column, live):
  Collision.actual(board, piece, rotation, column, live)

def Laws.legal_merge_adds_four(board, piece, rotation, column, live, valid):
  Addition.added_four(board, piece, rotation, column, live, valid)

def Laws.action_catalog_complete(rotation, column, valid):
  PredecessorProof.catalog_contains(rotation, column, valid)

def Laws.play_representative_rotation(board, bag, piece, rotation, column):
  PredecessorProof.play_representative(board, bag, piece, rotation, column)

def Laws.reduced_action_catalog_complete(piece, rotation, column, valid):
  PredecessorProof.actions_complete(piece, rotation, column, valid)

def Laws.hard_drop_descent_clear(board, piece, rotation, column, shift, live, valid, below):
  (Descent.disjoint(board, piece, rotation, column, shift, live, below), Descent.four(board, piece, rotation, column, shift, valid, below))

def Laws.hard_drop_blocked_below(board, piece, rotation, column, live, valid):
  Contact.actual(board, piece, rotation, column, live)

def Laws.shifted_packed_lane_below_parent_top(sprite_column, old_column, shift, row,
  nonzero, encoded_bottom, height_bound, shift_bound, below):
  LandedSupport.shifted_packed_lane_below_parent_top(sprite_column, old_column, shift, row,
    nonzero, encoded_bottom, height_bound, shift_bound, below)

def Laws.zero_lane_shifted_cell_false(shift, row):
  LandedSupport.zero_lane_shifted_cell_false(shift, row)

def Laws.landed_sprite_below_parent_column(board, piece, rotation, column, index, row, live, below):
  LandedSupport.cell_at(board, piece, rotation, column, index, row, live, below)

def Laws.landed_sprite_no_short_ceiling_strip(board, piece, rotation, column, fit):
  CapStrip.landed_short_strips(board, piece, rotation, column, fit)

# 03. Row clearing and loss

def Laws.clear_no_full(board, no_full):
  Clearing.no_full_clear(board, no_full)

def Laws.play_line_bound(turn, rotation, column):
  Clearing.play_bound(turn, rotation, column)

def Laws.loss_matches_ceiling(board):
  match board:
    case Game.Board{a, b, c, d, e, f, g, h, i, j}:
      Loss.chain([b, c, d, e, f, g, h, i, j], a)

def Laws.clear_before_loss(turn, rotation, column):
  Order.play_model(turn, rotation, column)

def Laws.successful_draw_clear_exact(parent, piece, rotation, column, next, lines, normalized, accepted):
  InverseGridProof.successful_draw_clear_exact(parent, piece, rotation, column, next, lines,
    normalized, accepted)

def Laws.successful_draw_positive_clear_row_19_is_sprite(parent, piece, rotation, column, next, lines,
  live, normalized, positive_lines, accepted):
  OverflowAttribution.successful_draw_positive_clear_row_19_is_sprite(parent, piece, rotation,
    column, next, lines, live, normalized, positive_lines, accepted)

def Laws.successful_zero_clear_is_merge(parent, piece, rotation, column, next, normalized, accepted):
  InverseGridProof.successful_zero_clear(parent, piece, rotation, column, next, normalized, accepted)

def Laws.successful_zero_clear_is_union(parent, piece, rotation, column, next, normalized, accepted):
  InverseGridProof.successful_zero_clear_union(parent, piece, rotation, column, next, normalized, accepted)

def Laws.successful_draw_positive_clear_row_19_one_run(parent, piece, rotation, column, next, lines,
  live, normalized, positive_lines, accepted):
  OverflowAttribution.successful_draw_positive_clear_row_19_one_run(parent, piece, rotation,
    column, next, lines, live, normalized, positive_lines, accepted)

def Laws.successful_draw_row_19_gap_implies_zero_lines(parent, piece, rotation, column, next, lines,
  live, normalized, accepted, gap):
  OverflowAttribution.successful_draw_row_19_gap_implies_zero_lines(parent, piece, rotation,
    column, next, lines, live, normalized, accepted, gap)

def Laws.successful_draw_row_19_two_cell_gap_implies_zero_lines(parent, piece, rotation, column,
  next, lines, prefix, gap, suffix, live, normalized, accepted, row_shape):
  OverflowAttribution.successful_draw_two_cell_gap_implies_zero_lines(parent, piece, rotation,
    column, next, lines, prefix, gap, suffix, live, normalized, accepted, row_shape)

def Laws.full_rows_exact(board, row):
  Rows.exact(board, row)

def Laws.placement_full_rows_stay_below_ceiling(board, piece, rotation, column, live):
  GeometryBridge.merge_high_rows_zero(board, Game.shape(piece, rotation), column, live)

def Laws.collapse_column_exact(column, row):
  Collapse.column_exact(column, row)

def Laws.collapse_board_exact(board, row):
  Collapse.board_exact(board, row)

def Laws.collapse_column_count(column, row):
  Count.column_count(column, row)

def Laws.filter_column_count(column, mask):
  Count.filter_column_count(column, mask)

def Laws.filter_row_provenance(n, word, mask, row, within, retained, below):
  FilterIndex.exact(n, word, mask, row, within, retained, below)

def Laws.u32_shrn_cell_index(column, row, shift):
  FilterIndex.shrn_cell_index(column, shift, row)

def Laws.collapse_full_row_count(board, row, full):
  Count.board_full(board, row, full)

def Laws.clear_row_index(mask):
  Scan.exact(mask)

def Laws.clear_row_selected(mask, nonzero):
  Scan.selected(mask, nonzero)

def Laws.clear_rows_below(mask, row, below):
  Scan.below(mask, row, below)

def Laws.clear_mask_synchronized(board, row):
  Mask.synchronized(board, row)

def Laws.clear_exact(fuel, board, enough):
  FullClear.exact(fuel, board, enough)

def Laws.merge_line_budget(board, shape, column, normalized):
  Budget.bound(board, shape, column, normalized)

def Laws.placement_clearing_exact(board, shape, column, normalized):
  Budget.clear_exact(board, shape, column, normalized)

def Laws.placement_clear_row_19_source(board, piece, rotation, column, live, normalized, positive):
  ClearProvenance.placement_row_source(board, piece, rotation, column, live, normalized, positive)

def Laws.placement_overflow_row_sprite(board, piece, rotation, column, row, live, row_high):
  OverflowAttribution.placement_overflow_attributed(board, piece, rotation, column, row, live, row_high)

def Laws.placement_clear_row_19_is_sprite(board, piece, rotation, column, live, normalized, positive):
  OverflowAttribution.placement_clear_row_19_is_sprite(board, piece, rotation, column, live, normalized, positive)

def Laws.successful_zero_clear_keeps_ceiling_column(parent, piece, rotation, column, next, index,
  live, normalized, accepted, already_top):
  CapPersistence.ceiling_column(parent, piece, rotation, column, next, index,
    live, normalized, accepted, already_top)

def Laws.successful_zero_clear_keeps_isolated_gapped_cap(parent, piece, rotation, column, next,
  index, offset, live, normalized, accepted, within, top, left_bound, right_bound, gap):
  CapPersistence.isolated_gapped_column(parent, piece, rotation, column, next, index, offset,
    live, normalized, accepted, within, top, left_bound, right_bound, gap)

def Laws.successful_zero_clear_keeps_cap_supported_by_packed_parent(parent, piece, rotation, column, next,
  index, offset, before, after, live, normalized, accepted, within, top, left_bound, right_bound,
  layout, packed, occupied, prefix, suffix):
  CapPersistence.isolated_column_from_packed_parent(parent, piece, rotation, column, next,
    index, offset, before, after, live, normalized, accepted, within, top, left_bound, right_bound,
    layout, packed, occupied, prefix, suffix)

# 04. State validity and conservation

def Laws.initial_board_valid():
  ({==}, {==})

def Laws.successful_board_preserved(turn, rotation, column, normalized):
  Preservation.play(turn, rotation, column, normalized)

def Laws.successful_play_conserves_cells(turn, rotation, column, valid):
  Conservation.play(turn, rotation, column, valid)

def Laws.game_history_conserves_cells(records, start, end, initial, history):
  GameHistory.result(records, start, end, initial, history)

def Laws.new_game_cells_even(records, end, history):
  Parity.new_game(records, end, history)

def Laws.same_board_bag_cycle_multiple_five(records, start, end, bags, initial, history, same, pieces):
  Cycles.actual(records, start, end, bags, initial, history, same, pieces)

def Laws.initial_state_valid():
  (({==}, {==}), {==})

def Laws.game_history_state_valid(records, start, end, initial, history):
  StateHistory.preserve(records, start, end, initial, history)

# 05. Bags and draw histories

def Laws.full_contains(piece):
  match piece:
    case Game.O{}: {==}
    case Game.I{}: {==}
    case Game.S{}: {==}
    case Game.Z{}: {==}
    case Game.T{}: {==}
    case Game.L{}: {==}
    case Game.J{}: {==}

def Laws.exhausted_refills(piece):
  match piece:
    case Game.O{}: {==}
    case Game.I{}: {==}
    case Game.S{}: {==}
    case Game.Z{}: {==}
    case Game.T{}: {==}
    case Game.L{}: {==}
    case Game.J{}: {==}

def Laws.draw_effect(board, mask, piece):
  Bag.draw_effect(board, mask, piece)

def Laws.draw_refills(board, piece):
  {==}

def Laws.reject_absent(board, mask, piece, nonempty, absent):
  Bag.reject_absent(board, mask, piece, nonempty, absent)

def Laws.accept_present(board, mask, piece, nonempty, present):
  Bag.accept_present(board, mask, piece, nonempty, present)

def Laws.other_piece_preserved(board, mask, piece, other, different):
  Bag.draw_other(board, mask, piece, other, different)

def Laws.initial_bag_valid():
  {==}

def Laws.draw_bag_preserved(state, piece, valid):
  BagValid.draw(state, piece, valid)

def Laws.play_bag_preserved(turn, rotation, column, valid):
  BagValid.play(turn, rotation, column, valid)

def Laws.draw_removes_one(state, piece):
  BagCount.draw(state, piece)

def Laws.bag_epoch_count(records, start, end, epoch):
  History.count(records, start, end, epoch)

def Laws.bag_epoch_bound(records, end, epoch):
  History.bounded(records, end, epoch)

def Laws.seven_draws_exhaust_bag(records, end, epoch, seven):
  History.exhausted(records, end, epoch, seven)

def Laws.bag_prefix_no_repeat(records, query, end, epoch):
  BagHistory.prefix(records, query, end, epoch)

def Laws.full_bag_exactly_once(records, query, epoch):
  BagHistory.full_bag(records, query, epoch)

def Laws.all_bags_exactly_once(records, query, history):
  BagHistory.batches(records, query, history)

def Laws.bag_batches_are_continuous(batches, history):
  BagRun.continuous(batches, history)

def Laws.play_preserves_remaining(turn, rotation, column):
  MaskHistory.play(turn, rotation, column)

def Laws.game_history_bag_trace(records, start, end, history):
  MaskHistory.extract(records, start, end, history)

def Laws.continuous_bag_partition(records, end, run):
  BagPartition.partition(records, end, run)

def Laws.game_history_bag_partition(records, end, history):
  BagPartition.actual(records, end, history)

# 06. Occupancy and height

def Laws.solid_column_exact(column):
  SolidProof.column(column)

def Laws.successful_zero_clear_solid_column_predecessor(parent, piece, rotation, column, next, index,
  live, normalized, accepted, child_solid):
  SolidTransfer.successful_zero_clear_solid_column_predecessor(parent, piece, rotation, column, next, index,
    live, normalized, accepted, child_solid)

def Laws.solid_boundary_exact(height, board, remaining):
  SolidProof.boundary(height, board, remaining)

def Laws.normalized_occupancy_capacity(board, height, normalized, within):
  CapacityProof.actual(board,height,normalized,within)

def Laws.occupied_rows_exact(board,row):
  OccupancyProof.exact(board,row)

def Laws.occupied_rows_collapse(board,row):
  OccupancyProof.collapsed(board,row)

def Laws.packed_rows_collapse(board,row,packed):
  OccupancyProof.packed_collapse(board,row,packed)

def Laws.packed_rows_clear(fuel,mask,board,count,done,packed):
  OccupancyProof.packed_clear(fuel,mask,board,count,done,packed)

def Laws.packed_rows_merge(board,piece,rotation,column,live,packed,fits):
  OccupancyDrop.packed_merge(board,piece,rotation,column,packed,fits)

def Laws.packed_rows_play(board,remaining,piece,rotation,column,next,lines,live,packed,accepted):
  OccupancyDrop.successful(board,remaining,piece,rotation,column,next,lines,packed,accepted)

def Laws.packed_rows_history(records,end,history):
  OccupancyDrop.preserve(records,Game.init(),end,{==},history)

def Laws.occupied_height_exact(board):
  BoardHeight.exact(board)

def Laws.packed_height_count(column,packed):
  BoardHeight.packed_count(column,packed)

def Laws.packed_full_row_height(board,row,packed,full):
  BoardHeight.collapse_height(board,row,packed,full)

def Laws.packed_clear_height(fuel,board,packed):
  BoardHeight.clear_actual(fuel,board,packed)

def Laws.hard_drop_height_bounds(board,piece,rotation,column,live,fits):
  BoardHeight.merge_bounds(board,piece,rotation,column,fits)

def Laws.successful_height_bounds(board,remaining,piece,rotation,column,next,lines,live,packed,accepted):
  BoardHeight.successful(board,remaining,piece,rotation,column,next,lines,packed,accepted)

def Laws.successful_merge_height(board,remaining,piece,rotation,column,next,lines,live,packed,accepted):
  HeightEnvelopeProof.successful_merge(board,remaining,piece,rotation,column,next,lines,packed,accepted)

def Laws.history_height_bounds(records,start,end,valid,packed,history):
  HeightEnvelopeProof.history_bounds(records,start,end,valid,packed,history)

def Laws.history_parent_envelope(prefix,suffix,start,middle,end,start_cap,end_cap,valid,packed,first,last,start_bound,end_bound):
  HeightEnvelopeProof.parent(prefix,suffix,start,middle,end,start_cap,end_cap,valid,packed,first,last,start_bound,end_bound)

def Laws.history_temporary_envelope(prefix,suffix,start,middle,next,end,piece,rotation,column,lines,start_cap,end_cap,valid,packed,first,accepted,last,start_bound,end_bound):
  HeightEnvelopeProof.temporary(prefix,suffix,start,middle,next,end,piece,rotation,column,lines,start_cap,end_cap,valid,packed,first,accepted,last,start_bound,end_bound)

def Laws.packed_coverage_forces_only_column(board, before, selected, after, row, upper, layout,
  packed, ordered, occupied, prefix, suffix):
  CapCoverage.packed_row_forces_only_column(board, before, selected, after, row, upper, layout,
    packed, ordered, occupied, prefix, suffix)

# 07. Reflection

def Laws.reflection_board_involution(value):
  ReflectionProof.board_involution(value)

def Laws.reflection_shape(piece, rotation):
  ReflectionProof.shape(piece, rotation)

def Laws.reflection_full_rows(value):
  ReflectionProof.full_rows(value)

def Laws.reflection_clear(fuel, mask, value, count, done):
  ReflectionProof.clear(fuel, mask, value, count, done)

def Laws.reflection_clear_full_rows(fuel, value):
  ReflectionProof.clear_full(fuel, value)

def Laws.reflection_loss(value):
  ReflectionProof.loss(value)

def Laws.reflection_legal_play(board, remaining, piece, rotation, column, valid):
  ReflectionPlacement.play(board, remaining, piece, rotation, column, valid)

def Laws.reflection_state_involution(value):
  ReflectionGame.state_involution(value)

def Laws.reflection_piece_involution(piece):
  ReflectionBag.piece_involution(piece)

def Laws.reflection_initial_state():
  {==}

def Laws.reflection_draw(state, piece):
  ReflectionBag.draw(state, piece)

def Laws.reflection_play(board, remaining, piece, rotation, column, valid):
  ReflectionGame.play(Game.Turn{board, remaining, piece}, rotation, column, valid)

# 08. Horizontal row-run support

def Laws.row_run_four_lane_agreement(a, b, c, d):
  RowRunLists.four_lanes(a, b, c, d)

def Laws.row_run_zero_prefix(bits, count):
  RowRunLists.one_run_zero_prefix(bits, count)

def Laws.row_two_cell_gap_not_contiguous(prefix, gap, suffix):
  RowRunLists.row_two_cell_gap_not_contiguous(prefix, gap, Cells.bool_zeros(suffix))

def Laws.two_caps_row_19_exact_shape(board, before, left, between_head, between_tail,
  right, after, columns_exact, before_low, middle_low, after_low, left_top, right_top):
  CapRowShape.two_caps_row_19_shape(board, before, left, between_head, between_tail,
    right, after, columns_exact, before_low, middle_low, after_low, left_top, right_top)

def Laws.row_run_zero_suffix(count, bits):
  RowRunLists.one_run_zero_suffix(count, bits)

def Laws.row_run_right_truncation(count, bits, run):
  RowRunLists.one_run_take(count, bits, run)

def Laws.row_run_window_embedding(column, window, row, sprite_run):
  RowRunLists.window_row_embeds_one_run(column, window, row, sprite_run)

def Laws.row_run_canonical_sprite_placement(piece, rotation, shift, column, row):
  RowRunLists.canonical_sprite_board_row(piece, rotation, column, shift, row)
