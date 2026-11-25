import Base
import ./Proofs/InversePartition.bend as InversePartition
import ./Proofs/InverseState.bend as InverseStateProof
import ./Tetris/Policy.bend as Policy
import ./LAWS.bend as Laws
import ./Tetris/Game.bend as Game
import ./Proofs/Bag.bend as Bag
import ./Proofs/Clearing.bend as Clearing
import ./Proofs/Loss.bend as Loss
import ./Proofs/Order.bend as Order
import ./Proofs/Rows.bend as Rows
import ./Proofs/Collapse.bend as Collapse
import ./Proofs/Count.bend as Count
import ./Proofs/Scan.bend as Scan
import ./Proofs/Mask.bend as Mask
import ./Proofs/FullClear.bend as FullClear
import ./Proofs/Window.bend as Window
import ./Proofs/Band.bend as Band
import ./Proofs/Budget.bend as Budget
import ./Proofs/Height.bend as Height
import ./Proofs/Limits.bend as Limits
import ./Proofs/Shift.bend as Shift
import ./Proofs/Geometry.bend as GeometryProof
import ./Proofs/Reflection.bend as ReflectionProof
import ./Proofs/ReflectionPlacement.bend as ReflectionPlacement
import ./Proofs/ReflectionBag.bend as ReflectionBag
import ./Proofs/ReflectionGame.bend as ReflectionGame
import ./Proofs/ReflectionPolicy.bend as ReflectionPolicy
import ./Proofs/PolicyShards.bend as PolicyShards
import ./Proofs/PolicyEntry.bend as PolicyEntry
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
import ./Proofs/Equality.bend as EqualityProof
import ./Proofs/Policy.bend as PolicyProof
import ./Proofs/Predecessor.bend as PredecessorProof
import ./Proofs/Descent.bend as Descent
import ./Proofs/Contact.bend as Contact
import ./Proofs/BagHistory.bend as BagHistory
import ./Proofs/BagRun.bend as BagRun
import ./Proofs/BagPartition.bend as BagPartition
import ./Proofs/Return.bend as ReturnProof
import ./Proofs/ReturnDag.bend as ReturnDagProof
import ./Proofs/ReturnBank.bend as ReturnBank
import ./Proofs/ReturnCursor.bend as ReturnCursor
import ./Proofs/ReturnRowAddress.bend as ReturnRowAddress
import ./Proofs/ReturnGraphBank.bend as ReturnGraphBank
import ./Proofs/SharedReturnGraph.bend as SharedReturnGraph
import ./Proofs/BoundedReturnDag.bend as BoundedReturnDagProof
import ./Proofs/Solid.bend as SolidProof
import ./Proofs/Potential.bend as PotentialProof
import ./Proofs/PotentialStep.bend as PotentialStep
import ./Proofs/PotentialHistory.bend as PotentialHistory
import ./Proofs/PotentialPruning.bend as PotentialPruning
import ./Proofs/ReturnBudget.bend as ReturnBudgetProof
import ./Proofs/RegionalBudget.bend as RegionalBudgetProof
import ./Proofs/FloorBarrier.bend as FloorBarrierProof
import ./Proofs/Capacity.bend as CapacityProof
import ./Proofs/BoundaryKey.bend as BoundaryKeyProof
import ./Proofs/Occupancy.bend as OccupancyProof
import ./Proofs/OccupancyDrop.bend as OccupancyDrop
import ./Proofs/BoardHeight.bend as BoardHeight
import ./Proofs/HeightEnvelope.bend as HeightEnvelopeProof
import ./Proofs/RowRestore.bend as RowRestoreProof
import ./Proofs/RowSupport.bend as RowSupportProof
import ./Proofs/ParentRestore.bend as ParentRestoreProof
import ./Proofs/Submasks.bend as SubmasksProof
import ./Proofs/InverseGrid.bend as InverseGridProof
import ./Proofs/StateHistory.bend as StateHistory
import ./Proofs/MaskHistory.bend as MaskHistory
import ./Examples/FiveBag.bend as FiveBagExamples
import ./Proofs/FiveBag.bend as FiveBagProof
import ./Tetris/FiveBag.bend as FiveBagSpec
import ./Proofs/ReturnSearch.bend as ReturnSearchProof
import ./Proofs/ReturnPlacement.bend as ReturnPlacement
import ./Tetris/ReturnSearch.bend as ReturnSearch
import ./Proofs/ReturnRounds.bend as ReturnRoundsProof
import ./Proofs/ReturnDiagnostics.bend as ReturnDiagnosticsProof
import ./Proofs/ReturnDeficit.bend as ReturnDeficitProof
import ./Proofs/ReturnTerminal.bend as ReturnTerminalProof
import ./Proofs/ReturnSchedule.bend as ReturnScheduleProof
import ./Proofs/ReturnBeam.bend as ReturnBeamProof
import ./Proofs/ReturnChoice.bend as ReturnChoice

# 01. Game setup and shapes

def Laws.standard_dimensions():
  {==}

def Laws.standard_piece_count():
  {==}

def Laws.empty_not_lost():
  {==}

def Laws.shape_geometry(piece, rotation):
  GeometryProof.exact(piece, rotation)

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

def Laws.full_rows_exact(board, row):
  Rows.exact(board, row)

def Laws.collapse_column_exact(column, row):
  Collapse.column_exact(column, row)

def Laws.collapse_board_exact(board, row):
  Collapse.board_exact(board, row)

def Laws.collapse_column_count(column, row):
  Count.column_count(column, row)

def Laws.filter_column_count(column, mask):
  Count.filter_column_count(column, mask)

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

# 08. Online policies and entry

def Laws.reflection_policy_reply(state, piece, proxy, choice, next, lines, drawn, played):
  ReflectionPolicy.from_proxy(state, piece, proxy, choice, next, lines, drawn, played)

def Laws.reflection_policy_orbit_step(representatives, state, piece, proxy, choice, next, lines, drawn, played, member):
  ReflectionPolicy.orbit_reply(representatives, state, piece, proxy, choice, next, lines, drawn, played, member)

def Laws.reflection_policy_closed_step(policy, representatives, state, piece, checked, member):
  ReflectionPolicy.advance_closed(policy, representatives, state, piece, checked, member)

def Laws.reflection_policy_closed_prefix(pieces, policy, representatives, state, checked, member):
  ReflectionPolicy.run_closed(pieces, policy, representatives, state, checked, member)

def Laws.reflection_policy_closed_new_game(pieces, policy, representatives, checked, member):
  ReflectionPolicy.run_closed(pieces, policy, representatives, Game.init(), checked, member)

def Laws.policy_shards_join(local, policy, rest, representatives, head, tail):
  PolicyShards.join(local, policy, rest, representatives, head, tail)

def Laws.policy_shards_closed_step(shards, representatives, state, piece, checked, member):
  PolicyShards.advance_closed(shards, representatives, state, piece, checked, member)

def Laws.policy_shards_closed_prefix(pieces, shards, representatives, state, checked, member):
  PolicyShards.run_closed(pieces, shards, representatives, state, checked, member)

def Laws.policy_shards_closed_new_game(pieces, shards, representatives, checked, member):
  PolicyShards.run_closed(pieces, shards, representatives, Game.init(), checked, member)

def Laws.policy_entry_arrival(plan, pieces, safe, state, checked, member):
  PolicyEntry.enter_checked(plan, pieces, safe, state, checked, member)

def Laws.policy_entry_new_game(plan, pieces, safe, shards, checked, member, closed):
  PolicyEntry.survives_from_init(plan, pieces, safe, shards, checked, member, closed)

def Laws.policy_member_complete(nodes, state, found):
  PolicyProof.member_complete(nodes, state, found)

def Laws.policy_choose_first_match(turn, key, move, rest, same):
  PolicyProof.choose_first(turn, key, move, rest, same)

def Laws.state_equality_exact(left, right):
  (checked => EqualityProof.state_sound(left, right, checked), same => EqualityProof.state_complete(left, right, same))

def Laws.policy_predecessor_exact(policy, nodes, state):
  (checked => PolicyProof.local_sound(policy, nodes, state, checked), local => PolicyProof.local_complete(policy, nodes, state, local))

def Laws.closed_policy_admitted(policy, nodes, state, checked, membership):
  PolicyProof.closed_admitted(policy, nodes, state, checked, membership)

def Laws.closed_policy_response(policy, nodes, state, piece, checked, membership):
  PolicyProof.closed_piece(policy, nodes, state, piece, checked, membership)

def Laws.closed_policy_all_prefixes(pieces, policy, nodes, state, checked, membership):
  PolicyProof.safe(pieces, policy, nodes, state, checked, membership)

def Laws.closed_policy_new_game(pieces, policy, nodes, checked, initial):
  PolicyProof.safe(pieces, policy, nodes, Game.init(), checked, initial)

def Laws.controllable_predecessor_exact(nodes, state):
  (checked => PredecessorProof.sound(nodes, state, checked), meaning => PredecessorProof.complete(nodes, state, meaning))

# 09. Return certificates

def Laws.return_tree_sound(tree, goal, state, checked):
  ReturnProof.sound(tree, goal, state, checked)

def Laws.return_tree_refills(board, goal, o, i, s, z, t, l, j):
  ReturnProof.refills(board, goal, o, i, s, z, t, l, j)

def Laws.return_graph_sound(nodes, goal, root, state, depth, checked):
  ReturnDagProof.sound(nodes, goal, root, state, depth, checked)

def Laws.return_graph_all_rows(nodes, goal, checked):
  ReturnDagProof.programs(nodes, goal, checked)

def Laws.return_bank_prefix(pieces, rows, entry, state, closed, accepted):
  ReturnBank.run_closed(pieces, rows, entry, state, closed, accepted)

def Laws.return_bank_new_game(pieces, rows, entry, closed, accepted):
  ReturnBank.run_closed(pieces, rows, entry, Game.init(), closed, accepted)

def Laws.return_cursor_root(nodes, goal, id, state, depth, accepted):
  ReturnCursor.open_checked(nodes, goal, id, state, depth, accepted)

def Laws.return_cursor_step(cursor, piece, goal, checked):
  ReturnCursor.advance_valid(cursor, piece, goal, checked)

def Laws.return_graph_bank_restart(bank, state, closed, arrived):
  ReturnGraphBank.restart(bank, state, closed, arrived)

def Laws.return_graph_bank_prefix(pieces, bank, graph, root, depth, state, closed, accepted):
  ReturnGraphBank.run_closed(pieces, bank, graph, root, depth, state, closed, accepted)

def Laws.return_graph_bank_new_game(pieces, bank, graph, root, depth, closed, accepted):
  ReturnGraphBank.run_closed(pieces, bank, graph, root, depth, Game.init(), closed, accepted)

def Laws.return_graph_prefix_join(count, rows, goal, head, tail):
  SharedReturnGraph.prefix_join(count, rows, goal, head, tail)

def Laws.shared_return_graph_closed(roots, graph, checked):
  SharedReturnGraph.closed_checked(roots, graph, checked)

def Laws.shared_return_graph_new_game(pieces, roots, graph, entry, id, depth, closed, accepted):
  SharedReturnGraph.run_new_game(pieces, roots, graph, entry, id, depth, closed, accepted)

def Laws.return_graph_row_address(newer, rows, zero_based_id, goal, checked, sized):
  ReturnRowAddress.address(newer, rows, zero_based_id, goal, checked, sized)

def Laws.bounded_graph_sound(nodes, goal, root, state, depth, checked):
  BoundedReturnDagProof.sound(nodes, goal, root, state, depth, checked)

def Laws.bounded_graph_refines_exact(nodes, goal, root, state, depth, checked):
  BoundedReturnDagProof.refines(nodes, goal, root, state, depth, checked)

def Laws.bounded_graph_rejects_empty(goal, root, state, depth):
  {==}

def Laws.bounded_terminal_exact(depth, state, older, goal):
  match depth:
    case 0n: {==}
    case 1n+p: {==}

# 10. Potential and budgets

def Laws.potential_overhang_exact(column):
  PotentialProof.overhang(column)

def Laws.potential_overhang_full_row(column, row, full):
  PotentialProof.overhang_full_row(column, row, full)

def Laws.potential_exact(board):
  PotentialProof.exact(board)

def Laws.potential_full_row(board, row, full):
  PotentialProof.full_row(board, row, full)

def Laws.potential_clear(fuel, board, count):
  PotentialProof.clearing(fuel, board, count)

def Laws.potential_solid_zero(board, solid):
  PotentialProof.solid_zero(board, solid)

def Laws.potential_play_bound(turn, rotation, column, valid):
  PotentialStep.play(turn, rotation, column, valid)

def Laws.potential_history_bound(records, start, end, valid, history, solid):
  PotentialHistory.solid_bound(records, start, end, valid, history, solid)

def Laws.potential_pruning_sound(records, start, end, depth, valid, history, solid, within):
  PotentialPruning.never_pruned(records, start, end, depth, valid, history, solid, within)

def Laws.potential_pruning_exact(board, depth):
  PotentialPruning.exact(board, depth)

def Laws.return_budget_sound(records, start, end, depth, cap, valid, history, terminal, within):
  ReturnBudgetProof.never_pruned(records, start, end, depth, cap, valid, history, terminal, within)

def Laws.return_budget_exact(board, depth, cap):
  ReturnBudgetProof.exact(board, depth, cap)

def Laws.return_budget_zero(board, depth):
  ReturnBudgetProof.zero(board, depth)

def Laws.regional_local_height(height, cells, deficit, budget):
  RegionalBudgetProof.local(height,cells,deficit,budget)

def Laws.regional_raised_height(height, offset, cells, other, deficit, played, other_played, budget):
  RegionalBudgetProof.raised(height,offset,cells,other,deficit,played,other_played,budget)

def Laws.floor_barrier_merge(board, piece, rotation, column, index, live, blocked):
  FloorBarrierProof.merge(board,piece,rotation,column,index,live,blocked)

def Laws.floor_barrier_prefix(board, index, blocked, prefix):
  FloorBarrierProof.prefix(board,index,blocked,prefix)

# 11. Inverse transitions and partitions

def Laws.restore_filtered_column(column,removed,covered):
  RowRestoreProof.column(column,removed,covered)

def Laws.restore_filtered_board(board,removed,covered):
  RowRestoreProof.board(board,removed,covered)

def Laws.restore_actual_clear(fuel,board,enough):
  RowRestoreProof.actual_clear(fuel,board,enough)

# ---- Actual sprite row support ----
def Laws.overlay_full_rows_frame(board,sprite):
  RowSupportProof.overlay_frame(board,sprite)

def Laws.merge_rows_touch_sprite(board,piece,rotation,column,normalized):
  RowSupportProof.supported(board,Game.shape(piece,rotation),column,normalized)

def Laws.merge_full_row_touched(board,piece,rotation,column,row,normalized,full):
  RowSupportProof.touched(board,Game.shape(piece,rotation),column,row,normalized,full)

def Laws.clear_sprite_row_bound(board,piece,rotation,column,normalized):
  RowSupportProof.clear_bound(board,Game.shape(piece,rotation),column,normalized)

# ---- Exact parent recovery ----
def Laws.erase_disjoint_overlay(board,sprite,disjoint):
  ParentRestoreProof.overlay(board,sprite,disjoint)

def Laws.erase_actual_merge(board,piece,rotation,column,live):
  ParentRestoreProof.merge(board,piece,rotation,column,live)

def Laws.restore_parent_after_clear(board,piece,rotation,column,live,normalized):
  ParentRestoreProof.cleared(board,piece,rotation,column,live,normalized)

def Laws.restore_parent_after_play(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted):
  ParentRestoreProof.successful(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted)

# ---- Complete bounded clear-mask enumeration ----
def Laws.submask_enumeration_complete(allowed,mask,included):
  SubmasksProof.complete(allowed,mask,included)

def Laws.submask_enumeration_sound(allowed,mask,member):
  SubmasksProof.sound(allowed,mask,member)

def Laws.submask_enumeration_size(allowed):
  SubmasksProof.size(allowed)

def Laws.actual_clear_mask_enumerated(board,piece,rotation,column,normalized):
  SubmasksProof.actual_complete(board,Game.shape(piece,rotation),column,normalized)

def Laws.actual_clear_mask_candidates_bound(board,piece,rotation,column):
  SubmasksProof.actual_bound(board,Game.shape(piece,rotation),column)

# ---- Complete factored geometric predecessor carrier ----
def Laws.successful_action_in_catalog(board,remaining,piece,rotation,column,next,lines,accepted):
  InverseGridProof.successful_catalog(board,remaining,piece,rotation,column,next,lines,accepted)

def Laws.live_landing_shift_in_grid(board,piece,rotation,column,live):
  InverseGridProof.live_shift(board,piece,rotation,column,live)

def Laws.inverse_mask_grid_bridge(board,piece,rotation,column):
  InverseGridProof.mask_bridge(board,piece,rotation,column)

def Laws.inverse_partition_split(turn, chunks, other_draws, checked):
  InversePartition.split_chunks(turn, chunks, other_draws, checked)

def Laws.inverse_partition_join(turn, chunks, other_draws, checked):
  InversePartition.join_chunks(turn, chunks, other_draws, checked)

def Laws.inverse_incremental_split(draws, replies):
  InversePartition.split_draw_layers(draws, replies)

def Laws.inverse_incremental_join(draws, replies):
  InversePartition.join_draw_layers(draws, replies)

def Laws.inverse_parent_bucket_bound(child,piece,rotation,column,shift):
  InverseGridProof.bucket_bound(child,piece,Policy.AtlasMove{rotation,column},shift)

def Laws.geometric_predecessor_covered(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted):
  InverseGridProof.covered(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted)

# ---- Complete-state inverse carrier and exact replay ----
def Laws.inverse_draw_bag_covered(before,piece,after,drawn):
  InverseStateProof.bag_cover(before,piece,after,drawn)

def Laws.inverse_replay_sound(child,parent,piece,move,checked):
  InverseStateProof.accept_sound(child,parent,piece,move,checked)

def Laws.inverse_replay_complete(child,parent,piece,move,lines,valid,accepted):
  InverseStateProof.accept_complete(child,parent,piece,move,lines,valid,accepted)

def Laws.inverse_state_bucket_bound(child,before,piece,rotation,column,shift):
  InverseStateProof.bucket_bound(child,before,piece,Policy.AtlasMove{rotation,column},shift)

def Laws.inverse_state_predecessor_covered(parent,piece,rotation,column,child,lines,valid,accepted):
  InverseStateProof.covered(parent,piece,rotation,column,child,lines,valid,accepted)

# 12. Boundary-key encoding

def Laws.boundary_key_byte_exact(column):
  BoundaryKeyProof.byte_exact(column)

def Laws.boundary_key_column_order(a,b,c,d,e,f,g,h,i,j,remaining):
  {==}

def Laws.boundary_key_reencode(key):
  BoundaryKeyProof.reencode(key)

def Laws.boundary_key_range(key):
  BoundaryKeyProof.range(key)

def Laws.boundary_key_round_trip(state,exhausted,within):
  BoundaryKeyProof.round_trip(state,exhausted,within)

def Laws.boundary_key_pack_exact(state):
  BoundaryKeyProof.pack_exact(state)

# 13. Finite witnesses and fixed streams

def Laws.five_bag_return_exists():
  (FiveBagSpec.canonical_records(), FiveBagExamples.canonical_return())

def Laws.five_phase_seed_not_controllable():
  FiveBagExamples.trace_family_not_controllable()

def Laws.fixed_order_unbounded_play(reverse, repetitions):
  FiveBagProof.full(reverse, repetitions)

# 14. Bounded low-band renewal experiment

def Laws.return_search_caps():
  ({==}, {==})

def Laws.return_search_at_horizon(fuel, beam, state):
  ReturnSearchProof.horizon(fuel, beam, state, ReturnSearch.low_boundary(state))

def Laws.return_search_direct_catalog_equiv(piece, turn):
  ReturnSearchProof.direct_scan(piece, turn)

def Laws.return_search_duplicate_sound(state, other, move, lines, count, checked):
  ReturnSearchProof.duplicate_sound(state, other, move, lines, count, checked)

def Laws.return_search_replays(tree, state, accepted):
  ReturnSearchProof.replay(tree, state, accepted)

def Laws.return_search_height(tree, state, accepted):
  (ReturnSearchProof.root_height(tree, state, accepted),
   ReturnSearchProof.edge_height(tree, state, accepted))

def Laws.return_search_progress_cap(tree, state, accepted):
  (ReturnSearchProof.progress(tree, state, accepted),
   ReturnSearchProof.limit(tree, state, accepted))

def Laws.return_search_verified_entry(roots, checked):
  ReturnSearchProof.checked_entry(roots, checked)

def Laws.return_search_verified_roots(roots, checked):
  ReturnSearchProof.checked_roots(roots, checked)

def Laws.return_search_verified_low_roots(roots, checked):
  ReturnSearchProof.roots_are_low(roots, ReturnSearch.root_target(roots),
    ReturnSearchProof.checked_roots(roots, checked))

def Laws.return_search_contains_exact(board, boards, checked):
  ReturnSearchProof.contains_sound(board, boards, checked)

def Laws.return_search_verified_choices(roots, checked):
  ReturnSearchProof.checked_choices(roots, checked)

def Laws.return_search_placement_coverage(board, bag, piece, rotation, column, state, lines, valid, played, fits):
  ReturnPlacement.legal_covered(board, bag, piece, rotation, column, state, lines, valid, played, fits)

def Laws.return_search_placement_unique(turn, piece):
  ReturnPlacement.unique(turn, piece)

def Laws.return_search_verified_new_game(pieces, roots, checked):
  ReturnSearchProof.new_game(pieces, roots, checked)

def Laws.return_search_verified_lookup(roots, turn, move, checked, recorded):
  ReturnChoice.choose_member(ReturnSearch.all_choices(roots, []), turn, move,
    ReturnSearchProof.checked_choices(roots, checked), recorded)

def Laws.return_search_entry_choices(tree, prior):
  ReturnChoice.entry_choices(tree, prior)

def Laws.return_rounds_start_equiv(fuel, beam, piece, state):
  ReturnRoundsProof.start_equiv(fuel, beam, piece, state)

def Laws.return_rounds_batch_equiv(steps, beam, lane):
  ReturnRoundsProof.batch_equiv(steps, beam, lane)

def Laws.return_beam_width(room, turn, piece):
  ReturnBeamProof.bounded(room, turn, piece)

def Laws.return_join_short_circuit(o, i, s, z, t, l, j):
  ReturnBeamProof.draw_join(o, i, s, z, t, l, j)

def Laws.return_rounds_parallel_equals_serial(split, steps, beam, root):
  ReturnRoundsProof.batch_serial(split, steps, beam, root)

def Laws.return_fast_height_filter(state):
  ReturnSearchProof.height_filter(state)

def Laws.return_fast_boundary_filter(state):
  ReturnSearchProof.boundary_filter(state)

def Laws.return_skip_dead_draw(fuel, beam, turn, piece, left):
  ReturnSearchProof.skip_dead_draw(fuel, beam, turn, piece, left)

def Laws.return_diagnostic_selection(beam, turn, piece):
  ReturnDiagnosticsProof.direct_selection(beam, turn, piece)

def Laws.return_final_skip_rank(fuel, beam, choices, missing):
  ReturnTerminalProof.skip_rank(fuel, beam, choices, missing)

def Laws.return_final_deficit_sound(turn, rotation, column, next, lines, played, low):
  ReturnDeficitProof.sound(turn, rotation, column, next, lines, played, low)

def Laws.return_final_skip_deficit(fuel, beam, turn, piece, rejected):
  ReturnTerminalProof.skip_deficit(fuel, beam, turn, piece, rejected)

def Laws.return_final_prepare_preserves_answer(fuel, beam, turn, piece, at, stack):
  ReturnTerminalProof.prepare(fuel, beam, turn, piece, at, stack)

def Laws.return_opening_partition(fuel, beam, piece, state):
  ReturnScheduleProof.opening(fuel, beam, piece, state)

def Laws.return_opening_seed(beam, position, job):
  ReturnScheduleProof.seeded(beam, position, job)

def Laws.return_opening_publication(fuel, beam, choices, reports, aligned):
  ReturnScheduleProof.schedule(fuel, beam, choices, reports, aligned)

def Laws.return_goal_beam(left, room, choices):
  (ReturnBeamProof.goal_bound(left, room, choices), ReturnBeamProof.goal_unrestricted(left, choices))

def Laws.return_goal_diag_selection(left, beam, turn, piece):
  ReturnDiagnosticsProof.direct_selection_at(left, beam, turn, piece)

def Laws.return_diag_skip_absent_draw(fuel, beam, state, left, piece, todo, edges, stack, absent):
  ReturnDiagnosticsProof.skips_absent(fuel, beam, state, left, piece, todo, edges, stack, absent)

def Laws.return_diag_keeps_draws(fuel, state, left, piece, todo, edges, stack, turn, present):
  (ReturnDiagnosticsProof.keeps_drawn(fuel, state, left, piece, todo, edges, stack, turn, present),
   ReturnDiagnosticsProof.keeps_zero_draw(state, left, piece, todo, edges, stack))

def Laws.return_fixed_cell_count(board):
  ReturnDeficitProof.fixed_count(board)
