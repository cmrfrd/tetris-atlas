import Base
import ./InversePartition.bend as InversePartition
import ./InverseState.bend as InverseStateProof
import ../Tetris/Policy.bend as Policy
import ./StrategyLaws.bend as Laws
import ../Tetris/Game.bend as Game
import ./ReflectionPolicy.bend as ReflectionPolicy
import ./PolicyShards.bend as PolicyShards
import ./PolicyEntry.bend as PolicyEntry
import ./Equality.bend as EqualityProof
import ./Policy.bend as PolicyProof
import ./Predecessor.bend as PredecessorProof
import ./Return.bend as ReturnProof
import ./ReturnDag.bend as ReturnDagProof
import ./ReturnBank.bend as ReturnBank
import ./ReturnCursor.bend as ReturnCursor
import ./ReturnRowAddress.bend as ReturnRowAddress
import ./ReturnGraphBank.bend as ReturnGraphBank
import ./SharedReturnGraph.bend as SharedReturnGraph
import ./BoundedReturnDag.bend as BoundedReturnDagProof
import ./Potential.bend as PotentialProof
import ./PotentialStep.bend as PotentialStep
import ./PotentialHistory.bend as PotentialHistory
import ./PotentialPruning.bend as PotentialPruning
import ./ReturnBudget.bend as ReturnBudgetProof
import ./RegionalBudget.bend as RegionalBudgetProof
import ./FloorBarrier.bend as FloorBarrierProof
import ./BoundaryKey.bend as BoundaryKeyProof
import ./RowRestore.bend as RowRestoreProof
import ./RowSupport.bend as RowSupportProof
import ./ParentRestore.bend as ParentRestoreProof
import ./Submasks.bend as SubmasksProof
import ./InverseGrid.bend as InverseGridProof
import ../Examples/FiveBag.bend as FiveBagExamples
import ./FiveBag.bend as FiveBagProof
import ../Tetris/FiveBag.bend as FiveBagSpec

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
