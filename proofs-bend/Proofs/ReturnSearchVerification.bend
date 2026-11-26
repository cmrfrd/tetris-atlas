import Base
import ./ReturnSearchLaws.bend as Laws
import ./ReturnSearch.bend as ReturnSearchProof
import ./ReturnPlacement.bend as ReturnPlacement
import ../Tetris/ReturnSearch.bend as ReturnSearch
import ./ReturnRounds.bend as ReturnRoundsProof
import ./ReturnDiagnostics.bend as ReturnDiagnosticsProof
import ./ReturnDeficit.bend as ReturnDeficitProof
import ./ReturnTerminal.bend as ReturnTerminalProof
import ./ReturnSchedule.bend as ReturnScheduleProof
import ./ReturnBeam.bend as ReturnBeamProof
import ./ReturnChoice.bend as ReturnChoice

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
