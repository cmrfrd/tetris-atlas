import Base
import ../Tetris/Game.bend as Game
import ../Tetris/State.bend as State
import ../Tetris/Cells.bend as Cells
import ../Tetris/Placement.bend as Placement
import ../Tetris/Equality.bend as EqualitySpec
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnDag.bend as ReturnDag
import ../Tetris/ReturnBank.bend as ReturnBank
import ../Tetris/ReturnSearch.bend as ReturnSearch
import ../Tetris/ReturnSchedule.bend as ReturnSchedule
import ../Tetris/ReturnDeficit.bend as ReturnDeficit
import ../Tetris/ReturnRounds.bend as ReturnRounds
import ../Tetris/ReturnDiagnostics.bend as ReturnDiagnostics
import ./ReturnDiagnostics.bend as ReturnDiagnosticsProof
import ./ReturnTerminal.bend as ReturnTerminalProof
import ./ReturnSchedule.bend as ReturnScheduleProof
import ./ReturnRounds.bend as ReturnRoundsProof
import ./ReturnChoice.bend as ReturnChoice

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
