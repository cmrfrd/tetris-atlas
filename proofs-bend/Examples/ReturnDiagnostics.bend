import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnSchedule.bend as Q
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnDiagnostics.bend as D
import ./ReturnSearch.bend as Fixtures

def next_step(pair: D.Machine & D.Observation, onward: D.Machine -> Maybe<&2, S.Answer>) -> Maybe<&2, S.Answer>:
  (machine, event) = pair
  onward(machine)

def finish_steps(steps: Nat, +beam: Nat, machine: D.Machine) -> Maybe<&2, S.Answer>:
  match steps machine:
    case 0n _: D.result(machine)
    case 1n+more D.Finished{answer}: Some{answer}
    case 1n+more _:
      next_step(D.step(beam, machine), later => finish_steps(more, beam, later))

def tail_state() -> G.State:
  G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 1}

def tail_machine(fuel: Nat) -> D.Machine:
  D.Eval{fuel, S.Node{tail_state(), False{}, S.placement_cap()},
    D.state_pos(tail_state(), S.placement_cap()), False{}, []}

# A positive fixture compares the whole witness tree, including dummy draws.
law diagnostics_preserves_tail_tree:
  {finish_steps(64n, 1n, tail_machine(8n)) == Some{S.Tree{Fixtures.one_o_return()}} : Maybe<&2, S.Answer>}
def diagnostics_preserves_tail_tree():
  {==}

# A low boundary closes the episode even with more bags in the budget.
def low_board() -> G.State:
  G.State{G.Board{1,1,0,0,0,0,0,0,0,0}, 0}

def reached_boundary(+left: Nat) -> D.Machine:
  D.Eval{2n, S.Node{low_board(), True{}, left}, D.state_pos(low_board(), left), False{}, []}

law diagnostics_stops_at_reached_boundary:
  for left: Nat
  {finish_steps(3n, 4n, reached_boundary(left)) == Some{S.Tree{R.Finish{}}} : Maybe<&2, S.Answer>}
def diagnostics_stops_at_reached_boundary(left):
  {==}

law diagnostics_cutoff_at_fifth_bag:
  {finish_steps(3n, 4n, D.Eval{2n, S.Node{G.State{G.Board{3,0,0,0,0,0,0,0,0,0}, 0}, True{}, 0n},
    D.Pos{0n, 0}, False{}, []}) == Some{S.Missing{}} : Maybe<&2, S.Answer>} &
  {D.bag_number(0n) == 5n : Nat}
def diagnostics_cutoff_at_fifth_bag():
  ({==}, {==})

def last_o(board: G.Board) -> D.Machine:
  D.Eval{8n, S.Drawn{G.O{}, Some{G.Turn{board, 0, G.O{}}}, 1n}, D.Pos{1n, 1}, False{}, []}

def reason_of(pair: D.Machine & D.Observation) -> D.Observation:
  (machine, observation) = pair
  observation

law diagnostics_final_cell_cut:
  {reason_of(D.step(4n, last_o(G.Board{63, 63, 0, 0, 0, 0, 0, 0, 0, 0}))) ==
    D.At{D.Pos{1n, 0}, D.RowDeficit{}} : D.Observation}
def diagnostics_final_cell_cut():
  {==}

law diagnostics_final_equality_cut:
  {reason_of(D.step(4n, last_o(G.Board{3, 3, 3, 0, 0, 0, 0, 0, 0, 0}))) ==
    D.At{D.Pos{1n, 0}, D.RowDeficit{}} : D.Observation}
def diagnostics_final_equality_cut():
  {==}

def shortcut_reason(observation: D.Observation) -> Bool:
  match observation:
    case D.At{pos, D.RankSkipped{}}: True{}
    case D.Generated{generated, in_band, distinct, retained, sample, D.RankSkipped{}}: True{}
    case _: False{}

law diagnostics_final_no_target_skips_rank:
  {shortcut_reason(reason_of(D.step(4n, last_o(G.empty())))) == True{} : Bool}
def diagnostics_final_no_target_skips_rank():
  {==}

law diagnostics_final_winning_move_preserved:
  {finish_steps(8n, 4n, last_o(G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3})) ==
    Some{S.Edge{R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.empty(), 0}, R.Finish{}}}} : Maybe<&2, S.Answer>}
def diagnostics_final_winning_move_preserved():
  {==}

def opening_miss() -> S.Placement:
  S.Placement{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{3, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0}, 0n}

def opening_return() -> S.Placement:
  S.Placement{P.AtlasMove{G.R0{}, 1n}, low_board(), 0n}

def opening_edge() -> S.Answer:
  S.Edge{R.ReturnEdge{P.AtlasMove{G.R0{}, 1n}, low_board(), R.Finish{}}}

law diagnostics_opening_fuel_partition:
  {Q.jobs(5n, [opening_miss(), opening_return()]) ==
    [Q.Job{5n, opening_miss()}, Q.Job{3n, opening_return()}] : +List<Q.Job>}
def diagnostics_opening_fuel_partition():
  {==}

law diagnostics_later_witness_waits:
  {Q.ordered([None{}, Some{opening_edge()}]) == None{} : Maybe<&2, S.Answer>}
def diagnostics_later_witness_waits():
  {==}

def finish_job(job: Q.Job) -> Maybe<&2, S.Answer>:
  finish_steps(32n, 4n, Q.seed(D.Pos{S.placement_cap(), 126}, job))

law diagnostics_opening_job_join:
  {Q.ordered([finish_job(Q.Job{5n, opening_miss()}), finish_job(Q.Job{3n, opening_return()})]) ==
    Some{opening_edge()} : Maybe<&2, S.Answer>}
def diagnostics_opening_job_join():
  {==}

law diagnostics_four_opening_slices:
  {(Q.primary(4n), Q.secondary(4n)) == (16384n, 5461n) : Nat & Nat}
def diagnostics_four_opening_slices():
  {==}

law diagnostics_preserves_fuel_failure:
  {finish_steps(64n, 1n, tail_machine(1n)) == Some{S.Missing{}} : Maybe<&2, S.Answer>}
def diagnostics_preserves_fuel_failure():
  {==}

def completion_counts(lane: D.Lane) -> Nat & Nat:
  D.Lane{machine, D.Metrics{D.Counts{visited, expanded, tried, deepest, boundaries, returns, completed},
    funnel, histogram, sample}} = lane
  (returns, completed)

law diagnostics_counts_completed_placement:
  {completion_counts(D.advance(64n, 1n, D.fresh(tail_machine(8n)))) == (1n, 1n) : Nat & Nat}
def diagnostics_counts_completed_placement():
  {==}

law diagnostics_fuel_cut_counts_no_completion:
  {completion_counts(D.advance(64n, 1n, D.fresh(tail_machine(1n)))) == (0n, 0n) : Nat & Nat}
def diagnostics_fuel_cut_counts_no_completion():
  {==}

def tail_probe(draw: Maybe<&2, G.Turn>) -> Maybe<&2, Nat>:
  match draw:
    case None{}: None{}
    case Some{turn}: D.wider(D.Sample{4n, turn, G.O{}, 1n})

law diagnostics_wider_rank:
  {tail_probe(G.draw(tail_state(), G.O{})) == Some{1n} : Maybe<&2, Nat>}
def diagnostics_wider_rank():
  {==}
