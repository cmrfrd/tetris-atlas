import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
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
