import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnBank.bend as Bank
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnSearch.bend as S

# One remaining O completes two rows. The other six draw branches are absent.
def one_o_return() -> R.ReturnTree:
  R.Respond{
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.empty(), 0}, R.Finish{}},
    S.dummy(), S.dummy(), S.dummy(), S.dummy(), S.dummy(), S.dummy()}

law one_o_return_accepted:
  {S.accept(one_o_return(), G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 1}) == True{} : Bool}
def one_o_return_accepted():
  {==}

# Synthetic shapes isolate the verifier's structural depth check from replay.
def depth_fixture(depth: Nat) -> R.ReturnTree:
  match depth:
    case 0n: R.Finish{}
    case 1n+more: R.Respond{R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.init(), depth_fixture(more)},
      S.dummy(), S.dummy(), S.dummy(), S.dummy(), S.dummy(), S.dummy()}

law verifies_exact_five_bag_depth:
  {Dag.bounded(depth_fixture(35n), S.placement_cap()) == True{} : Bool} &
  {Dag.bounded(depth_fixture(36n), S.placement_cap()) == False{} : Bool}
def verifies_exact_five_bag_depth():
  ({==}, {==})

# The return board is empty after the O clears two rows. Full-bag empty is
# the same board but is the wrong restart state.
law restart_requires_exact_state:
  {Bank.check_row(one_o_return(), R.Atlas{[G.State{G.empty(), 0}]},
    G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 1}) == True{} : Bool} &
  {Bank.check_row(one_o_return(), R.Atlas{[G.init()]},
    G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 1}) == False{} : Bool}
def restart_requires_exact_state():
  ({==}, {==})

# A forged successor for the same hard drop must fail exact replay.
def forged_o_return() -> R.ReturnTree:
  R.Respond{
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0}, R.Finish{}},
    S.dummy(), S.dummy(), S.dummy(), S.dummy(), S.dummy(), S.dummy()}

law forged_o_return_rejected:
  {S.accept(forged_o_return(), G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 1}) == False{} : Bool}
def forged_o_return_rejected():
  {==}

# A successful return program rooted at height two is outside the target set.
law tall_return_root_rejected:
  {S.check_roots([
    S.RootWitness{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, one_o_return()}],
    R.Atlas{[G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 0}]}) == False{} : Bool}
def tall_return_root_rejected():
  {==}

# The empty target at time zero is not a return program.
law empty_cannot_finish_immediately:
  {S.accept(R.Finish{}, G.State{G.empty(), 0}) == False{} : Bool}
def empty_cannot_finish_immediately():
  {==}

# A checked leaf cannot evade the global six-row cap.
law tall_root_rejected:
  {S.accept(R.Finish{}, G.State{G.Board{64, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0}) == False{} : Bool}
def tall_root_rejected():
  {==}

# The actual initial full bag is not itself an exhausted-bag return boundary.
law initial_is_not_return_boundary:
  {S.low_boundary(G.init()) == False{} : Bool}
def initial_is_not_return_boundary():
  {==}

# Duplicate visible turns with different placements cannot form one policy.
law inconsistent_choices_rejected:
  {S.consistent([
    S.Choice{G.Turn{G.empty(), 126, G.O{}}, P.AtlasMove{G.R0{}, 0n}},
    S.Choice{G.Turn{G.empty(), 126, G.O{}}, P.AtlasMove{G.R0{}, 1n}}]) == False{} : Bool}
def inconsistent_choices_rejected():
  {==}

# Exhausting the structural budget reports UNKNOWN, never a closed family.
law zero_work_unknown:
  {S.verified(S.start(0n)) == False{} : Bool}
def zero_work_unknown():
  {==}

# The O piece has nine distinct hard-drop successors on an empty board.
law empty_o_deduplicated:
  {List.length(&2, S.Placement, S.unique_placements(G.Turn{G.empty(), 126, G.O{}}, G.O{})) == 9n : Nat} &
  {S.distinct(S.unique_placements(G.Turn{G.empty(), 126, G.O{}}, G.O{})) == True{} : Bool}
def empty_o_deduplicated():
  ({==}, {==})

# The hole-free opening T sits flat on the floor and wins the width-one beam.
law beam_prefers_hole_free_t:
  {S.search_placements(1n, G.Turn{G.empty(), 111, G.T{}}, G.T{}) ==
    [S.Placement{P.AtlasMove{G.R180{}, 7n}, G.State{G.Board{0, 0, 0, 0, 0, 0, 0, 1, 3, 1}, 111}, 0n}]
    : +List<S.Placement>}
def beam_prefers_hole_free_t():
  {==}

# The beam producer finds the known two-line finish with one O remaining.
law width_one_finds_known_tail:
  {S.solve(8n, 1n, S.Node{G.State{G.Board{0, 0, 3, 3, 3, 3, 3, 3, 3, 3}, 1},
    False{}, S.placement_cap()}) == S.Tree{one_o_return()} : S.Answer}
def width_one_finds_known_tail():
  {==}
