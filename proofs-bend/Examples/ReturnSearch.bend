import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/ReturnSearch.bend as S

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
