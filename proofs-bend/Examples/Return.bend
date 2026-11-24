import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ./Policy.bend as Opening

def opening_tree() -> R.ReturnTree:
  R.Respond{
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, R.Finish{}},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}, 125}, R.Finish{}},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{1, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 123}, R.Finish{}},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{2, 3, 1, 0, 0, 0, 0, 0, 0, 0}, 119}, R.Finish{}},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{2, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 111}, R.Finish{}},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{1, 1, 3, 0, 0, 0, 0, 0, 0, 0}, 95}, R.Finish{}},
    R.ReturnEdge{P.AtlasMove{G.R0{}, 0n}, G.State{G.Board{3, 1, 1, 0, 0, 0, 0, 0, 0, 0}, 63}, R.Finish{}}}

law empty_boundary_reached:
  {R.check(R.Finish{}, R.Boundary{0n}, G.State{G.empty(), 0}) == True{} : Bool}
def empty_boundary_reached():
  {==}

law new_game_is_not_exhausted:
  {R.check(R.Finish{}, R.Boundary{0n}, G.init()) == False{} : Bool}
def new_game_is_not_exhausted():
  {==}

law opening_target_reached:
  {R.check(opening_tree(), R.Atlas{Opening.opening_nodes()}, G.init()) == True{} : Bool}
def opening_target_reached():
  {==}

law opening_is_not_a_bag_return:
  {R.check(opening_tree(), R.Boundary{20n}, G.init()) == False{} : Bool}
def opening_is_not_a_bag_return():
  {==}
