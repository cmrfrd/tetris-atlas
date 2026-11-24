import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/ReflectionPolicy.bend as R
import ./Policy.bend as Opening

def opening_policy() -> +List<P.AtlasRule>:
  Con{P.AtlasRule{G.Turn{G.empty(), 119, G.Z{}}, P.AtlasMove{G.R0{}, 7n}},
    Con{P.AtlasRule{G.Turn{G.empty(), 63, G.J{}}, P.AtlasMove{G.R0{}, 7n}}, Opening.opening_policy()}}

def opening_representatives() -> +List<G.State>:
  [G.init(),
   G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126},
   G.State{G.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}, 125},
   G.State{G.Board{1, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 123},
   G.State{G.Board{2, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 111},
   G.State{G.Board{1, 1, 3, 0, 0, 0, 0, 0, 0, 0}, 95}]

law reflected_opening_replies_cover_all_draws:
  {R.check_draws(R.pieces(), opening_policy(), opening_representatives(), G.init()) == True{} : Bool}
def reflected_opening_replies_cover_all_draws():
  {==}

law reflected_opening_rejects_missing_orbit:
  {R.check_draws(R.pieces(), opening_policy(), [G.init()], G.init()) == False{} : Bool}
def reflected_opening_rejects_missing_orbit():
  {==}

law reflected_opening_rejects_global_closure:
  {R.closed(opening_policy(), opening_representatives()) == False{} : Bool}
def reflected_opening_rejects_global_closure():
  {==}
