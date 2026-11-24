import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C

def opening_policy() -> +List<P.AtlasRule>:
  [P.AtlasRule{G.Turn{G.empty(), 126, G.O{}}, P.AtlasMove{G.R0{}, 0n}},
   P.AtlasRule{G.Turn{G.empty(), 125, G.I{}}, P.AtlasMove{G.R0{}, 0n}},
   P.AtlasRule{G.Turn{G.empty(), 123, G.S{}}, P.AtlasMove{G.R0{}, 0n}},
   P.AtlasRule{G.Turn{G.empty(), 119, G.Z{}}, P.AtlasMove{G.R0{}, 0n}},
   P.AtlasRule{G.Turn{G.empty(), 111, G.T{}}, P.AtlasMove{G.R0{}, 0n}},
   P.AtlasRule{G.Turn{G.empty(), 95, G.L{}}, P.AtlasMove{G.R0{}, 0n}},
   P.AtlasRule{G.Turn{G.empty(), 63, G.J{}}, P.AtlasMove{G.R0{}, 0n}}]

def opening_nodes() -> +List<G.State>:
  [G.init(),
   G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126},
   G.State{G.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}, 125},
   G.State{G.Board{1, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 123},
   G.State{G.Board{2, 3, 1, 0, 0, 0, 0, 0, 0, 0}, 119},
   G.State{G.Board{2, 3, 2, 0, 0, 0, 0, 0, 0, 0}, 111},
   G.State{G.Board{1, 1, 3, 0, 0, 0, 0, 0, 0, 0}, 95},
   G.State{G.Board{3, 1, 1, 0, 0, 0, 0, 0, 0, 0}, 63}]

law opening_responses:
  {P.predecessor(opening_policy(), opening_nodes(), G.init()) == True{} : Bool}
def opening_responses():
  {==}

law opening_is_not_closed:
  {P.closed_check(opening_policy(), opening_nodes()) == False{} : Bool}
def opening_is_not_closed():
  {==}

law malformed_bag_is_rejected:
  {P.closed_check([], [G.State{G.empty(), 128}]) == False{} : Bool}
def malformed_bag_is_rejected():
  {==}

law empty_certificate_has_no_initial_member:
  {P.member(G.init(), []) == False{} : Bool}
def empty_certificate_has_no_initial_member():
  {==}

law opening_has_online_responses:
  {C.cpre(opening_nodes(), G.init()) == True{} : Bool}
def opening_has_online_responses():
  {==}

law singleton_initial_is_not_closed:
  {C.cpre([G.init()], G.init()) == False{} : Bool}
def singleton_initial_is_not_closed():
  {==}
