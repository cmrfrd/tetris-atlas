import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as State
import ../Proofs/FirstLossSkyline.bend as Sky

# The floor has one missing cell at the right wall in both boards. In the
# second board the left column also lacks its floor cell, hidden below row 1.
def floor_board(left: U32) -> G.Board:
  G.Board{left,1,1,1,1,1,1,1,1,0}

def vertical_i(left: U32) -> G.Outcome:
  G.play(G.Turn{floor_board(left),0,G.I{}},G.R90{},9n)

# Guarantees: board validity and the whole skyline do not determine the
# successor skyline. The same fitting I at the same wall clears one floor or
# none. These are valid boards; this law makes no reachability assumption.
law skyline_floor_clear_witness:
  State.BoardValid(floor_board(3)) & State.BoardValid(floor_board(2)) &
  {Sky.skyline(floor_board(3)) == Sky.skyline(floor_board(2)) : +List<Nat>} &
  {vertical_i(3) == G.Played{G.State{G.Board{1,0,0,0,0,0,0,0,0,7},0},1n} : G.Outcome} &
  {vertical_i(2) == G.Played{G.State{G.Board{2,1,1,1,1,1,1,1,1,15},0},0n} : G.Outcome}
def skyline_floor_clear_witness():
  (({==},{==}),({==},{==}),{==},{==},{==})

# Matching clear masks still do not suffice. The landing completes row 1 in
# both boards; removing its leftmost top cell exposes different buried cells.
def cap_board(left: U32) -> G.Board:
  G.Board{left,2,2,2,2,2,2,2,2,0}

def cap_i(left: U32) -> G.Outcome:
  G.play(G.Turn{cap_board(left),0,G.I{}},G.R90{},9n)

# Guarantees: even identical full-row masks and identical positive clear
# counts can expose different column heights after a single legal move.
law skyline_same_clear_mask_witness:
  State.BoardValid(cap_board(3)) & State.BoardValid(cap_board(2)) &
  {Sky.skyline(cap_board(3)) == Sky.skyline(cap_board(2)) : +List<Nat>} &
  {G.full_rows(G.merge(cap_board(3),G.shape(G.I{},G.R90{}),9n)) == 2 : U32} &
  {G.full_rows(G.merge(cap_board(2),G.shape(G.I{},G.R90{}),9n)) == 2 : U32} &
  {cap_i(3) == G.Played{G.State{G.Board{1,0,0,0,0,0,0,0,0,7},0},1n} : G.Outcome} &
  {cap_i(2) == G.Played{G.State{G.Board{0,0,0,0,0,0,0,0,0,7},0},1n} : G.Outcome}
def skyline_same_clear_mask_witness():
  (({==},{==}),({==},{==}),{==},{==},{==},{==},{==})
