import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Return.bend as R

# Guarantees: Nine solid columns and an empty tenth attain seventy-two cells at height eight and one hundred eighty at height twenty, with no full rows.
# Why it matters: The occupancy premise is inhabited and the nine-per-row coefficient is sharp over its raw-board domain; no history from init is supplied.
law sharp_capacities:
  {C.total(G.Board{255,255,255,255,255,255,255,255,255,0}) == 72n : Nat} &
  {G.full_rows(G.Board{255,255,255,255,255,255,255,255,255,0}) == 0 : U32} &
  {R.board_height(G.Board{255,255,255,255,255,255,255,255,255,0}) == 8n : Nat} &
  {C.total(G.Board{1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,0}) == 180n : Nat} &
  {G.full_rows(G.Board{1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,0}) == 0 : U32} &
  {R.board_height(G.Board{1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,0}) == 20n : Nat}

def sharp_capacities():
  ({==},{==},{==},{==},{==},{==})
