import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Potential.bend as P
import ../Tetris/Solid.bend as S
import ../Tetris/History.bend as H

def before() -> G.State:
  G.State{G.Board{2,7,3,3,3,3,1,1,1,1},127}

def after() -> G.State:
  G.State{G.Board{0,3,1,1,1,1,1,1,1,1},125}

# Guarantees: From this valid nonempty board, one actual I drop clears a line, reaches solid columns, decreases potential exactly four and is not pruned at depth one.
# Why it matters: The factor four and strict cutoff are attained by legal engine execution; no reachability from init or guarantee of receiving I is asserted.
law tight_one_step:
  R.BoardValid(R.state_board(before())) &
  H.GameHistory([H.PlayRecord{G.I{},G.R0{},6n,after(),1n}],before(),after()) &
  {P.value(R.state_board(before())) == 4n : Nat} &
  {P.value(R.state_board(after())) == 0n : Nat} &
  {S.columns(R.state_board(after())) == True{} : Bool} &
  {P.prunable(R.state_board(before()),1n) == False{} : Bool}

def tight_one_step():
  (({==},{==}),({==},{==}),{==},{==},{==},{==})
