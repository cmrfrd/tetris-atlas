import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as S
import ../Tetris/Potential.bend as P
import ../Tetris/ReturnBudget.bend as B

def start() -> G.State:
  G.State{G.Board{2,7,3,3,1,1,1,1,0,0},2}

def end() -> G.State:
  G.State{G.Board{2,7,3,3,3,3,3,3,0,0},0}

def records() -> +List<H.PlayRecord>:
  [H.PlayRecord{G.I{},G.R0{},4n,end(),0n}]

# Guarantees: A legal I placement from this valid partial-bag start decreases potential from six to two; cap two attains the one-placement budget while cap one prunes.
# Why it matters: The terminal cap and strict comparison are necessary even for an actual successful placement ending with a hole; no cycle, new-game reachability or all-order return is asserted.
law tight_nonzero_endpoint:
  S.BoardValid(S.state_board(start())) &
  H.GameHistory(records(),start(),end()) &
  {P.value(S.state_board(start())) == 6n : Nat} &
  {P.value(S.state_board(end())) == 2n : Nat} &
  {B.prunable(S.state_board(start()),1n,2n) == False{} : Bool} &
  {B.prunable(S.state_board(start()),1n,1n) == True{} : Bool}

def tight_nonzero_endpoint():
  (({==},{==}),({==},{==}),{==},{==},{==},{==})
