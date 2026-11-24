import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/History.bend as H
import ../Tetris/Potential.bend as P
import ../Tetris/ReturnBudget.bend as B
import ./Potential.bend as Definition
import ./PotentialHistory.bend as History
import ./PotentialPruning.bend as Pruning
import ./PotentialCount.bend as Count
import ./Arithmetic.bend as A

def exact(+board: G.Board, +depth: Nat, +cap: Nat) ->
  {B.prunable(board,depth,cap) == Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),P.value_spec(board)) : Bool}:
  Equal.cong(Nat,Bool,value => Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),value),P.value(board),P.value_spec(board),Definition.exact(board))

def zero(+board: G.Board, +depth: Nat) ->
  {B.prunable(board,depth,0n) == P.prunable(board,depth) : Bool}:
  {==}

def never_pruned(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State, +depth: Nat, +cap: Nat,
  valid: R.BoardValid(R.state_board(start)), history: H.GameHistory(records,start,end),
  terminal: {Nat.is_le(P.value(R.state_board(end)),cap) == True{} : Bool},
  within: {Nat.is_le(H.plays(records),depth) == True{} : Bool}) ->
  {B.prunable(R.state_board(start),depth,cap) == False{} : Bool}:
  Pruning.reverse_lt_false(P.value(R.state_board(start)),Nat.add(cap,Nat.mul(depth,4n)),
    A.le_trans(P.value(R.state_board(start)),Nat.add(P.value(R.state_board(end)),Nat.mul(H.plays(records),4n)),Nat.add(cap,Nat.mul(depth,4n)),
      History.bounded(records,start,end,valid,history),
      Count.add_both(P.value(R.state_board(end)),cap,Nat.mul(H.plays(records),4n),Nat.mul(depth,4n),
        terminal,Pruning.multiply(H.plays(records),depth,4n,within))))
