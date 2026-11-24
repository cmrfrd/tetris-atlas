import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/History.bend as H
import ../Tetris/Solid.bend as S
import ../Tetris/Potential.bend as P
import ./PotentialHistory.bend as History
import ./PotentialCount.bend as Count
import ./Potential.bend as Definition
import ./Arithmetic.bend as A

def exact(+board: G.Board, +depth: Nat) ->
  {P.prunable(board,depth) == Nat.is_lt(Nat.mul(depth,4n),P.value_spec(board)) : Bool}:
  Equal.cong(Nat,Bool,value => Nat.is_lt(Nat.mul(depth,4n),value),P.value(board),P.value_spec(board),Definition.exact(board))

def multiply(+left: Nat, +right: Nat, +factor: Nat,
  bound: {Nat.is_le(left,right) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(left,factor),Nat.mul(right,factor)) == True{} : Bool}:
  match left right:
    case 0n r: A.zero_le(Nat.mul(r,factor))
    case 1n+p 0n:
      Empty.absurd({Nat.is_le(Nat.mul(1n+p,factor),0n) == True{} : Bool},A.false_true(bound))
    case 1n+p 1n+q:
      Count.add_left(factor,Nat.mul(p,factor),Nat.mul(q,factor),multiply(p,q,factor,bound))

def reverse_lt_false(+left: Nat, +right: Nat, bound: {Nat.is_le(left,right) == True{} : Bool}) ->
  {Nat.is_lt(right,left) == False{} : Bool}:
  match left right:
    case 0n 0n: {==}
    case 0n 1n+q: {==}
    case 1n+p 0n:
      Empty.absurd({Nat.is_lt(0n,1n+p) == False{} : Bool},A.false_true(bound))
    case 1n+p 1n+q: reverse_lt_false(p,q,bound)

def never_pruned(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State, +depth: Nat,
  valid: R.BoardValid(R.state_board(start)), history: H.GameHistory(records,start,end),
  solid: {S.columns(R.state_board(end)) == True{} : Bool},
  within: {Nat.is_le(H.plays(records),depth) == True{} : Bool}) ->
  {P.prunable(R.state_board(start),depth) == False{} : Bool}:
  reverse_lt_false(P.value(R.state_board(start)),Nat.mul(depth,4n),
    A.le_trans(P.value(R.state_board(start)),Nat.mul(H.plays(records),4n),Nat.mul(depth,4n),
      History.solid_bound(records,start,end,valid,history,solid),multiply(H.plays(records),depth,4n,within)))
