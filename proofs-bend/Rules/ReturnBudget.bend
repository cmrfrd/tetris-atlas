# Pure necessary budget for histories whose terminal potential is bounded.
import Base
import ../Tetris/Game.bend as G
import ./Potential.bend as P

def prunable(board: G.Board, depth: Nat, cap: Nat) -> Bool:
  Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),P.value(board))
