import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S

# 19. Choice across horizons

# Guarantees: if a move's certified lower horizon matches or exceeds any rival's upper horizon, it survives every horizon the rival survives.
law safety_dominates:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +context: D
  for +better: G.State
  for +worse: G.State
  for +lower: Nat
  for +upper: Nat
  for +depth: Nat
  for ordered: {Nat.is_le(upper, lower) == True{} : Bool}
  for reaches: {S.survives(~D, ~admit, lower, context, better) == True{} : Bool}
  for cutoff: {S.survives(~D, ~admit, 1n+upper, context, worse) == False{} : Bool}
  for rival: {S.survives(~D, ~admit, depth, context, worse) == True{} : Bool}
  {S.survives(~D, ~admit, depth, context, better) == True{} : Bool}

# Guarantees: failure against a rival's first unproved horizon is enough to certify the chosen move against that rival at every horizon.
law safety_move_optimal_against:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +context: D
  for +turn: G.Turn
  for +chosen: P.AtlasMove
  for +rival: P.AtlasMove
  for +lower: Nat
  for +depth: Nat
  for reaches: {S.move_survives(~D, ~admit, lower, context, turn, chosen) == True{} : Bool}
  for cutoff: {S.move_survives(~D, ~admit, 1n+lower, context, turn, rival) == False{} : Bool}
  for available: {S.move_survives(~D, ~admit, depth, context, turn, rival) == True{} : Bool}
  {S.move_survives(~D, ~admit, depth, context, turn, chosen) == True{} : Bool}

# Guarantees: accepting the placement certificate proves optimality against every member of the supplied action catalog.
# Why it matters: the checker only tests one lower horizon and one cut across the alternatives.
law safety_verified_best:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +context: D
  for +turn: G.Turn
  for +chosen: P.AtlasMove
  for +rival: P.AtlasMove
  for +moves: +List<P.AtlasMove>
  for +future: Nat
  for +depth: Nat
  for checked: {S.verify_best(~D, ~admit, future, context, turn, chosen, moves) == True{} : Bool}
  for member: C.ActionMember(rival, moves)
  for available: {S.move_survives(~D, ~admit, depth, context, turn, rival) == True{} : Bool}
  {S.move_survives(~D, ~admit, depth, context, turn, chosen) == True{} : Bool}

# Guarantees: under canonical admission, the short-circuit evaluator agrees with the full-catalog game at every depth.
# Why it matters: the reduction preserves the exact horizon and not just the outcomes of individual moves.
law safety_exact:
  for +depth: Nat
  for +state: G.State
  {S.survives(~Unit, ~(unit => P.node_valid), depth, Unit{}, state) == T.survives(depth, state) : Bool}

# Guarantees: a turn certificate covers even the full-catalog rival moves omitted by the reduced search.
law safety_verified_turn:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +context: D
  for +board: G.Board
  for +bag: U32
  for +piece: G.Piece
  for +chosen: P.AtlasMove
  for +rival: P.AtlasMove
  for +future: Nat
  for +depth: Nat
  for checked: {S.verify_turn(~D, ~admit, future, context, G.Turn{board, bag, piece}, chosen) == True{} : Bool}
  for available: {S.move_survives(~D, ~admit, depth, context, G.Turn{board, bag, piece}, rival) == True{} : Bool}
  {S.move_survives(~D, ~admit, depth, context, G.Turn{board, bag, piece}, chosen) == True{} : Bool}
