import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Safety.bend as S

# 19. Choice across horizons

# Guarantees: every finite horizon passes inside a checked closed family.
# Why it matters: a certified closed successor supplies a positive witness at every depth.
law safety_closed_horizon:
  for +nodes: +List<G.State>
  for +state: G.State
  for +depth: Nat
  for +closed: {C.closed(nodes) == True{} : Bool}
  for member: {P.member(state, nodes) == True{} : Bool}
  {S.survives(~Unit, ~(unit => P.node_valid), depth, Unit{}, state) == True{} : Bool}

# Guarantees: a placement into a checked closed family passes every finite horizon.
# Why it matters: such a placement is optimal for universal survival without comparing rivals.
law safety_closed_move:
  for +nodes: +List<G.State>
  for +turn: G.Turn
  for +move: P.AtlasMove
  for +depth: Nat
  for closed: {C.closed(nodes) == True{} : Bool}
  for arrives: P.GoodOutcome(nodes, P.play_move(turn, move))
  {S.move_survives(~Unit, ~(unit => P.node_valid), depth, Unit{}, turn, move) == True{} : Bool}
