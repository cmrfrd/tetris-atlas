import Base
import ../Tetris/Game.bend as G
import ../Tetris/SafetyOrbit.bend as Orbits
import ../Tetris/Equality.bend as Keys
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Reflection.bend as R
import ../Tetris/Safety.bend as S
import ./ActionCoverageLaws.bend as Coverage

# 19. Choice across horizons

# Guarantees: a mirrored successful placement has a reduced-catalog witness to the mirrored complete successor.
# Why it matters: mirrored search can transfer the actual move and line count.
law safety_reflect_reply:
  for +turn: G.Turn
  for +move: P.AtlasMove
  for +next: G.State
  for +lines: Nat
  for played: {P.play_move(turn, move) == G.Played{next, lines} : G.Outcome}
  Coverage.Success(C.actions(R.piece(S.current(turn))), R.turn(turn), R.state(next), lines)

# Guarantees: an exhausted mask and a full mask have equal survival values at every horizon.
# Why it matters: a horizon cache may share a key between these two state encodings if admission agrees there.
law safety_refill_equivalent:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +context: D
  for +board: G.Board
  for +depth: Nat
  for admitted: {admit(context, G.State{board, 0}) == admit(context, G.State{board, 127}) : Bool}
  {S.survives(~D, ~admit, depth, context, G.State{board, 0}) ==
    S.survives(~D, ~admit, depth, context, G.State{board, 127}) : Bool}

def Symmetric(~D: Data, ~admit: D -> G.State -> Bool) -> Type:
  @+context: D -> @+state: G.State -> {admit(context, state) == admit(context, R.state(state)) : Bool}

# Guarantees: exact finite survival is invariant under reflection when the arena admits both reflected states equally.
# Why it matters: reflected boards and bags can share horizon bounds.
law safety_reflection_equivalent:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~symmetric: Symmetric(~D, ~admit)
  for +context: D
  for +state: G.State
  for +depth: Nat
  {S.survives(~D, ~admit, depth, context, state) ==
    S.survives(~D, ~admit, depth, context, R.state(state)) : Bool}

# Guarantees: a replayed complete successor or its reflection can replace a rival at every depth.
# Why it matters: an orbit comparison may prune a placement before horizon expansion.
law safety_orbit_reuse:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~symmetric: Symmetric(~D, ~admit)
  for +context: D
  for +depth: Nat
  for +candidate: G.State
  for +retained: G.State
  for same: {Orbits.same(candidate, retained) == True{} : Bool}
  {S.survives(~D, ~admit, depth, context, candidate) == S.survives(~D, ~admit, depth, context, retained) : Bool}


# Guarantees: each successful orbit lookup names an equal-valued retained afterstate.
# Why it matters: the filter compares complete board-and-bag states when pruning.
law safety_orbit_seen:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for ~symmetric: Symmetric(~D, ~admit)
  for +context: D
  for +depth: Nat
  for +candidate: G.State
  for +states: +List<G.State>
  for hit: {Orbits.seen(candidate, states) == True{} : Bool}
  exs retained: G.State
  Keys.Member(G.State, retained, states) &
    {S.survives(~D, ~admit, depth, context, candidate) == S.survives(~D, ~admit, depth, context, retained) : Bool}
