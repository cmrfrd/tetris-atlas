import Base
import ../Tetris/Game.bend as Game
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Invariant.bend as Inv
import ../Proofs/Invariant.bend as Invariant
import ../Proofs/ReturnBranches.bend as Branches

# The invariant reduction with concrete candidates: every rotation at every
# column. Only the invariant, its one-bag step and its value at the empty
# board remain; no board list appears.

# Guarantees: any Boolean board test that holds at the empty board and that every-rotation-every-column play preserves over one whole bag yields infinite play from the new game.
# Why it matters: the frontier's candidates instantiate the invariant reduction without evaluating the enumeration of boards behind it.
law invariant_every_move_plays_forever:
  for ~inv: Game.Board -> Bool
  for ~step: Inv.Step(~F.every_move, ~inv)
  for start: {inv(Game.empty()) == True{} : Bool}
  Branches.InfinitePlay()
def invariant_every_move_plays_forever(inv, step, start):
  Invariant.invariant_plays_forever(~F.every_move, ~inv, ~step, start)
