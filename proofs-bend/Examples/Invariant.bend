import Base
import ../Tetris/Game.bend as Game
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Invariant.bend as Inv
import ../Proofs/FamilyReturn.bend as Return
import ../Proofs/FamilyEntry.bend as Entry
import ../Proofs/ReturnBranches.bend as Branches

# The failed-start case is already a failed boundary. In the winning
# case, reuse the same-draw proof for a full and an exhausted bag.
def decide(~inv: Game.Board -> Bool, start: {inv(Game.empty()) == True{} : Bool}, bit: Bool,
  result: {F.wins(~F.every_move, ~inv, 7n, Game.State{Game.empty(), 0}) == bit : Bool}) ->
  Or(Branches.InfinitePlay(), Return.FailedReturn(~inv)):
  match bit:
    case False{}: Inr{(Game.empty(), start, result)}
    case True{}: Return.infinite_play_or_failed_return(~inv, Entry.entry_from_boundary(~F.every_move, ~inv, result))

# Use the step exactly once, at a board witnessing a failed return.
# The proof of entry in the winning case needs no second copy.

# Guarantees: any Boolean board test that holds at the empty board and that every-rotation-every-column play preserves over one whole bag yields infinite play from the new game.
# Why it matters: a single use of the step hypothesis suffices even for all rotations and columns.
law invariant_every_move_plays_forever:
  for ~inv: Game.Board -> Bool
  for step: Inv.Step(~F.every_move, ~inv)
  for start: {inv(Game.empty()) == True{} : Bool}
  Branches.InfinitePlay()
def invariant_every_move_plays_forever(inv, step, start):
  Return.exclude(~inv, decide(~inv, start, F.wins(~F.every_move, ~inv, 7n, Game.State{Game.empty(), 0}), {==}),
    bad => Return.reject(~inv, step, bad))
