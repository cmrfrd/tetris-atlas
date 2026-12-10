import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Proofs/FamilyEntry.bend as Entry
import ../Proofs/ReturnBranches.bend as Branches

# The two-obligation reduction in the shape the frontier would use: every
# rotation at every column as candidates, and a family built by inserting
# the empty board into an arbitrary board set `rest`. Only the family and
# its closure remain; entry and covering are derived.

def moves(turn: Game.Turn) -> +List<Policy.AtlasMove>:
  F.every_move(turn)

# Guarantees: any board set that holds the empty board and is closed under every-rotation-every-column play yields infinite play from the new game.
# Why it matters: wiring the frontier this way leaves the family and its closure as the only open leaves.
law frontier_shape_plays_forever:
  for ~rest: Boards.BoardSet
  for closed: {F.closed(~moves, ~(board => Boards.has(Boards.insert(rest, Game.empty()), board)),
    Boards.boards(Boards.insert(rest, Game.empty()))) == True{} : Bool}
  Branches.InfinitePlay()
def frontier_shape_plays_forever(rest, closed):
  Entry.closed_family_plays_forever(~moves, ~rest, closed)
