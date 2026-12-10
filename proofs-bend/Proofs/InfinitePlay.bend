import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ./FamilyEntry.bend as Entry
import ./ReturnBranches.bend as Branches

# The frontier of the infinite-play theorem. This is the only file that may
# contain holes, and each hole is one open leaf of the tree in OBLIGATIONS.md.
#
#   infinite_play_from_empty
#   └─ closed_family_plays_forever     proven, Proofs/FamilyEntry.bend
#      ├─ rest     the family's boards besides the empty board   open
#      └─ closed   every member wins its next bag into the family open
#
# The family is `rest` with the empty board inserted. Entry from the new
# game and the covering of the set test are proven inside the law.
#
# The game is the standard one. A family may happen to be low; no statement
# here assumes a height or hole limit.

# Leaf F1. The exhausted-bag boards of the family other than the empty board.
def rest() -> Boards.BoardSet:
  ?TODO

# Candidate moves tried for a visible turn: every rotation at every column.
def moves(turn: Game.Turn) -> +List<Policy.AtlasMove>:
  F.every_move(turn)

# Leaf F2. From every member, each of the 5,040 orders of the next bag has a
# reply at every reveal, and the board after the seventh piece is a member.
# The empty board is a member, so this includes the first bag of a new game.
def closed() -> {F.closed(~moves, ~(board => Boards.has(Boards.insert(rest(), Game.empty()), board)),
  Boards.boards(Boards.insert(rest(), Game.empty()))) == True{} : Bool}:
  ?TODO

# Guarantees: the same online strategy survives every finite legal prefix.
# Why it matters: a loss from the actual new game would have a finite prefix.
law infinite_play_from_empty:
  Branches.InfinitePlay()
def infinite_play_from_empty():
  Entry.closed_family_plays_forever(~moves, ~rest(), closed())
