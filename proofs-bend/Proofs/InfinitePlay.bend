import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ./BoardSet.bend as BoardLaws
import ./BoundaryFamily.bend as Family
import ./ReturnBranches.bend as Branches

# The frontier of the infinite-play theorem. This is the only file that may
# contain holes, and each hole is one open leaf of the tree in OBLIGATIONS.md.
#
#   infinite_play_from_empty
#   └─ boundary_family_plays_forever   proven, Proofs/BoundaryFamily.bend
#      ├─ family   a set of bag-boundary boards            open
#      ├─ closed   every member wins its next bag into it  open
#      ├─ entry    the new game wins its first bag into it open
#      └─ covers   the set test implies list membership    proven, has_sound
#
# The game is the standard one. A family may happen to be low; no statement
# here assumes a height or hole limit.

# Leaf F1. The family of exhausted-bag boards.
def family() -> Boards.BoardSet:
  ?TODO

# Candidate moves tried for a visible turn: every rotation at every column.
def moves(turn: Game.Turn) -> +List<Policy.AtlasMove>:
  F.every_move(turn)

def in_family(board: Game.Board) -> Bool:
  Boards.has(family(), board)

def members() -> +List<Game.Board>:
  Boards.boards(family())

# Leaf F2. From every member, each of the 5,040 orders of the next bag has a
# reply at every reveal, and the board after the seventh piece is a member.
def closed() -> {F.closed(~moves, ~in_family, members()) == True{} : Bool}:
  ?TODO

# Leaf F3. The same from the actual new game.
def entry() -> {F.wins(~moves, ~in_family, 7n, Game.init()) == True{} : Bool}:
  ?TODO

def covers() -> Family.Covers(~in_family, ~members()):
  +board => found => BoardLaws.has_sound(family(), board, found)

# Guarantees: the same online strategy survives every finite legal prefix.
# Why it matters: a loss from the actual new game would have a finite prefix.
law infinite_play_from_empty:
  Branches.InfinitePlay()
def infinite_play_from_empty():
  Family.boundary_family_plays_forever(~moves, ~in_family, ~members(), ~covers(), closed(), entry())
