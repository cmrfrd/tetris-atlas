import Base
import ../Tetris/Game.bend as Game
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/Chain.bend as Chain
import ./Chain.bend as Links
import ./ReturnBranches.bend as Branches

# The frontier of the infinite-play theorem. This is the only file that may
# contain holes, and each hole is one open leaf of the tree in OBLIGATIONS.md.
#
#   infinite_play_from_empty
#   └─ mirrored_chain_from_link0        proven, Proofs/Chain.bend
#      ├─ link 0   the empty board hands off into layer 1      proven, Proofs/ChainLink0.bend
#      ├─ later    the layers after layer 1                     open
#      └─ tail     layer 1 and every later layer hand off       open
#                  onto a listed board or the mirror of one
#
# A layer is a set of exhausted-bag boards. A handoff means: from every
# board of the layer, each of the 5,040 orders of the next bag has a reply
# at every reveal, and the board after the seventh piece is in some layer
# or is the left-right mirror image of a board in some layer.
# Layer 0 is the empty board and layer 1 is `Chain.layer1()`.
#
# The game is the standard one. Layers may happen to be low; no statement
# here assumes a height or hole limit.

# Leaf F1. The layers after layer 1.
def later() -> +List<Boards.BoardSet>:
  ?TODO

# Leaf F2. Layer 1 and every later layer hand off onto boards of the whole
# list or their mirror images, under every rotation at every column.
def tail() -> {ML.handoffs(~F.every_move,
  ~Con{Boards.insert(Boards.empty(), Game.empty()), Con{Chain.layer1(), later()}},
  Con{Chain.layer1(), later()}) == True{} : Bool}:
  ?TODO

# Guarantees: the same online strategy survives every finite legal prefix.
# Why it matters: a loss from the actual new game would have a finite prefix.
law infinite_play_from_empty:
  Branches.InfinitePlay()
def infinite_play_from_empty():
  Links.mirrored_chain_from_link0(~later(), tail())
