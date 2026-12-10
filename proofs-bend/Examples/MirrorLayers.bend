import Base
import ../Tetris/Game.bend as Game
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/MirrorLayers.bend as ML
import ../Proofs/MirrorLayers.bend as Mirrored
import ../Proofs/ReturnBranches.bend as Branches

# The mirrored layered reduction with every rotation at every column as
# candidates. The layers and the handoff equation stay parameters, so this
# check shows that the wiring does not normalise a search on concrete
# candidates.

# Guarantees: any layer list whose first layer holds the empty board and whose layers each hand off, under every-rotation-every-column play, to a board that some layer holds or whose mirror image some layer holds, yields infinite play from the new game.
# Why it matters: the frontier can list one board of each mirror pair with the ready-made candidate list.
law every_move_mirrored_layers_play_forever:
  for ~first: Boards.BoardSet
  for ~later: +List<Boards.BoardSet>
  for handed: {ML.handoffs(~F.every_move, ~Con{Boards.insert(first, Game.empty()), later},
    Con{Boards.insert(first, Game.empty()), later}) == True{} : Bool}
  Branches.InfinitePlay()
def every_move_mirrored_layers_play_forever(first, later, handed):
  Mirrored.mirrored_layers_play_forever(~first, ~later, handed)
