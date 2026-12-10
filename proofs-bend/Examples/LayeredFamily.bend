import Base
import ../Tetris/Game.bend as Game
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Proofs/LayeredFamily.bend as Layered
import ../Proofs/ReturnBranches.bend as Branches

# The layered reductions with every rotation at every column as candidates.
# The layers and the handoff equations stay parameters, so these checks
# show that the wiring does not normalise a search on concrete candidates.

# Guarantees: any layer list whose first layer holds the empty board and whose layers each hand off into the whole family, under every-rotation-every-column play, yields infinite play from the new game.
# Why it matters: the frontier can use the layered form with the ready-made candidate list.
law every_move_layers_play_forever:
  for ~first: Boards.BoardSet
  for ~later: +List<Boards.BoardSet>
  for handed: {L.handoffs(~F.every_move, ~Con{Boards.insert(first, Game.empty()), later},
    Con{Boards.insert(first, Game.empty()), later}) == True{} : Bool}
  Branches.InfinitePlay()
def every_move_layers_play_forever(first, later, handed):
  Layered.layered_family_plays_forever(~F.every_move, ~first, ~later, handed)

# Guarantees: a first layer holding the empty board that hands off into a second layer, which hands off into either layer, under every-rotation-every-column play, yields infinite play from the new game.
# Why it matters: the two links are separate premises with concrete candidates.
law every_move_two_layers_play_forever:
  for ~first: Boards.BoardSet
  for ~second: Boards.BoardSet
  for step: {L.handoff(~F.every_move, ~(board => Boards.has(second, board)), Boards.insert(first, Game.empty())) == True{} : Bool}
  for fold: {L.handoff(~F.every_move, ~(board => L.any_has([Boards.insert(first, Game.empty()), second], board)), second) == True{} : Bool}
  Branches.InfinitePlay()
def every_move_two_layers_play_forever(first, second, step, fold):
  Layered.two_layer_family_plays_forever(~F.every_move, ~first, ~second, step, fold)
