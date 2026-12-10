import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Mirror.bend as M
import ./BoardSet.bend as Boards
import ./BoundaryFamily.bend as F
import ./LayeredFamily.bend as L

# A layered family that lists one board of each left-right mirror pair.
# The family is every listed board together with its mirror image, so a
# handoff may land on a listed board or on the mirror of one. The mirror
# images need no check of their own: Proofs/MirrorLayers.bend shows that a
# board wins a bag exactly as its mirror does, with mirrored moves.
#
#   listed boards  ──handoff──> listed boards or their mirrors
#   mirror images  ──(mirror of the same handoff)──> the same family

# Some layer holds the board, or some layer holds its mirror image.
def either_side(+layers: +List<Boards.BoardSet>, +board: G.Board) -> Bool:
  F.either(L.any_has(layers, board), unit => L.any_has(layers, M.board(board)))

# Mirror image of every board, in order.
def mirror_boards(boards: +List<G.Board>) -> +List<G.Board>:
  match boards:
    case Nil{}: []
    case Con{board, rest}: Con{M.board(board), mirror_boards(rest)}

# The boards of every layer, followed by their mirror images.
def all_boards(+layers: +List<Boards.BoardSet>) -> +List<G.Board>:
  L.join(L.all_boards(layers), mirror_boards(L.all_boards(layers)))

# Every layer of `layers` hands off, in one bag, to a board that some layer
# of `all` holds, or whose mirror image some layer of `all` holds.
def handoffs(~cands: G.Turn -> +List<P.AtlasMove>, ~all: +List<Boards.BoardSet>,
  layers: +List<Boards.BoardSet>) -> Bool:
  match layers:
    case Nil{}: True{}
    case Con{layer, rest}:
      Bool.and(L.handoff(~cands, ~(board => either_side(all, board)), layer), handoffs(~cands, ~all, rest))
