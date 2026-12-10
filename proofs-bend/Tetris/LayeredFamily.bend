import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./BoardSet.bend as Boards
import ./BoundaryFamily.bend as F

# A family of bag-boundary boards split into layers. Each layer is a board
# set; a board is in the family when some layer holds it. A handoff says
# that every board of one layer wins one whole bag and lands where a given
# test accepts. The family is closed when every layer hands off into the
# family, which Proofs/LayeredFamily.bend reduces to one handoff per layer.
#
#   layer 0 ──handoff──> layer 1 ──handoff──> ... ──handoff──> any layer
#
# A link's landing test is a template argument of F.closed, so it must be
# closed at compile time: it may name a template parameter or a top-level
# def, but not a layer taken from a list at run time. A per-link target
# such as `board => Boards.has(next, board)` is therefore stated for fixed
# layers (see `two_layer_family_plays_forever`), and the list form below
# hands every layer off into the whole family.

# Some layer holds the board.
def any_has(layers: +List<Boards.BoardSet>, +board: G.Board) -> Bool:
  match layers:
    case Nil{}: False{}
    case Con{layer, rest}: F.either(Boards.has(layer, board), unit => any_has(rest, board))

def join(xs: +List<G.Board>, ys: +List<G.Board>) -> +List<G.Board>:
  match xs:
    case Nil{}: ys
    case Con{head, tail}: Con{head, join(tail, ys)}

# The boards of every layer, first layer first.
def all_boards(layers: +List<Boards.BoardSet>) -> +List<G.Board>:
  match layers:
    case Nil{}: []
    case Con{layer, rest}: join(Boards.boards(layer), all_boards(rest))

# Every board of `from` wins one whole bag and lands where `into` accepts.
def handoff(~cands: G.Turn -> +List<P.AtlasMove>, ~into: G.Board -> Bool, from: Boards.BoardSet) -> Bool:
  F.closed(~cands, ~into, Boards.boards(from))

# Every layer of `layers` hands off into some layer of `all`.
def handoffs(~cands: G.Turn -> +List<P.AtlasMove>, ~all: +List<Boards.BoardSet>,
  layers: +List<Boards.BoardSet>) -> Bool:
  match layers:
    case Nil{}: True{}
    case Con{layer, rest}:
      Bool.and(handoff(~cands, ~(board => any_has(all, board)), layer), handoffs(~cands, ~all, rest))
