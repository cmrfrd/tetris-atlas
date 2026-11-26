import Base
import ./Equality.bend as E
import ./Game.bend as G
import ./Policy.bend as P

def half_turn_representative(rotation: G.Rotation) -> G.Rotation:
  match rotation:
    case G.R180{}: G.R0{}
    case G.R270{}: G.R90{}
    case _: rotation

def representative_rotation(piece: G.Piece, rotation: G.Rotation) -> G.Rotation:
  match piece:
    case G.O{}: G.R0{}
    case G.I{}: half_turn_representative(rotation)
    case G.S{}: half_turn_representative(rotation)
    case G.Z{}: half_turn_representative(rotation)
    case _: rotation

# Ascending columns followed by an existing suffix; shared by both catalogs.
def columns(count: Nat, +start: Nat, +rotation: G.Rotation, tail: +List<P.AtlasMove>) -> +List<P.AtlasMove>:
  match count:
    case 0n: tail
    case 1n+p: Con{P.AtlasMove{rotation, start}, columns(p, 1n+start, rotation, tail)}

def candidates() -> +List<P.AtlasMove>:
  columns(10n, 0n, G.R0{}, columns(10n, 0n, G.R90{},
    columns(10n, 0n, G.R180{}, columns(10n, 0n, G.R270{}, []))))

def rotations(piece: G.Piece) -> +List<G.Rotation>:
  match piece:
    case G.O{}: [G.R0{}]
    case G.I{}: [G.R0{}, G.R90{}]
    case G.S{}: [G.R0{}, G.R90{}]
    case G.Z{}: [G.R0{}, G.R90{}]
    case _: [G.R0{}, G.R90{}, G.R180{}, G.R270{}]

def starts(shape: G.Shape) -> Nat:
  G.Shape{a,b,c,d,width} = shape
  Nat.sub(11n, width)

def rotation_actions(rotations: +List<G.Rotation>, +piece: G.Piece) -> +List<P.AtlasMove>:
  match rotations:
    case Nil{}: []
    case Con{+rotation, tail}:
      columns(starts(G.shape(piece, rotation)), 0n, rotation, rotation_actions(tail, piece))

# Every in-bounds placement has an equal-shape representative in this list.
def actions(+piece: G.Piece) -> +List<P.AtlasMove>:
  rotation_actions(rotations(piece), piece)

def some_move(moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn) -> Bool:
  match moves:
    case Nil{}: False{}
    case Con{head, tail}: Bool.or(P.good_outcome(nodes, P.play_move(turn, head)), some_move(tail, nodes, turn))

def draw_check(+nodes: +List<G.State>, drawn: Maybe<&2, G.Turn>) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{turn}: some_move(candidates(), nodes, turn)

def cpre(+nodes: +List<G.State>, +state: G.State) -> Bool:
  Bool.and(draw_check(nodes, G.draw(state, G.O{})), Bool.and(draw_check(nodes, G.draw(state, G.I{})), Bool.and(draw_check(nodes, G.draw(state, G.S{})), Bool.and(draw_check(nodes, G.draw(state, G.Z{})), Bool.and(draw_check(nodes, G.draw(state, G.T{})), Bool.and(draw_check(nodes, G.draw(state, G.L{})), Bool.and(draw_check(nodes, G.draw(state, G.J{})), True{})))))))

def HasMove(moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn) -> Data:
  match moves:
    case Nil{}: Empty
    case Con{head, tail}: Either<&2, &2, P.GoodOutcome(nodes, P.play_move(turn, head)), HasMove(tail, nodes, turn)>

def DrawHasMove(+nodes: +List<G.State>, drawn: Maybe<&2, G.Turn>) -> Data:
  match drawn:
    case None{}: Unit
    case Some{turn}: HasMove(candidates(), nodes, turn)

def Meaning(+nodes: +List<G.State>, +state: G.State) -> Type:
  DrawHasMove(nodes, G.draw(state, G.O{})) &
  DrawHasMove(nodes, G.draw(state, G.I{})) &
  DrawHasMove(nodes, G.draw(state, G.S{})) &
  DrawHasMove(nodes, G.draw(state, G.Z{})) &
  DrawHasMove(nodes, G.draw(state, G.T{})) &
  DrawHasMove(nodes, G.draw(state, G.L{})) &
  DrawHasMove(nodes, G.draw(state, G.J{}))

def ActionMember(+move: P.AtlasMove, moves: +List<P.AtlasMove>) -> Data:
  E.Member(P.AtlasMove, move, moves)

# The first successful placement into the same candidate set. The fallback is
# invalid; the controlled-predecessor proof rules it out on admitted draws.
def first_in_set(moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn) -> P.AtlasMove:
  match moves:
    case Nil{}: P.AtlasMove{G.R0{}, 10n}
    case Con{+move, rest}:
      P.choose_if(move, unit => first_in_set(rest, nodes, turn), P.good_outcome(nodes, P.play_move(turn, move)))

def choose_in_set(nodes: +List<G.State>, turn: G.Turn) -> P.AtlasMove:
  first_in_set(candidates(), nodes, turn)

def check_nodes(todo: +List<G.State>, +nodes: +List<G.State>) -> Bool:
  match todo:
    case Nil{}: True{}
    case Con{+head, rest}:
      Bool.and(Bool.and(P.node_valid(head), cpre(nodes, head)), check_nodes(rest, nodes))

def closed(+nodes: +List<G.State>) -> Bool:
  check_nodes(nodes, nodes)
