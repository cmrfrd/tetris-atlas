import Base
import ../Tetris/Game.bend as G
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

def candidates() -> +List<P.AtlasMove>:
  [P.AtlasMove{G.R0{}, 0n},
   P.AtlasMove{G.R0{}, 1n},
   P.AtlasMove{G.R0{}, 2n},
   P.AtlasMove{G.R0{}, 3n},
   P.AtlasMove{G.R0{}, 4n},
   P.AtlasMove{G.R0{}, 5n},
   P.AtlasMove{G.R0{}, 6n},
   P.AtlasMove{G.R0{}, 7n},
   P.AtlasMove{G.R0{}, 8n},
   P.AtlasMove{G.R0{}, 9n},
   P.AtlasMove{G.R90{}, 0n},
   P.AtlasMove{G.R90{}, 1n},
   P.AtlasMove{G.R90{}, 2n},
   P.AtlasMove{G.R90{}, 3n},
   P.AtlasMove{G.R90{}, 4n},
   P.AtlasMove{G.R90{}, 5n},
   P.AtlasMove{G.R90{}, 6n},
   P.AtlasMove{G.R90{}, 7n},
   P.AtlasMove{G.R90{}, 8n},
   P.AtlasMove{G.R90{}, 9n},
   P.AtlasMove{G.R180{}, 0n},
   P.AtlasMove{G.R180{}, 1n},
   P.AtlasMove{G.R180{}, 2n},
   P.AtlasMove{G.R180{}, 3n},
   P.AtlasMove{G.R180{}, 4n},
   P.AtlasMove{G.R180{}, 5n},
   P.AtlasMove{G.R180{}, 6n},
   P.AtlasMove{G.R180{}, 7n},
   P.AtlasMove{G.R180{}, 8n},
   P.AtlasMove{G.R180{}, 9n},
   P.AtlasMove{G.R270{}, 0n},
   P.AtlasMove{G.R270{}, 1n},
   P.AtlasMove{G.R270{}, 2n},
   P.AtlasMove{G.R270{}, 3n},
   P.AtlasMove{G.R270{}, 4n},
   P.AtlasMove{G.R270{}, 5n},
   P.AtlasMove{G.R270{}, 6n},
   P.AtlasMove{G.R270{}, 7n},
   P.AtlasMove{G.R270{}, 8n},
   P.AtlasMove{G.R270{}, 9n}]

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
  match moves:
    case Nil{}: Empty
    case Con{head, tail}: Either<&2, &2, {move == head : P.AtlasMove}, ActionMember(move, tail)>
