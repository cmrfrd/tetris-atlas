import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ./Policy.bend as Policy
import ./Equality.bend as Equality
import ./Arithmetic.bend as A
import ./Bits.bend as Bits

def play_same_shape(+board: G.Board, +bag: U32, +piece: G.Piece, +first: G.Rotation,
  +second: G.Rotation, +column: Nat, shapes: {G.shape(piece, first) == G.shape(piece, second) : G.Shape}) ->
  {G.play(G.Turn{board, bag, piece}, first, column) ==
    G.play(G.Turn{board, bag, piece}, second, column) : G.Outcome}:
  Equal.cong(G.Shape, G.Outcome, shape => G.play_shape(board, bag, shape, column),
    G.shape(piece, first), G.shape(piece, second), shapes)

def representative_shape(+piece: G.Piece, +rotation: G.Rotation) ->
  {G.shape(piece, C.representative_rotation(piece, rotation)) == G.shape(piece, rotation) : G.Shape}:
  match piece rotation:
    case G.O{} _: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} _: {==}
    case G.L{} _: {==}
    case G.J{} _: {==}

def play_representative(+board: G.Board, +bag: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat) ->
  {G.play(G.Turn{board, bag, piece}, C.representative_rotation(piece, rotation), column) ==
    G.play(G.Turn{board, bag, piece}, rotation, column) : G.Outcome}:
  play_same_shape(board, bag, piece, C.representative_rotation(piece, rotation),
    rotation, column, representative_shape(piece, rotation))

def choose(+head: P.AtlasMove, +tail: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn, good: Bool,
  aligned: {P.good_outcome(nodes, P.play_move(turn, head)) == good : Bool},
  checked: {Bool.or(good, C.some_move(tail, nodes, turn)) == True{} : Bool},
  recurse: {C.some_move(tail, nodes, turn) == True{} : Bool} -> C.HasMove(tail, nodes, turn)) ->
  C.HasMove(Con{head, tail}, nodes, turn):
  match good:
    case True{}: Inl{Policy.outcome_sound(nodes, P.play_move(turn, head), aligned)}
    case False{}: Inr{recurse(checked)}

def moves_sound(+moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn,
  checked: {C.some_move(moves, nodes, turn) == True{} : Bool}) -> C.HasMove(moves, nodes, turn):
  match moves:
    case Nil{}: A.false_true(checked)
    case Con{+head, +tail}:
      choose(head, tail, nodes, turn, P.good_outcome(nodes, P.play_move(turn, head)), {==}, checked,
        later => moves_sound(tail, nodes, turn, later))

def moves_complete(+moves: +List<P.AtlasMove>, +nodes: +List<G.State>, +turn: G.Turn, has_move: C.HasMove(moves, nodes, turn)) ->
  {C.some_move(moves, nodes, turn) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, has_move)
    case Con{+head, +tail}:
      match has_move:
        case Inl{good}:
          %Equal.sym(Bool, P.good_outcome(nodes, P.play_move(turn, head)), True{}, Policy.outcome_complete(nodes, P.play_move(turn, head), good)) :
            {Bool.or(_, C.some_move(tail, nodes, turn)) == True{} : Bool}
          {==}
        case Inr{later}:
          %Equal.sym(Bool, C.some_move(tail, nodes, turn), True{}, moves_complete(tail, nodes, turn, later)) :
            {Bool.or(P.good_outcome(nodes, P.play_move(turn, head)), _) == True{} : Bool}
          Bits.or_true(P.good_outcome(nodes, P.play_move(turn, head)))

def draw_sound(+nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>, checked: {C.draw_check(nodes, drawn) == True{} : Bool}) -> C.DrawHasMove(nodes, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: moves_sound(C.candidates(), nodes, turn, checked)

def draw_complete(+nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>, good: C.DrawHasMove(nodes, drawn)) -> {C.draw_check(nodes, drawn) == True{} : Bool}:
  match drawn:
    case None{}: {==}
    case Some{turn}: moves_complete(C.candidates(), nodes, turn, good)

def sound(+nodes: +List<G.State>, +state: G.State, +checked: {C.cpre(nodes, state) == True{} : Bool}) -> C.Meaning(nodes, state):
  +e0 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.O{})), Bool.and(C.draw_check(nodes, G.draw(state, G.I{})), Bool.and(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})))))), checked)
  +r0 = Equality.and_right(C.draw_check(nodes, G.draw(state, G.O{})), Bool.and(C.draw_check(nodes, G.draw(state, G.I{})), Bool.and(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})))))), checked)
  +e1 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.I{})), Bool.and(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}))))), r0)
  +r1 = Equality.and_right(C.draw_check(nodes, G.draw(state, G.I{})), Bool.and(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}))))), r0)
  +e2 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})))), r1)
  +r2 = Equality.and_right(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})))), r1)
  +e3 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}))), r2)
  +r3 = Equality.and_right(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}))), r2)
  +e4 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})), r3)
  +r4 = Equality.and_right(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})), r3)
  +e5 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}), r4)
  +r5 = Equality.and_right(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}), r4)
  +e6 = Equality.and_left(C.draw_check(nodes, G.draw(state, G.J{})), True{}, r5)
  (draw_sound(nodes, G.draw(state, G.O{}), e0), draw_sound(nodes, G.draw(state, G.I{}), e1), draw_sound(nodes, G.draw(state, G.S{}), e2), draw_sound(nodes, G.draw(state, G.Z{}), e3), draw_sound(nodes, G.draw(state, G.T{}), e4), draw_sound(nodes, G.draw(state, G.L{}), e5), draw_sound(nodes, G.draw(state, G.J{}), e6))

def complete(+nodes: +List<G.State>, +state: G.State, meaning: C.Meaning(nodes, state)) -> {C.cpre(nodes, state) == True{} : Bool}:
  match meaning:
    case (a, b, c, d, e, f, g):
      Policy.and_intro(C.draw_check(nodes, G.draw(state, G.O{})), Bool.and(C.draw_check(nodes, G.draw(state, G.I{})), Bool.and(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})))))), draw_complete(nodes, G.draw(state, G.O{}), a), Policy.and_intro(C.draw_check(nodes, G.draw(state, G.I{})), Bool.and(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}))))), draw_complete(nodes, G.draw(state, G.I{}), b), Policy.and_intro(C.draw_check(nodes, G.draw(state, G.S{})), Bool.and(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})))), draw_complete(nodes, G.draw(state, G.S{}), c), Policy.and_intro(C.draw_check(nodes, G.draw(state, G.Z{})), Bool.and(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}))), draw_complete(nodes, G.draw(state, G.Z{}), d), Policy.and_intro(C.draw_check(nodes, G.draw(state, G.T{})), Bool.and(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{})), draw_complete(nodes, G.draw(state, G.T{}), e), Policy.and_intro(C.draw_check(nodes, G.draw(state, G.L{})), Bool.and(C.draw_check(nodes, G.draw(state, G.J{})), True{}), draw_complete(nodes, G.draw(state, G.L{}), f), Policy.and_intro(C.draw_check(nodes, G.draw(state, G.J{})), True{}, draw_complete(nodes, G.draw(state, G.J{}), g), {==})))))))

def catalog_contains(+rotation: G.Rotation, +column: Nat, valid: {Nat.is_le(column, 9n) == True{} : Bool}) ->
  C.ActionMember(P.AtlasMove{rotation, column}, C.candidates()):
  match rotation column:
    case G.R0{} 0n: Inl{{==}}
    case G.R0{} 1n: Inr{Inl{{==}}}
    case G.R0{} 2n: Inr{Inr{Inl{{==}}}}
    case G.R0{} 3n: Inr{Inr{Inr{Inl{{==}}}}}
    case G.R0{} 4n: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case G.R0{} 5n: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case G.R0{} 6n: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}
    case G.R0{} 7n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}
    case G.R0{} 8n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}
    case G.R0{} 9n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}
    case G.R0{} 10n+p: Empty.absurd(C.ActionMember(P.AtlasMove{G.R0{}, 10n+p}, C.candidates()), A.false_true(valid))
    case G.R90{} 0n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}
    case G.R90{} 1n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}
    case G.R90{} 2n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}
    case G.R90{} 3n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}
    case G.R90{} 4n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}
    case G.R90{} 5n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}
    case G.R90{} 6n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}
    case G.R90{} 7n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}
    case G.R90{} 8n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}
    case G.R90{} 9n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}
    case G.R90{} 10n+p: Empty.absurd(C.ActionMember(P.AtlasMove{G.R90{}, 10n+p}, C.candidates()), A.false_true(valid))
    case G.R180{} 0n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 1n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 2n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 3n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 4n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 5n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 6n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 7n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 8n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 9n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R180{} 10n+p: Empty.absurd(C.ActionMember(P.AtlasMove{G.R180{}, 10n+p}, C.candidates()), A.false_true(valid))
    case G.R270{} 0n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 1n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 2n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 3n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 4n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 5n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 6n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 7n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 8n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 9n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}
    case G.R270{} 10n+p: Empty.absurd(C.ActionMember(P.AtlasMove{G.R270{}, 10n+p}, C.candidates()), A.false_true(valid))
