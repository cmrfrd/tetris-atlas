import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ./Policy.bend as Policy
import ./Equality.bend as Equality
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ../Tetris/Placement.bend as Placement
import ../Tetris/Equality.bend as E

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

def columns_tail(+count: Nat, +start: Nat, +rotation: G.Rotation, +tail: +List<P.AtlasMove>,
  +move: P.AtlasMove, member: C.ActionMember(move, tail)) ->
  C.ActionMember(move, C.columns(count, start, rotation, tail)):
  match count:
    case 0n: member
    case 1n+p: Inr{columns_tail(p, 1n+start, rotation, tail, move, member)}

def columns_member(+count: Nat, +offset: Nat, +start: Nat, +rotation: G.Rotation, +tail: +List<P.AtlasMove>,
  within: {Nat.is_lt(offset, count) == True{} : Bool}) ->
  C.ActionMember(P.AtlasMove{rotation, Nat.add(start, offset)}, C.columns(count, start, rotation, tail)):
  match count offset:
    case 0n 0n: Empty.absurd(C.ActionMember(P.AtlasMove{rotation, Nat.add(start, 0n)}, tail), A.false_true(within))
    case 0n 1n+q: Empty.absurd(C.ActionMember(P.AtlasMove{rotation, Nat.add(start, 1n+q)}, tail), A.false_true(within))
    case 1n+p 0n: Inl{Equal.cong(Nat, P.AtlasMove, col => P.AtlasMove{rotation,col}, Nat.add(start,0n), start, A.add_zero(start))}
    case 1n+p 1n+q:
      %Equal.sym(Nat, Nat.add(start,1n+q), 1n+Nat.add(start,q), A.add_succ(start,q)) :
        C.ActionMember(P.AtlasMove{rotation, _}, C.columns(1n+p, start, rotation, tail))
      Inr{columns_member(p, q, 1n+start, rotation, tail, within)}

def le_lt(+column: Nat, +limit: Nat, within: {Nat.is_le(column,limit) == True{} : Bool}) ->
  {Nat.is_lt(column,1n+limit) == True{} : Bool}:
  match column limit:
    case 0n _: {==}
    case 1n+p 0n: Empty.absurd({Nat.is_lt(1n+p,1n) == True{} : Bool}, A.false_true(within))
    case 1n+p 1n+q: le_lt(p,q,within)

def catalog_contains(+rotation: G.Rotation, +column: Nat, valid: {Nat.is_le(column, 9n) == True{} : Bool}) ->
  C.ActionMember(P.AtlasMove{rotation, column}, C.candidates()):
  match rotation:
    case G.R0{}: columns_member(10n, column, 0n, G.R0{}, C.columns(10n, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, []))), le_lt(column,9n,valid))
    case G.R90{}: columns_tail(10n, 0n, G.R0{}, C.columns(10n, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, []))), P.AtlasMove{G.R90{},column}, columns_member(10n, column, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, [])), le_lt(column,9n,valid)))
    case G.R180{}: columns_tail(10n, 0n, G.R0{}, C.columns(10n, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, []))), P.AtlasMove{G.R180{},column}, columns_tail(10n, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, [])), P.AtlasMove{G.R180{},column}, columns_member(10n, column, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, []), le_lt(column,9n,valid))))
    case G.R270{}: columns_tail(10n, 0n, G.R0{}, C.columns(10n, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, []))), P.AtlasMove{G.R270{},column}, columns_tail(10n, 0n, G.R90{}, C.columns(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, [])), P.AtlasMove{G.R270{},column}, columns_tail(10n, 0n, G.R180{}, C.columns(10n, 0n, G.R270{}, []), P.AtlasMove{G.R270{},column}, columns_member(10n, column, 0n, G.R270{}, [], le_lt(column,9n,valid)))))

def rotation_member(+rotations: +List<G.Rotation>, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  member: E.Member(G.Rotation,rotation,rotations), within: {Nat.is_lt(column,C.starts(G.shape(piece,rotation))) == True{} : Bool}) ->
  C.ActionMember(P.AtlasMove{rotation,column},C.rotation_actions(rotations,piece)):
  match rotations:
    case Nil{}: Empty.absurd(C.ActionMember(P.AtlasMove{rotation,column},[]),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}:
          %same : C.ActionMember(P.AtlasMove{rotation,column},C.rotation_actions(Con{_,tail},piece))
          columns_member(C.starts(G.shape(piece,rotation)),column,0n,rotation,C.rotation_actions(tail,piece),within)
        case Inr{rest}:
          columns_tail(C.starts(G.shape(piece,head)),0n,head,C.rotation_actions(tail,piece),P.AtlasMove{rotation,column},
            rotation_member(tail,piece,rotation,column,rest,within))

def half_member(+rotation: G.Rotation) -> E.Member(G.Rotation,C.half_turn_representative(rotation),[G.R0{},G.R90{}]):
  match rotation:
    case G.R0{}: Inl{{==}}
    case G.R90{}: Inr{Inl{{==}}}
    case G.R180{}: Inl{{==}}
    case G.R270{}: Inr{Inl{{==}}}

def four_member(+rotation: G.Rotation) -> E.Member(G.Rotation,rotation,[G.R0{},G.R90{},G.R180{},G.R270{}]):
  match rotation:
    case G.R0{}: Inl{{==}}
    case G.R90{}: Inr{Inl{{==}}}
    case G.R180{}: Inr{Inr{Inl{{==}}}}
    case G.R270{}: Inr{Inr{Inr{Inl{{==}}}}}

def rotation_present(+piece: G.Piece, +rotation: G.Rotation) ->
  E.Member(G.Rotation,C.representative_rotation(piece,rotation),C.rotations(piece)):
  match piece:
    case G.O{}: Inl{{==}}
    case G.I{}: half_member(rotation)
    case G.S{}: half_member(rotation)
    case G.Z{}: half_member(rotation)
    case G.T{}: four_member(rotation)
    case G.L{}: four_member(rotation)
    case G.J{}: four_member(rotation)

def canonical_bound(+piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  valid: {Nat.is_le(column,Nat.sub(10n,Placement.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  {Nat.is_lt(column,C.starts(G.shape(piece,C.representative_rotation(piece,rotation)))) == True{} : Bool}:
  match piece rotation:
    case G.O{} G.R0{}: le_lt(column,8n,valid)
    case G.O{} G.R90{}: le_lt(column,8n,valid)
    case G.O{} G.R180{}: le_lt(column,8n,valid)
    case G.O{} G.R270{}: le_lt(column,8n,valid)
    case G.I{} G.R0{}: le_lt(column,6n,valid)
    case G.I{} G.R90{}: le_lt(column,9n,valid)
    case G.I{} G.R180{}: le_lt(column,6n,valid)
    case G.I{} G.R270{}: le_lt(column,9n,valid)
    case G.S{} G.R0{}: le_lt(column,7n,valid)
    case G.S{} G.R90{}: le_lt(column,8n,valid)
    case G.S{} G.R180{}: le_lt(column,7n,valid)
    case G.S{} G.R270{}: le_lt(column,8n,valid)
    case G.Z{} G.R0{}: le_lt(column,7n,valid)
    case G.Z{} G.R90{}: le_lt(column,8n,valid)
    case G.Z{} G.R180{}: le_lt(column,7n,valid)
    case G.Z{} G.R270{}: le_lt(column,8n,valid)
    case G.T{} G.R0{}: le_lt(column,7n,valid)
    case G.T{} G.R90{}: le_lt(column,8n,valid)
    case G.T{} G.R180{}: le_lt(column,7n,valid)
    case G.T{} G.R270{}: le_lt(column,8n,valid)
    case G.L{} G.R0{}: le_lt(column,7n,valid)
    case G.L{} G.R90{}: le_lt(column,8n,valid)
    case G.L{} G.R180{}: le_lt(column,7n,valid)
    case G.L{} G.R270{}: le_lt(column,8n,valid)
    case G.J{} G.R0{}: le_lt(column,7n,valid)
    case G.J{} G.R90{}: le_lt(column,8n,valid)
    case G.J{} G.R180{}: le_lt(column,7n,valid)
    case G.J{} G.R270{}: le_lt(column,8n,valid)

# Every legal column retains its exact equal-shape rotation representative.
def actions_complete(+piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  valid: {Nat.is_le(column,Nat.sub(10n,Placement.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  C.ActionMember(P.AtlasMove{C.representative_rotation(piece,rotation),column},C.actions(piece)):
  rotation_member(C.rotations(piece),piece,C.representative_rotation(piece,rotation),column,
    rotation_present(piece,rotation),canonical_bound(piece,rotation,column,valid))
