import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/Equality.bend as Exact
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/Return.bend as R
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./ReturnDag.bend as D

def rules(choices: +List<S.Choice>) -> +List<P.AtlasRule>:
  match choices:
    case Nil{}: []
    case Con{S.Choice{turn, move}, rest}: Con{P.AtlasRule{turn, move}, rules(rest)}

def rotation_round_trip(+rotation: G.Rotation) ->
  {Dag.rotation(S.rotation_id(rotation)) == rotation : G.Rotation}:
  match rotation:
    case G.R0{}: {==}
    case G.R90{}: {==}
    case G.R180{}: {==}
    case G.R270{}: {==}

def rotation_same(+a: G.Rotation, +b: G.Rotation,
  equal: {Nat.is_eq(S.rotation_id(a), S.rotation_id(b)) == True{} : Bool}) ->
  {a == b : G.Rotation}:
  %rotation_round_trip(a) : {_ == b : G.Rotation}
  %rotation_round_trip(b) : {Dag.rotation(S.rotation_id(a)) == _ : G.Rotation}
  Equal.cong(Nat, G.Rotation, id => Dag.rotation(id), S.rotation_id(a), S.rotation_id(b),
    D.nat_sound(S.rotation_id(a), S.rotation_id(b), equal))

def move_same(+a: P.AtlasMove, +b: P.AtlasMove, +equal: {S.same_move(a, b) == True{} : Bool}) ->
  {a == b : P.AtlasMove}:
  match a b:
    case P.AtlasMove{+ar, +ac} P.AtlasMove{+br, +bc}:
      +rotation = Nat.is_eq(S.rotation_id(ar), S.rotation_id(br))
      +column = Nat.is_eq(ac, bc)
      %rotation_same(ar, br, E.and_left(rotation, column, equal)) : {P.AtlasMove{ar, ac} == P.AtlasMove{_, bc} : P.AtlasMove}
      %D.nat_sound(ac, bc, E.and_right(rotation, column, equal)) : {P.AtlasMove{ar, ac} == P.AtlasMove{ar, _} : P.AtlasMove}
      {==}

def turn_refl(+turn: G.Turn) -> {P.turn_same(turn, turn) == True{} : Bool}:
  match turn:
    case G.Turn{+board, +bag, +piece}:
      Policy.and_intro(Bool.and(Exact.board_same(board, board), Exact.column_same(bag, bag)),
        Exact.column_same(G.piece_mask(piece), G.piece_mask(piece)),
        Policy.and_intro(Exact.board_same(board, board), Exact.column_same(bag, bag), E.board_refl(board), E.column_refl(bag)),
        E.column_refl(G.piece_mask(piece)))

def column_flip(+a: U32, +b: U32, same: {Exact.column_same(a, b) == True{} : Bool}) ->
  {Exact.column_same(b, a) == True{} : Bool}:
  %E.column_sound(a, b, same) : {Exact.column_same(_, a) == True{} : Bool}
  E.column_refl(a)

def turn_flip(+left: G.Turn, +right: G.Turn, +same: {P.turn_same(left, right) == True{} : Bool}) ->
  {P.turn_same(right, left) == True{} : Bool}:
  match left right:
    case G.Turn{+a, +am, +ap} G.Turn{+b, +bm, +bp}:
      +board = Exact.board_same(a, b)
      +bag = Exact.column_same(am, bm)
      +piece = Exact.column_same(G.piece_mask(ap), G.piece_mask(bp))
      +first = E.and_left(Bool.and(board, bag), piece, same)
      +board_same = E.board_sound(a, b, E.and_left(board, bag, first))
      %board_same : {Bool.and(Bool.and(Exact.board_same(_, a), Exact.column_same(bm, am)),
        Exact.column_same(G.piece_mask(bp), G.piece_mask(ap))) == True{} : Bool}
      Policy.and_intro(Bool.and(Exact.board_same(a, a), Exact.column_same(bm, am)),
        Exact.column_same(G.piece_mask(bp), G.piece_mask(ap)),
        Policy.and_intro(Exact.board_same(a, a), Exact.column_same(bm, am), E.board_refl(a),
          column_flip(am, bm, E.and_right(board, bag, first))),
        column_flip(G.piece_mask(ap), G.piece_mask(bp), E.and_right(Bool.and(board, bag), piece, same)))

def compatible_member(+head: S.Choice, +wanted: S.Choice, +tail: +List<S.Choice>,
  +checked: {S.compatible_with(head, tail) == True{} : Bool},
  member: Exact.Member(S.Choice, wanted, tail)) ->
  {S.compatible(head, wanted) == True{} : Bool}:
  match tail:
    case Nil{}: Empty.absurd({S.compatible(head, wanted) == True{} : Bool}, member)
    case Con{+entry, +rest}:
      match member:
        case Inl{same}:
          %Equal.sym(S.Choice, wanted, entry, same) : {S.compatible(head, _) == True{} : Bool}
          E.and_left(S.compatible(head, entry), S.compatible_with(head, rest), checked)
        case Inr{later}:
          compatible_member(head, wanted, rest, E.and_right(S.compatible(head, entry),
            S.compatible_with(head, rest), checked), later)

def choose_tail(+turn: G.Turn, +move: P.AtlasMove, +key: G.Turn, +first: P.AtlasMove,
  +tail: +List<S.Choice>, same: Bool, aligned: {P.turn_same(turn, key) == same : Bool},
  compatible: {S.compatible(S.Choice{key, first}, S.Choice{turn, move}) == True{} : Bool},
  onward: Unit -> {P.choose(rules(tail), turn) == move : P.AtlasMove}) ->
  {P.choose_if(first, unit => P.choose(rules(tail), turn), same) == move : P.AtlasMove}:
  match same:
    case False{}: onward(Unit{})
    case True{}:
      move_same(first, move,
        (%turn_flip(turn, key, aligned) :
          {Bool.or(Bool.not(_), S.same_move(first, move)) == True{} : Bool}
         compatible))

def choose_member(+choices: +List<S.Choice>, +turn: G.Turn, +move: P.AtlasMove,
  +checked: {S.consistent(choices) == True{} : Bool},
  member: Exact.Member(S.Choice, S.Choice{turn, move}, choices)) ->
  {P.choose(rules(choices), turn) == move : P.AtlasMove}:
  match choices:
    case Nil{}: Empty.absurd({P.choose(rules([]), turn) == move : P.AtlasMove}, member)
    case Con{S.Choice{+key, +first}, +tail}:
      match member:
        case Inl{same}:
          %same : {P.choose(rules(Con{_, tail}), turn) == move : P.AtlasMove}
          %Equal.sym(Bool, P.turn_same(turn, turn), True{}, turn_refl(turn)) :
            {P.choose_if(move, unit => P.choose(rules(tail), turn), _) == move : P.AtlasMove}
          {==}
        case Inr{+rest}:
          +head : S.Choice = S.Choice{key, first}
          +wanted : S.Choice = S.Choice{turn, move}
          +compatible = S.compatible_with(head, tail)
          +later = S.consistent(tail)
          choose_tail(turn, move, key, first, tail, P.turn_same(turn, key), {==},
            compatible_member(head, wanted, tail, E.and_left(compatible, later, checked), rest),
            unit => choose_member(tail, turn, move, E.and_right(compatible, later, checked), rest))

# The entry tree is stored under empty with an exhausted bag. Refill makes
# its complete list of visible choices identical when replayed from init.
def entry_choices(+tree: R.ReturnTree, +prior: +List<S.Choice>) ->
  {S.choices(tree, G.init(), prior) == S.choices(tree, G.State{G.empty(), 0}, prior) : +List<S.Choice>}:
  match tree:
    case R.Finish{}: {==}
    case R.Respond{R.ReturnEdge{om, on, ot}, R.ReturnEdge{im, inn, it},
                   R.ReturnEdge{sm, sn, st}, R.ReturnEdge{zm, zn, zt},
                   R.ReturnEdge{tm, tn, tt}, R.ReturnEdge{lm, ln, lt},
                   R.ReturnEdge{jm, jn, jt}}: {==}
