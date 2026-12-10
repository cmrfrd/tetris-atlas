import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ./ActionCoverageLaws.bend as Laws
import ./Arithmetic.bend as A
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./Predecessor.bend as Catalog
import ./ReflectionPolicy.bend as Mirror

def Laws.action_coverage_reduce(board, bag, piece, rotation, column, after, lines, played):
  +representative = C.representative_rotation(piece, rotation)
  +fits = Mirror.played_shape(board, bag, G.shape(piece, rotation), column, after, lines, played)
  (P.AtlasMove{representative, column},
    (Catalog.actions_complete(piece, rotation, column, fits),
      Equal.trans(G.Outcome, G.play(G.Turn{board, bag, piece}, representative, column),
        G.play(G.Turn{board, bag, piece}, rotation, column), G.Played{after, lines},
        Catalog.play_representative(board, bag, piece, rotation, column), played)))

def column_ok(move: P.AtlasMove) -> Bool:
  match move:
    case P.AtlasMove{rotation, column}: Nat.is_le(column, 9n)

def columns_ok(moves: +List<P.AtlasMove>) -> Bool:
  match moves:
    case Nil{}: True{}
    case Con{move, rest}: Bool.and(column_ok(move), columns_ok(rest))

def reduced_columns(piece: G.Piece) -> {columns_ok(C.actions(piece)) == True{} : Bool}:
  match piece:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def member_column(+moves: +List<P.AtlasMove>, +move: P.AtlasMove, member: C.ActionMember(move, moves),
  checked: {columns_ok(moves) == True{} : Bool}) -> {column_ok(move) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({column_ok(move) == True{} : Bool}, member)
    case Con{+head, +rest}:
      match member:
        case Inl{same}:
          Equal.trans(Bool, column_ok(move), column_ok(head), True{},
            Equal.cong(P.AtlasMove, Bool, column_ok, move, head, same),
            E.and_left(column_ok(head), columns_ok(rest), checked))
        case Inr{later}:
          member_column(rest, move, later, E.and_right(column_ok(head), columns_ok(rest), checked))

def full_member(+move: P.AtlasMove, within: {column_ok(move) == True{} : Bool}) ->
  C.ActionMember(move, C.candidates()):
  match move:
    case P.AtlasMove{rotation, column}: Catalog.catalog_contains(rotation, column, within)

def Laws.action_coverage_expand(piece, move, member):
  full_member(move, member_column(C.actions(piece), move, member, reduced_columns(piece)))

def any(~D: Data, ~target: D -> G.State -> Bool, context: D, moves: +List<P.AtlasMove>, turn: G.Turn) -> Bool:
  T.some_reply(T.replies(~D, ~target, moves, context, turn))

def reply(~D: Data, ~target: D -> G.State -> Bool, context: D, turn: G.Turn, move: P.AtlasMove) -> Bool:
  T.reaches(~D, ~target, context, P.play_move(turn, move))

def Hit(~D: Data, ~target: D -> G.State -> Bool, +context: D, +moves: +List<P.AtlasMove>, +turn: G.Turn) -> Data:
  Sigma<&2, &2, P.AtlasMove, move => Sigma<&2, &2, C.ActionMember(move, moves),
    _ => {reply(~D, ~target, context, turn, move) == True{} : Bool}>>

def lift_hit(~D: Data, ~target: D -> G.State -> Bool, +context: D, +head: P.AtlasMove,
  +rest: +List<P.AtlasMove>, +turn: G.Turn, hit: Hit(~D, ~target, context, rest, turn)) ->
  Hit(~D, ~target, context, Con{head, rest}, turn):
  (+move, evidence) = hit
  (member, positive) = evidence
  (move, (Inr{member}, positive))

def prepend(~D: Data, ~target: D -> G.State -> Bool, +context: D, +head: P.AtlasMove,
  +rest: +List<P.AtlasMove>, +turn: G.Turn, bit: Bool,
  eq: {reply(~D, ~target, context, turn, head) == bit : Bool},
  yes: {any(~D, ~target, context, Con{head, rest}, turn) == True{} : Bool},
  later: {any(~D, ~target, context, rest, turn) == True{} : Bool} ->
    Hit(~D, ~target, context, rest, turn)) ->
  Hit(~D, ~target, context, Con{head, rest}, turn):
  match bit:
    case True{}: (head, (Inl{{==}}, eq))
    case False{}:
      +rest_hit = any(~D, ~target, context, rest, turn)
      +head_hit = reply(~D, ~target, context, turn, head)
      +drop_head = Equal.cong(Bool, Bool, bit => Bool.or(bit, rest_hit), head_hit, False{}, eq)
      lift_hit(~D, ~target, context, head, rest, turn,
        later(Equal.trans(Bool, rest_hit, Bool.or(head_hit, rest_hit), True{},
          Equal.sym(Bool, Bool.or(head_hit, rest_hit), rest_hit, drop_head), yes)))

def find_hit(~D: Data, ~target: D -> G.State -> Bool, +context: D, +moves: +List<P.AtlasMove>,
  +turn: G.Turn, yes: {any(~D, ~target, context, moves, turn) == True{} : Bool}) ->
  Hit(~D, ~target, context, moves, turn):
  match moves:
    case Nil{}: Empty.absurd(Hit(~D, ~target, context, [], turn), A.false_true(yes))
    case Con{+head, +rest}:
      prepend(~D, ~target, context, head, rest, turn, reply(~D, ~target, context, turn, head), {==}, yes,
        tail => find_hit(~D, ~target, context, rest, turn, tail))

def or_left(+a: Bool, b: Bool, yes: {a == True{} : Bool}) -> {Bool.or(a, b) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: Empty.absurd({Bool.or(False{}, b) == True{} : Bool}, A.false_true(yes))

def or_right(a: Bool, +b: Bool, yes: {b == True{} : Bool}) -> {Bool.or(a, b) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: yes

def use_hit(~D: Data, ~target: D -> G.State -> Bool, +context: D, +moves: +List<P.AtlasMove>, +turn: G.Turn,
  +move: P.AtlasMove, member: C.ActionMember(move, moves), yes: {reply(~D, ~target, context, turn, move) == True{} : Bool}) ->
  {any(~D, ~target, context, moves, turn) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, member)
    case Con{+head, +rest}:
      match member:
        case Inl{equal}:
          +m = reply(~D, ~target, context, turn, move)
          +h = reply(~D, ~target, context, turn, head)
          or_left(h, any(~D, ~target, context, rest, turn),
            Equal.trans(Bool, h, m, True{}, Equal.cong(P.AtlasMove, Bool,
              reply(~D, ~target, context, turn), head, move, Equal.sym(P.AtlasMove, move, head, equal)), yes))
        case Inr{later}:
          or_right(reply(~D, ~target, context, turn, head), any(~D, ~target, context, rest, turn),
            use_hit(~D, ~target, context, rest, turn, move, later, yes))

def use_success(~D: Data, ~target: D -> G.State -> Bool, +context: D, +board: G.Board, +bag: U32,
  +piece: G.Piece, +next: G.State, +lines: Nat,
  evidence: Laws.Success(C.actions(piece), G.Turn{board, bag, piece}, next, lines),
  yes: {target(context, next) == True{} : Bool}) ->
  {any(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece}) == True{} : Bool}:
  (+move, found) = evidence
  (member, played) = found
  +turn = {G.Turn{board, bag, piece} : G.Turn}
  use_hit(~D, ~target, context, C.actions(piece), turn, move, member,
    Equal.trans(Bool, reply(~D, ~target, context, turn, move), target(context, next), True{},
      Equal.cong(G.Outcome, Bool, T.reaches(~D, ~target, context), P.play_move(turn, move), G.Played{next, lines}, played), yes))

def reduce_hit(~D: Data, ~target: D -> G.State -> Bool, +context: D, +board: G.Board, +bag: U32,
  +piece: G.Piece, +rotation: G.Rotation, +column: Nat, outcome: G.Outcome,
  equal: {G.play(G.Turn{board, bag, piece}, rotation, column) == outcome : G.Outcome},
  yes: {T.reaches(~D, ~target, context, outcome) == True{} : Bool}) ->
  {any(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece}) == True{} : Bool}:
  match outcome:
    case G.Invalid{}:
      Empty.absurd({any(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece}) == True{} : Bool}, A.false_true(yes))
    case G.TopOut{}:
      Empty.absurd({any(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece}) == True{} : Bool}, A.false_true(yes))
    case G.Played{+next, +lines}:
      use_success(~D, ~target, context, board, bag, piece, next, lines,
        Laws.action_coverage_reduce(board, bag, piece, rotation, column, next, lines, equal), yes)

def reduce_move(~D: Data, ~target: D -> G.State -> Bool, +context: D, +board: G.Board, +bag: U32,
  +piece: G.Piece, +move: P.AtlasMove,
  yes: {reply(~D, ~target, context, G.Turn{board, bag, piece}, move) == True{} : Bool}) ->
  {any(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece}) == True{} : Bool}:
  match move:
    case P.AtlasMove{+rotation, +column}:
      reduce_hit(~D, ~target, context, board, bag, piece, rotation, column,
        G.play(G.Turn{board, bag, piece}, rotation, column), {==}, yes)

def bool_equiv(+left: Bool, +right: Bool, forward: {left == True{} : Bool} -> {right == True{} : Bool},
  backward: {right == True{} : Bool} -> {left == True{} : Bool}) -> {left == right : Bool}:
  match left right:
    case True{} True{}: {==}
    case False{} False{}: {==}
    case True{} False{}: Equal.sym(Bool, False{}, True{}, forward({==}))
    case False{} True{}: backward({==})

def from_full(~D: Data, ~target: D -> G.State -> Bool, +context: D, +board: G.Board, +bag: U32, +piece: G.Piece,
  hit: Hit(~D, ~target, context, C.candidates(), G.Turn{board, bag, piece})) ->
  {any(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece}) == True{} : Bool}:
  (move, evidence) = hit
  (member, played) = evidence
  reduce_move(~D, ~target, context, board, bag, piece, move, played)

def from_reduced(~D: Data, ~target: D -> G.State -> Bool, +context: D, +board: G.Board, +bag: U32, +piece: G.Piece,
  hit: Hit(~D, ~target, context, C.actions(piece), G.Turn{board, bag, piece})) ->
  {any(~D, ~target, context, C.candidates(), G.Turn{board, bag, piece}) == True{} : Bool}:
  (+move, evidence) = hit
  (member, played) = evidence
  use_hit(~D, ~target, context, C.candidates(), G.Turn{board, bag, piece}, move,
    Laws.action_coverage_expand(piece, move, member), played)

def Laws.action_coverage_replies(D, target, context, board, bag, piece):
  +turn = {G.Turn{board, bag, piece} : G.Turn}
  bool_equiv(any(~D, ~target, context, C.candidates(), turn), any(~D, ~target, context, C.actions(piece), turn),
    yes => from_full(~D, ~target, context, board, bag, piece,
      find_hit(~D, ~target, context, C.candidates(), turn, yes)),
    yes => from_reduced(~D, ~target, context, board, bag, piece,
      find_hit(~D, ~target, context, C.actions(piece), turn, yes)))
