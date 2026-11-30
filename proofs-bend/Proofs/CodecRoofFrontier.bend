import Base
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./Arithmetic.bend as A
import ./CodecRoofFrontierLaws.bend as Laws

# Expand lazy membership as Boolean disjunction when combining proofs.
def lazy_or(+flag: Bool, rest: Unit -> Bool) -> {List.any.if(rest, flag) == Bool.or(flag, rest(Unit{})) : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def or_same(+a: Bool, +b: Bool, +p: Bool, +q: Bool, left: {a == p : Bool}, right: {b == q : Bool}) ->
  {Bool.or(a, b) == Bool.or(p, q) : Bool}:
  Equal.trans(Bool, Bool.or(a, b), Bool.or(p, b), Bool.or(p, q),
    Equal.cong(Bool, Bool, bit => Bool.or(bit, b), a, p, left),
    Equal.cong(Bool, Bool, bit => Bool.or(p, bit), b, q, right))

def any_same(+a: Bool, +b: Bool, -next: Unit -> Bool, -other: Unit -> Bool, left: {a == b : Bool},
  right: {next(Unit{}) == other(Unit{}) : Bool}) -> {List.any.if(next, a) == List.any.if(other, b) : Bool}:
  match a b:
    case True{} True{}: {==}
    case False{} False{}: right
    case False{} True{}: Empty.absurd({next(Unit{}) == True{} : Bool}, A.false_true(left))
    case True{} False{}: Empty.absurd({True{} == other(Unit{}) : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, left)))

def or_assoc(+a: Bool, +b: Bool, c: Bool) -> {Bool.or(a, Bool.or(b, c)) == Bool.or(Bool.or(a, b), c) : Bool}:
  match a b:
    case False{} _: {==}
    case True{} _: {==}

def append_scan(+window: Game.Window4, +left: +List<Game.Shape>, +right: +List<Game.Shape>) ->
  {Frontier.possible(window, List.append(&2, Game.Shape, left, right)) == Bool.or(Frontier.possible(window, left), Frontier.possible(window, right)) : Bool}:
  match left:
    case Nil{}: {==}
    case Con{+head, +tail}:
      +flag = Roof.candidate(window, head)
      +rest = Frontier.possible(window, tail)
      +other = Frontier.possible(window, right)
      +both = Frontier.possible(window, List.append(&2, Game.Shape, tail, right))
      Equal.trans(Bool, List.any.if(unit => both, flag), Bool.or(flag, Bool.or(rest, other)),
        Bool.or(List.any.if(unit => rest, flag), other),
        Equal.trans(Bool, List.any.if(unit => both, flag), Bool.or(flag, both), Bool.or(flag, Bool.or(rest, other)),
          lazy_or(flag, unit => both), Equal.cong(Bool, Bool, bit => Bool.or(flag, bit), both, Bool.or(rest, other), append_scan(window, tail, right))),
        Equal.trans(Bool, Bool.or(flag, Bool.or(rest, other)), Bool.or(Bool.or(flag, rest), other),
          Bool.or(List.any.if(unit => rest, flag), other), or_assoc(flag, rest, other),
          Equal.cong(Bool, Bool, bit => Bool.or(bit, other), Bool.or(flag, rest), List.any.if(unit => rest, flag),
            Equal.sym(Bool, List.any.if(unit => rest, flag), Bool.or(flag, rest), lazy_or(flag, unit => rest)))))

def eq_nat(+a: Nat, +b: Nat, same: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(same))
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat}, A.false_true(same))
    case 1n+k 1n+j: Equal.cong(Nat, Nat, n => 1n+n, k, j, eq_nat(k, j, same))

def fold_at(+board: Game.Board, +origin: Nat, +piece: Game.Piece, +rotation: Game.Rotation, +column: Nat,
  +shapes: +List<Game.Shape>, +rest: +List<Policy.AtlasMove>, flag: Bool,
  seen: {Nat.is_eq(column, origin) == flag : Bool},
  tail: {Frontier.possible(Game.read_window(origin, board), shapes) ==
    Scan.any(~Policy.AtlasMove, ~Laws.AtPiece, ~Laws.move_at, Laws.At{board, origin, piece}, rest) : Bool}) ->
  {Frontier.possible(Game.read_window(origin, board), Frontier.include(flag, Game.shape(piece, rotation), shapes)) ==
    List.any.if(unit => Scan.any(~Policy.AtlasMove, ~Laws.AtPiece, ~Laws.move_at, Laws.At{board, origin, piece}, rest),
      Bool.and(flag, Roof.at_move(Roof.Query{board, piece}, Policy.AtlasMove{rotation, column}))) : Bool}:
  match flag:
    case False{}: tail
    case True{}:
      +window = Game.read_window(origin, board)
      +shape = Game.shape(piece, rotation)
      any_same(Roof.candidate(window, shape), Roof.candidate(Game.read_window(column, board), shape),
        unit => Frontier.possible(window, shapes),
        unit => Scan.any(~Policy.AtlasMove, ~Laws.AtPiece, ~Laws.move_at, Laws.At{board, origin, piece}, rest),
        Equal.cong(Nat, Bool, c => Roof.candidate(Game.read_window(c, board), shape), origin, column,
          Equal.sym(Nat, column, origin, eq_nat(column, origin, seen))), tail)

def moves_exact(+board: Game.Board, +origin: Nat, +piece: Game.Piece, +moves: +List<Policy.AtlasMove>) ->
  {Frontier.possible(Game.read_window(origin, board), Frontier.moves(origin, piece, moves)) ==
    Scan.any(~Policy.AtlasMove, ~Laws.AtPiece, ~Laws.move_at, Laws.At{board, origin, piece}, moves) : Bool}:
  match moves:
    case Nil{}: {==}
    case Con{Policy.AtlasMove{rotation, +column}, +rest}:
      fold_at(board, origin, piece, rotation, column, Frontier.moves(origin, piece, rest), rest,
        Nat.is_eq(column, origin), {==}, moves_exact(board, origin, piece, rest))

def pieces_exact(+board: Game.Board, +origin: Nat, +pieces: +List<Game.Piece>) ->
  {Frontier.possible(Game.read_window(origin, board), Frontier.pieces(origin, pieces)) ==
    Scan.any(~Game.Piece, ~Laws.Origin, ~Laws.piece_at, Laws.AtOrigin{board, origin}, pieces) : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      +window = Game.read_window(origin, board)
      +first = Frontier.moves(origin, piece, Moves.actions(piece))
      +later = Frontier.pieces(origin, rest)
      +left = Frontier.possible(window, first)
      +right = Frontier.possible(window, later)
      +checked = Laws.piece_at(Laws.AtOrigin{board, origin}, piece)
      +remaining = Scan.any(~Game.Piece, ~Laws.Origin, ~Laws.piece_at, Laws.AtOrigin{board, origin}, rest)
      Equal.trans(Bool, Frontier.possible(window, List.append(&2, Game.Shape, first, later)), Bool.or(left, right),
        List.any.if(unit => remaining, checked), append_scan(window, first, later),
        Equal.trans(Bool, Bool.or(left, right), Bool.or(checked, remaining), List.any.if(unit => remaining, checked),
          or_same(left, right, checked, remaining, moves_exact(board, origin, piece, Moves.actions(piece)), pieces_exact(board, origin, rest)),
          Equal.sym(Bool, List.any.if(unit => remaining, checked), Bool.or(checked, remaining), lazy_or(checked, unit => remaining))))

def Laws.codec_roof_frontier_plan_exact(board, origin):
  pieces_exact(board, origin, Game.pieces())

def prove_left(+flag: Bool, rest: Unit -> Bool, yes: {flag == True{} : Bool}) ->
  {List.any.if(rest, flag) == True{} : Bool}:
  match flag:
    case True{}: {==}
    case False{}: Empty.absurd({List.any.if(rest, False{}) == True{} : Bool}, A.false_true(yes))

def prove_right(flag: Bool, rest: Unit -> Bool, yes: {rest(Unit{}) == True{} : Bool}) ->
  {List.any.if(rest, flag) == True{} : Bool}:
  match flag:
    case True{}: {==}
    case False{}: yes

def scan_implies_head(~D: Data, ~L: Data, ~R: Data, ~p: @+c: L -> @+x: D -> Bool, ~q: @+c: R -> @+x: D -> Bool,
  +head: D, +rest: +List<D>, +left: L, +right: R, flag: Bool,
  yes: {List.any.if(unit => Scan.any(~D, ~L, ~p, left, rest), flag) == True{} : Bool},
  first: {flag == True{} : Bool} -> {q(right, head) == True{} : Bool},
  descend: {Scan.any(~D, ~L, ~p, left, rest) == True{} : Bool} -> {Scan.any(~D, ~R, ~q, right, rest) == True{} : Bool}) ->
  {Scan.any(~D, ~R, ~q, right, Con{head, rest}) == True{} : Bool}:
  match flag:
    case True{}: prove_left(q(right, head), unit => Scan.any(~D, ~R, ~q, right, rest), first({==}))
    case False{}: prove_right(q(right, head), unit => Scan.any(~D, ~R, ~q, right, rest), descend(yes))

def scan_implies(~D: Data, ~C: Data, ~L: Data, ~R: Data,
  ~p: @+c: L -> @+x: D -> Bool, ~q: @+c: R -> @+x: D -> Bool,
  ~left: @+c: C -> L, ~right: @+c: C -> R,
  ~preserve: @+c: C -> @+x: D -> {p(left(c), x) == True{} : Bool} -> {q(right(c), x) == True{} : Bool},
  +items: +List<D>, +context: C, yes: {Scan.any(~D, ~L, ~p, left(context), items) == True{} : Bool}) ->
  {Scan.any(~D, ~R, ~q, right(context), items) == True{} : Bool}:
  match items:
    case Nil{}: yes
    case Con{+head, +rest}:
      scan_implies_head(~D, ~L, ~R, ~p, ~q, head, rest, left(context), right(context), p(left(context), head), yes,
        found => preserve(context, head, found), tail_yes => scan_implies(~D, ~C, ~L, ~R, ~p, ~q, ~left, ~right, ~preserve, rest, context, tail_yes))

def and_right(+left: Bool, +right: Bool, yes: {Bool.and(left, right) == True{} : Bool}) -> {right == True{} : Bool}:
  match left:
    case True{}: yes
    case False{}: Empty.absurd({right == True{} : Bool}, A.false_true(yes))

def move_hit(+board: Game.Board, +origin: Nat, +piece: Game.Piece, +move: Policy.AtlasMove,
  yes: {Laws.move_at(Laws.At{board, origin, piece}, move) == True{} : Bool}) ->
  {Roof.at_move(Roof.Query{board, piece}, move) == True{} : Bool}:
  match move:
    case Policy.AtlasMove{+rotation, +column}:
      and_right(Nat.is_eq(column, origin), Roof.at_move(Roof.Query{board, piece}, Policy.AtlasMove{rotation, column}), yes)

def move_context(+input: Laws.AtPiece) -> Roof.Query:
  Laws.At{board, _, piece} = input
  Roof.Query{board, piece}

def move_preserves(+input: Laws.AtPiece, +move: Policy.AtlasMove, yes: {Laws.move_at(input, move) == True{} : Bool}) ->
  {Roof.at_move(move_context(input), move) == True{} : Bool}:
  match input:
    case Laws.At{board, origin, piece}: move_hit(board, origin, piece, move, yes)

def piece_context(+input: Laws.Origin) -> Game.Board:
  Laws.AtOrigin{board, _} = input
  board

def piece_preserves(+input: Laws.Origin, +piece: Game.Piece,
  yes: {Laws.piece_at(input, piece) == True{} : Bool}) -> {Roof.at_piece(piece_context(input), piece) == True{} : Bool}:
  match input:
    case Laws.AtOrigin{board, origin}:
      scan_implies(~Policy.AtlasMove, ~Laws.AtPiece, ~Laws.AtPiece, ~Roof.Query, ~Laws.move_at, ~Roof.at_move,
        ~(+c => c), ~move_context, ~move_preserves, Moves.actions(piece), Laws.At{board, origin, piece}, yes)

def and_false(flag: Bool) -> {Bool.and(flag, False{}) == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def not_excluded(+board: Game.Board, yes: {Roof.possible(board) == True{} : Bool}) -> {Roof.excluded(board) == False{} : Bool}:
  +gap = Roof.gapped(board)
  Equal.trans(Bool, Roof.excluded(board), Bool.and(gap, False{}), False{},
    Equal.cong(Bool, Bool, bit => Bool.and(gap, Bool.not(bit)), Roof.possible(board), True{}, yes), and_false(gap))

def catalog_local_present(+board: Game.Board, +origin: Nat, +catalog: +List<Game.Piece>,
  yes: {Frontier.at_origin(Frontier.View{board, catalog}, origin) == True{} : Bool}) ->
  {Scan.any(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, catalog) == True{} : Bool}:
  +local = Frontier.at_origin(Frontier.View{board, catalog}, origin)
  +checked = Scan.any(~Game.Piece, ~Laws.Origin, ~Laws.piece_at, Laws.AtOrigin{board, origin}, catalog)
  scan_implies(~Game.Piece, ~Laws.Origin, ~Laws.Origin, ~Game.Board, ~Laws.piece_at, ~Roof.at_piece,
    ~(+c => c), ~piece_context, ~piece_preserves, catalog, Laws.AtOrigin{board, origin},
    Equal.trans(Bool, checked, local, True{}, Equal.sym(Bool, local, checked, pieces_exact(board, origin, catalog)), yes))

def Laws.codec_roof_frontier_prune(board, origin, window, same, yes):
  +plan = Frontier.plan(origin)
  +actual = Game.read_window(origin, board)
  not_excluded(board, catalog_local_present(board, origin, Game.pieces(),
    Equal.trans(Bool, Frontier.possible(actual, plan), Frontier.possible(window, plan), True{},
      Equal.cong(Game.Window4, Bool, layout => Frontier.possible(layout, plan), actual, window, Equal.sym(Game.Window4, window, actual, same)), yes)))
