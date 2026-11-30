import Base
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Equality.bend as Member
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./Arithmetic.bend as A
import ./CodecRoofFrontier.bend as Proof
import ./CodecRoofFrontierLaws.bend as Laws

# Extract an element and its original-list membership from a successful scan.
def Hit(~X: Data, ~C: Data, ~test: @+ctx: C -> @+item: X -> Bool, +ctx: C, +items: +List<X>) -> Data:
  Sigma<&2, &2, X, x => Sigma<&2, &2, Member.Member(X, x, items), _ => {test(ctx, x) == True{} : Bool}>>

def push_hit(~X: Data, ~C: Data, ~test: @+ctx: C -> @+item: X -> Bool, +ctx: C, +head: X, +items: +List<X>,
  evidence: Hit(~X, ~C, ~test, ctx, items)) -> Hit(~X, ~C, ~test, ctx, Con{head, items}):
  (x, (member, yes)) = evidence
  (x, (Inr{member}, yes))

def known_hit(~X: Data, ~C: Data, ~test: @+ctx: C -> @+item: X -> Bool, +ctx: C, +head: X, +items: +List<X>,
  flag: Bool, same: {test(ctx, head) == flag : Bool},
  yes: {List.any.if(unit => Scan.any(~X, ~C, ~test, ctx, items), flag) == True{} : Bool},
  next: {Scan.any(~X, ~C, ~test, ctx, items) == True{} : Bool} -> Hit(~X, ~C, ~test, ctx, items)) ->
  Hit(~X, ~C, ~test, ctx, Con{head, items}):
  match flag:
    case True{}: (head, (Inl{{==}}, same))
    case False{}: push_hit(~X, ~C, ~test, ctx, head, items, next(yes))

def witness(~X: Data, ~C: Data, ~test: @+ctx: C -> @+item: X -> Bool, +ctx: C, +items: +List<X>,
  yes: {Scan.any(~X, ~C, ~test, ctx, items) == True{} : Bool}) -> Hit(~X, ~C, ~test, ctx, items):
  match items:
    case Nil{}: Empty.absurd(Hit(~X, ~C, ~test, ctx, []), A.false_true(yes))
    case Con{+head, +tail}:
      known_hit(~X, ~C, ~test, ctx, head, tail, test(ctx, head), {==}, yes,
        trailing => witness(~X, ~C, ~test, ctx, tail, trailing))

def member_head(~X: Data, ~C: Data, ~test: @+ctx: C -> @+item: X -> Bool, +ctx: C, +head: X, +tail: +List<X>, +item: X,
  at: {item == head : X}, yes: {test(ctx, item) == True{} : Bool}) -> {Scan.any(~X, ~C, ~test, ctx, Con{head, tail}) == True{} : Bool}:
  Proof.prove_left(test(ctx, head), unit => Scan.any(~X, ~C, ~test, ctx, tail),
    Equal.trans(Bool, test(ctx, head), test(ctx, item), True{},
      Equal.cong(X, Bool, x => test(ctx, x), head, item, Equal.sym(X, item, head, at)), yes))

def any_member(~X: Data, ~C: Data, ~test: @+ctx: C -> @+item: X -> Bool, +ctx: C, +items: +List<X>, +item: X,
  member: Member.Member(X, item, items), yes: {test(ctx, item) == True{} : Bool}) ->
  {Scan.any(~X, ~C, ~test, ctx, items) == True{} : Bool}:
  match items:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, member)
    case Con{+head, +tail}:
      match member:
        case Inl{at}: member_head(~X, ~C, ~test, ctx, head, tail, item, at, yes)
        case Inr{next}: Proof.prove_right(test(ctx, head), unit => Scan.any(~X, ~C, ~test, ctx, tail),
          any_member(~X, ~C, ~test, ctx, tail, item, next, yes))

def start(move: Policy.AtlasMove) -> Nat:
  Policy.AtlasMove{_, column} = move
  column

def inside(move: Policy.AtlasMove) -> Bool:
  Nat.is_lt(start(move), 10n)

def checked(piece: Game.Piece) -> {List.all(&2, Policy.AtlasMove, inside, Moves.actions(piece)) == True{} : Bool}:
  match piece:
    case Game.O{}: {==}
    case Game.I{}: {==}
    case Game.S{}: {==}
    case Game.Z{}: {==}
    case Game.T{}: {==}
    case Game.L{}: {==}
    case Game.J{}: {==}

def member_after(+move: Policy.AtlasMove, +head: Policy.AtlasMove, +tail: +List<Policy.AtlasMove>,
  member: Member.Member(Policy.AtlasMove, move, Con{head, tail}), seen: {inside(head) == True{} : Bool},
  yes: {List.all(&2, Policy.AtlasMove, inside, tail) == True{} : Bool},
  descend: Member.Member(Policy.AtlasMove, move, tail) -> {List.all(&2, Policy.AtlasMove, inside, tail) == True{} : Bool} -> {inside(move) == True{} : Bool}) ->
  {inside(move) == True{} : Bool}:
  match member:
    case Inl{at}: Equal.trans(Bool, inside(move), inside(head), True{}, Equal.cong(Policy.AtlasMove, Bool, x => inside(x), move, head, at), seen)
    case Inr{next}: descend(next, yes)

def member_fits(+move: Policy.AtlasMove, +head: Policy.AtlasMove, +tail: +List<Policy.AtlasMove>,
  member: Member.Member(Policy.AtlasMove, move, Con{head, tail}), flag: Bool, seen: {inside(head) == flag : Bool},
  yes: {List.all.if(unit => List.all(&2, Policy.AtlasMove, inside, tail), flag) == True{} : Bool},
  descend: Member.Member(Policy.AtlasMove, move, tail) -> {List.all(&2, Policy.AtlasMove, inside, tail) == True{} : Bool} -> {inside(move) == True{} : Bool}) ->
  {inside(move) == True{} : Bool}:
  match flag:
    case False{}: Empty.absurd({inside(move) == True{} : Bool}, A.false_true(yes))
    case True{}: member_after(move, head, tail, member, seen, yes, descend)

def member_checked(+move: Policy.AtlasMove, +choices: +List<Policy.AtlasMove>,
  member: Moves.ActionMember(move, choices), yes: {List.all(&2, Policy.AtlasMove, inside, choices) == True{} : Bool}) ->
  {inside(move) == True{} : Bool}:
  match choices:
    case Nil{}: Empty.absurd({inside(move) == True{} : Bool}, member)
    case Con{+head, +tail}:
      member_fits(move, head, tail, member, inside(head), {==}, yes, next => all => member_checked(move, tail, next, all))

def origin_member(+origin: Nat, fits: {Nat.is_lt(origin, 10n) == True{} : Bool}) -> Member.Member(Nat, origin, Frontier.origins()):
  match origin:
    case 0n: Inl{{==}}
    case 1n: Inr{Inl{{==}}}
    case 2n: Inr{Inr{Inl{{==}}}}
    case 3n: Inr{Inr{Inr{Inl{{==}}}}}
    case 4n: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case 5n: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case 6n: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}
    case 7n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}
    case 8n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}
    case 9n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}
    case 10n: Empty.absurd(Member.Member(Nat, 10n, Frontier.origins()), A.false_true(fits))
    case 11n+k: Empty.absurd(Member.Member(Nat, 11n+k, Frontier.origins()), A.false_true(fits))

def nat_refl(+n: Nat) -> {Nat.is_eq(n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: nat_refl(k)

def gets_origin(+move: Policy.AtlasMove, +board: Game.Board, +piece: Game.Piece,
  yes: {Roof.at_move(Roof.Query{board, piece}, move) == True{} : Bool}) ->
  {Laws.move_at(Laws.At{board, start(move), piece}, move) == True{} : Bool}:
  match move:
    case Policy.AtlasMove{+rotation, +origin}:
      +seen = Roof.at_move(Roof.Query{board, piece}, Policy.AtlasMove{rotation, origin})
      Equal.trans(Bool, Bool.and(Nat.is_eq(origin, origin), seen), seen, True{},
        Equal.cong(Bool, Bool, bit => Bool.and(bit, seen), Nat.is_eq(origin, origin), True{}, nat_refl(origin)), yes)

def move_present(+board: Game.Board, +catalog: +List<Game.Piece>, +piece: Game.Piece,
  chosen: Hit(~Policy.AtlasMove, ~Roof.Query, ~Roof.at_move, Roof.Query{board, piece}, Moves.actions(piece)),
  member: Member.Member(Game.Piece, piece, catalog)) -> {Frontier.transpose(board, catalog) == True{} : Bool}:
  (+move, (+in_moves, yes)) = chosen
  +origin = start(move)
  +inside = member_checked(move, Moves.actions(piece), in_moves, checked(piece))
  +local = any_member(~Policy.AtlasMove, ~Laws.AtPiece, ~Laws.move_at, Laws.At{board, origin, piece},
    Moves.actions(piece), move, in_moves, gets_origin(move, board, piece, yes))
  +view : Frontier.CatalogView = Frontier.View{board,catalog}
  +ref = Scan.any(~Game.Piece, ~Laws.Origin, ~Laws.piece_at, Laws.AtOrigin{board, origin}, catalog)
  +seen = any_member(~Game.Piece, ~Laws.Origin, ~Laws.piece_at, Laws.AtOrigin{board, origin}, catalog, piece, member, local)
  any_member(~Nat, ~Frontier.CatalogView, ~Frontier.at_origin, view, Frontier.origins(), origin, origin_member(origin, inside),
    Equal.trans(Bool, Frontier.at_origin(view, origin), ref, True{}, Proof.pieces_exact(board, origin, catalog), seen))

def piece_present(+board: Game.Board, +catalog: +List<Game.Piece>, chosen: Hit(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, catalog)) ->
  {Frontier.transpose(board, catalog) == True{} : Bool}:
  (+piece, (member, yes)) = chosen
  move_present(board, catalog, piece, witness(~Policy.AtlasMove, ~Roof.Query, ~Roof.at_move, Roof.Query{board, piece}, Moves.actions(piece), yes), member)

def origin_present(+board: Game.Board, +catalog: +List<Game.Piece>,
  chosen: Hit(~Nat, ~Frontier.CatalogView, ~Frontier.at_origin, Frontier.View{board, catalog}, Frontier.origins())) ->
  {Scan.any(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, catalog) == True{} : Bool}:
  (origin, (_, yes)) = chosen
  Proof.catalog_local_present(board, origin, catalog, yes)

def both(+left: Bool, +right: Bool, lr: {left == True{} : Bool} -> {right == True{} : Bool},
  rl: {right == True{} : Bool} -> {left == True{} : Bool}) -> {left == right : Bool}:
  match left right:
    case False{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: rl({==})
    case True{} False{}: Equal.sym(Bool, False{}, True{}, lr({==}))

def transpose_as(+board: Game.Board, +catalog: +List<Game.Piece>) ->
  {Frontier.transpose(board, catalog) == Scan.any(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, catalog) : Bool}:
  both(Frontier.transpose(board, catalog), Scan.any(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, catalog),
    yes => origin_present(board, catalog, witness(~Nat, ~Frontier.CatalogView, ~Frontier.at_origin,
      Frontier.View{board, catalog}, Frontier.origins(), yes)),
    yes => piece_present(board, catalog, witness(~Game.Piece, ~Game.Board, ~Roof.at_piece, board, catalog, yes)))

def Laws.codec_roof_frontier_transpose_exact(board):
  transpose_as(board, Game.pieces())
