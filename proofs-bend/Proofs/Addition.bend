import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Subset.bend as Subset
import ./Arithmetic.bend as A
import ./Merge.bend as Merge
import ./Collision.bend as Collision
import ./Horizontal.bend as Horizontal

def word(+n: Nat, +left: Word(n), +right: Word(n), disjoint: {Word.and(n, left, right) == Word.zero(n) : Word(n)}) ->
  {C.count(n, Word.or(n, left, right)) == Nat.add(C.count(n, left), C.count(n, right)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match left right:
        case WCon{False{}, at} WCon{False{}, bt}:
          word(p, at, bt, Equal.cong(Word(1n+p), Word(p), value => Subset.tail(p, value), Word.and(1n+p, WCon{False{}, at}, WCon{False{}, bt}), Word.zero(1n+p), disjoint))
        case WCon{False{}, at} WCon{True{}, bt}:
          Equal.trans(Nat, 1n+C.count(p, Word.or(p, at, bt)), 1n+Nat.add(C.count(p, at), C.count(p, bt)), Nat.add(C.count(p, at), 1n+C.count(p, bt)),
            Equal.cong(Nat, Nat, value => 1n+value, C.count(p, Word.or(p, at, bt)), Nat.add(C.count(p, at), C.count(p, bt)), word(p, at, bt, Equal.cong(Word(1n+p), Word(p), value => Subset.tail(p, value), Word.and(1n+p, WCon{False{}, at}, WCon{True{}, bt}), Word.zero(1n+p), disjoint))), Equal.sym(Nat, Nat.add(C.count(p, at), 1n+C.count(p, bt)), 1n+Nat.add(C.count(p, at), C.count(p, bt)), A.add_succ(C.count(p, at), C.count(p, bt))))
        case WCon{True{}, at} WCon{False{}, bt}:
          Equal.cong(Nat, Nat, value => 1n+value, C.count(p, Word.or(p, at, bt)), Nat.add(C.count(p, at), C.count(p, bt)), word(p, at, bt, Equal.cong(Word(1n+p), Word(p), value => Subset.tail(p, value), Word.and(1n+p, WCon{True{}, at}, WCon{False{}, bt}), Word.zero(1n+p), disjoint)))
        case WCon{True{}, at} WCon{True{}, bt}:
          Empty.absurd({C.count(1n+p, Word.or(1n+p, WCon{True{}, at}, WCon{True{}, bt})) == Nat.add(C.count(1n+p, WCon{True{}, at}), C.count(1n+p, WCon{True{}, bt})) : Nat},
            A.false_true(Equal.sym(Bool, True{}, False{}, Equal.cong(Word(1n+p), Bool, value => C.bit(1n+p, value, 0n), Word.and(1n+p, WCon{True{}, at}, WCon{True{}, bt}), Word.zero(1n+p), disjoint))))

def column(+left: U32, +right: U32, disjoint: {U32.and(left, right) == 0 : U32}) ->
  {C.column_count(U32.or(left, right)) == Nat.add(C.column_count(left), C.column_count(right)) : Nat}:
  match left right:
    case U32{a} U32{b}:
      word(32n, a, b, Equal.cong(U32, Word(32n), value => Subset.bits(value), U32.and(U32{a}, U32{b}), 0, disjoint))

type PairCount is Data:
  PairCount{left: Nat, right: Nat}

def left_sum(pairs: +List<PairCount>) -> Nat:
  match pairs:
    case Nil{}: 0n
    case Con{PairCount{left, right}, tail}: Nat.add(left, left_sum(tail))

def right_sum(pairs: +List<PairCount>) -> Nat:
  match pairs:
    case Nil{}: 0n
    case Con{PairCount{left, right}, tail}: Nat.add(right, right_sum(tail))

def both_sum(pairs: +List<PairCount>) -> Nat:
  match pairs:
    case Nil{}: 0n
    case Con{PairCount{left, right}, tail}: Nat.add(Nat.add(left, right), both_sum(tail))

def regroup(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  Equal.trans(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))), Nat.add(Nat.add(a, c), Nat.add(b, d)),
    A.add_assoc(a, b, Nat.add(c, d)),
    Equal.trans(Nat, Nat.add(a, Nat.add(b, Nat.add(c, d))), Nat.add(a, Nat.add(c, Nat.add(b, d))), Nat.add(Nat.add(a, c), Nat.add(b, d)),
      Equal.cong(Nat, Nat, value => Nat.add(a, value), Nat.add(b, Nat.add(c, d)), Nat.add(c, Nat.add(b, d)), A.add_swap(b, c, d)),
      Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))), A.add_assoc(a, c, Nat.add(b, d)))))

def sums(+pairs: +List<PairCount>) -> {both_sum(pairs) == Nat.add(left_sum(pairs), right_sum(pairs)) : Nat}:
  match pairs:
    case Nil{}: {==}
    case Con{PairCount{+a, +b}, +tail}:
      Equal.trans(Nat, Nat.add(Nat.add(a, b), both_sum(tail)), Nat.add(Nat.add(a, b), Nat.add(left_sum(tail), right_sum(tail))),
        Nat.add(Nat.add(a, left_sum(tail)), Nat.add(b, right_sum(tail))),
        Equal.cong(Nat, Nat, value => Nat.add(Nat.add(a, b), value), both_sum(tail), Nat.add(left_sum(tail), right_sum(tail)), sums(tail)),
        regroup(a, b, left_sum(tail), right_sum(tail)))

def board_union(+left: G.Board, +right: G.Board, disjoint: P.BoardDisjoint(left, right)) ->
  {C.total(P.or_board(left, right)) == Nat.add(C.total(left), C.total(right)) : Nat}:
  match left right:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Board{+p, +q, +r, +s, +t, +u, +v, +w, +x, +y}:
      (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9) = disjoint
      %Equal.sym(Nat, C.column_count(U32.or(a, p)), Nat.add(C.column_count(a), C.column_count(p)), column(a, p, d0)) :
        {Nat.add(_, Nat.add(C.column_count(U32.or(b, q)), Nat.add(C.column_count(U32.or(c, r)), Nat.add(C.column_count(U32.or(d, s)), Nat.add(C.column_count(U32.or(e, t)), Nat.add(C.column_count(U32.or(f, u)), Nat.add(C.column_count(U32.or(g, v)), Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(b, q)), Nat.add(C.column_count(b), C.column_count(q)), column(b, q, d1)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(_, Nat.add(C.column_count(U32.or(c, r)), Nat.add(C.column_count(U32.or(d, s)), Nat.add(C.column_count(U32.or(e, t)), Nat.add(C.column_count(U32.or(f, u)), Nat.add(C.column_count(U32.or(g, v)), Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(c, r)), Nat.add(C.column_count(c), C.column_count(r)), column(c, r, d2)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(_, Nat.add(C.column_count(U32.or(d, s)), Nat.add(C.column_count(U32.or(e, t)), Nat.add(C.column_count(U32.or(f, u)), Nat.add(C.column_count(U32.or(g, v)), Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(d, s)), Nat.add(C.column_count(d), C.column_count(s)), column(d, s, d3)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(_, Nat.add(C.column_count(U32.or(e, t)), Nat.add(C.column_count(U32.or(f, u)), Nat.add(C.column_count(U32.or(g, v)), Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(e, t)), Nat.add(C.column_count(e), C.column_count(t)), column(e, t, d4)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(Nat.add(C.column_count(d), C.column_count(s)), Nat.add(_, Nat.add(C.column_count(U32.or(f, u)), Nat.add(C.column_count(U32.or(g, v)), Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(f, u)), Nat.add(C.column_count(f), C.column_count(u)), column(f, u, d5)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(Nat.add(C.column_count(d), C.column_count(s)), Nat.add(Nat.add(C.column_count(e), C.column_count(t)), Nat.add(_, Nat.add(C.column_count(U32.or(g, v)), Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(g, v)), Nat.add(C.column_count(g), C.column_count(v)), column(g, v, d6)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(Nat.add(C.column_count(d), C.column_count(s)), Nat.add(Nat.add(C.column_count(e), C.column_count(t)), Nat.add(Nat.add(C.column_count(f), C.column_count(u)), Nat.add(_, Nat.add(C.column_count(U32.or(h, w)), Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(h, w)), Nat.add(C.column_count(h), C.column_count(w)), column(h, w, d7)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(Nat.add(C.column_count(d), C.column_count(s)), Nat.add(Nat.add(C.column_count(e), C.column_count(t)), Nat.add(Nat.add(C.column_count(f), C.column_count(u)), Nat.add(Nat.add(C.column_count(g), C.column_count(v)), Nat.add(_, Nat.add(C.column_count(U32.or(i, x)), Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(i, x)), Nat.add(C.column_count(i), C.column_count(x)), column(i, x, d8)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(Nat.add(C.column_count(d), C.column_count(s)), Nat.add(Nat.add(C.column_count(e), C.column_count(t)), Nat.add(Nat.add(C.column_count(f), C.column_count(u)), Nat.add(Nat.add(C.column_count(g), C.column_count(v)), Nat.add(Nat.add(C.column_count(h), C.column_count(w)), Nat.add(_, Nat.add(C.column_count(U32.or(j, y)), 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      %Equal.sym(Nat, C.column_count(U32.or(j, y)), Nat.add(C.column_count(j), C.column_count(y)), column(j, y, d9)) :
        {Nat.add(Nat.add(C.column_count(a), C.column_count(p)), Nat.add(Nat.add(C.column_count(b), C.column_count(q)), Nat.add(Nat.add(C.column_count(c), C.column_count(r)), Nat.add(Nat.add(C.column_count(d), C.column_count(s)), Nat.add(Nat.add(C.column_count(e), C.column_count(t)), Nat.add(Nat.add(C.column_count(f), C.column_count(u)), Nat.add(Nat.add(C.column_count(g), C.column_count(v)), Nat.add(Nat.add(C.column_count(h), C.column_count(w)), Nat.add(Nat.add(C.column_count(i), C.column_count(x)), Nat.add(_, 0n)))))))))) == Nat.add(C.total(G.Board{a, b, c, d, e, f, g, h, i, j}), C.total(G.Board{p, q, r, s, t, u, v, w, x, y})) : Nat}
      sums([PairCount{C.column_count(a), C.column_count(p)}, PairCount{C.column_count(b), C.column_count(q)}, PairCount{C.column_count(c), C.column_count(r)}, PairCount{C.column_count(d), C.column_count(s)}, PairCount{C.column_count(e), C.column_count(t)}, PairCount{C.column_count(f), C.column_count(u)}, PairCount{C.column_count(g), C.column_count(v)}, PairCount{C.column_count(h), C.column_count(w)}, PairCount{C.column_count(i), C.column_count(x)}, PairCount{C.column_count(j), C.column_count(y)}])

def added_four(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  live: {G.is_lost(board) == False{} : Bool},
  valid: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool}) ->
  {C.total(G.merge(board, G.shape(piece, rotation), column)) == Nat.add(C.total(board), 4n) : Nat}:
  +shape = G.shape(piece, rotation)
  +shift = P.landing_shift(G.read_window(column, board), shape)
  +sprite = P.sprite_board(shape, column, shift)
  Equal.trans(Nat, C.total(G.merge(board, shape, column)), C.total(P.or_board(board, sprite)), Nat.add(C.total(board), 4n),
    Equal.cong(G.Board, Nat, value => C.total(value), G.merge(board, shape, column), P.or_board(board, sprite), Merge.actual(board, shape, column)),
    Equal.trans(Nat, C.total(P.or_board(board, sprite)), Nat.add(C.total(board), C.total(sprite)), Nat.add(C.total(board), 4n),
      board_union(board, sprite, Collision.actual(board, piece, rotation, column, live)),
      Equal.cong(Nat, Nat, value => Nat.add(C.total(board), value), C.total(sprite), 4n, Horizontal.actual(G.read_window(column, board), piece, rotation, column, valid))))
