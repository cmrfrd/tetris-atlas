import Base
import ./WordEquality.bend as WordEq
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ./Arithmetic.bend as A

def and_left(+a: Bool, b: Bool, proof: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case False{}: proof
    case True{}: {==}

def and_right(a: Bool, +b: Bool, proof: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case False{}: Empty.absurd({b == True{} : Bool}, A.false_true(proof))
    case True{}: proof

def and_assoc(+a: Bool, +b: Bool, +c: Bool) ->
  {Bool.and(a, Bool.and(b, c)) == Bool.and(Bool.and(a, b), c) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def cmp_equal_heads(+bit: Bool, +tail: Cmp) ->
  {Cmp.is_eq(Word.cmp.fin(bit, bit, tail)) == Cmp.is_eq(tail) : Bool}:
  match bit tail:
    case False{} LT{}: {==}
    case False{} EQ{}: {==}
    case False{} GT{}: {==}
    case True{} LT{}: {==}
    case True{} EQ{}: {==}
    case True{} GT{}: {==}

def cmp_different_heads(+bit: Bool, tail: Cmp) ->
  {Cmp.is_eq(Word.cmp.fin(bit, Bool.not(bit), tail)) == False{} : Bool}:
  match bit tail:
    case False{} LT{}: {==}
    case False{} EQ{}: {==}
    case False{} GT{}: {==}
    case True{} LT{}: {==}
    case True{} EQ{}: {==}
    case True{} GT{}: {==}

def same_tail(+bit: Bool, +tail: Cmp,
  same: {Cmp.is_eq(Word.cmp.fin(bit, bit, tail)) == True{} : Bool}) -> {Cmp.is_eq(tail) == True{} : Bool}:
  Equal.trans(Bool, Cmp.is_eq(tail), Cmp.is_eq(Word.cmp.fin(bit, bit, tail)), True{},
    Equal.sym(Bool, Cmp.is_eq(Word.cmp.fin(bit, bit, tail)), Cmp.is_eq(tail), cmp_equal_heads(bit, tail)), same)

def different_tail(+bit: Bool, +tail: Cmp,
  same: {Cmp.is_eq(Word.cmp.fin(bit, Bool.not(bit), tail)) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, Cmp.is_eq(Word.cmp.fin(bit, Bool.not(bit), tail)), True{},
    Equal.sym(Bool, Cmp.is_eq(Word.cmp.fin(bit, Bool.not(bit), tail)), False{}, cmp_different_heads(bit, tail)), same))

def word_sound(+n: Nat, +left: Word(n), +right: Word(n),
  same: {Cmp.is_eq(Word.cmp(n, left, right)) == True{} : Bool}) -> {left == right : Word(n)}:
  match n:
    case 0n:
      match left right:
        case WNil{} WNil{}: {==}
    case 1n+p:
      match left right:
        case WCon{False{}, +a} WCon{False{}, +b}:
          WordEq.cons(p, False{}, a, b, word_sound(p, a, b, same_tail(False{}, Word.cmp(p, a, b), same)))
        case WCon{True{}, +a} WCon{True{}, +b}:
          WordEq.cons(p, True{}, a, b, word_sound(p, a, b, same_tail(True{}, Word.cmp(p, a, b), same)))
        case WCon{False{}, +a} WCon{True{}, +b}:
          Empty.absurd({WCon{False{}, a} == WCon{True{}, b} : Word(1n+p)},
            different_tail(False{}, Word.cmp(p, a, b), same))
        case WCon{True{}, +a} WCon{False{}, +b}:
          Empty.absurd({WCon{True{}, a} == WCon{False{}, b} : Word(1n+p)},
            different_tail(True{}, Word.cmp(p, a, b), same))

def word_refl(+n: Nat, +word: Word(n)) -> {Cmp.is_eq(Word.cmp(n, word, word)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{+bit, +tail}:
          +order = Word.cmp(p, tail, tail)
          Equal.trans(Bool, Cmp.is_eq(Word.cmp.fin(bit, bit, order)), Cmp.is_eq(order), True{},
            cmp_equal_heads(bit, order), word_refl(p, tail))

def column_sound(+left: U32, +right: U32, same: {E.column_same(left, right) == True{} : Bool}) -> {left == right : U32}:
  match left right:
    case U32{a} U32{b}: WordEq.u32(a, b, word_sound(32n, a, b, same))

def column_refl(+value: U32) -> {E.column_same(value, value) == True{} : Bool}:
  match value:
    case U32{bits}: word_refl(32n, bits)

def board_sound(+left: G.Board, +right: G.Board, +same: {E.board_same(left, right) == True{} : Bool}) -> {left == right : G.Board}:
  match left right:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} G.Board{+p, +q, +r, +s, +t, +u, +v, +w, +x, +y}:
      +e0 = column_sound(a, p, and_left(E.column_same(a, p), Bool.and(E.column_same(b, q), Bool.and(E.column_same(c, r), Bool.and(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))))))))), same))
      +r0 = and_right(E.column_same(a, p), Bool.and(E.column_same(b, q), Bool.and(E.column_same(c, r), Bool.and(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))))))))), same)
      +e1 = column_sound(b, q, and_left(E.column_same(b, q), Bool.and(E.column_same(c, r), Bool.and(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})))))))), r0))
      +r1 = and_right(E.column_same(b, q), Bool.and(E.column_same(c, r), Bool.and(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})))))))), r0)
      +e2 = column_sound(c, r, and_left(E.column_same(c, r), Bool.and(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))))))), r1))
      +r2 = and_right(E.column_same(c, r), Bool.and(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))))))), r1)
      +e3 = column_sound(d, s, and_left(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})))))), r2))
      +r3 = and_right(E.column_same(d, s), Bool.and(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})))))), r2)
      +e4 = column_sound(e, t, and_left(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))))), r3))
      +r4 = and_right(E.column_same(e, t), Bool.and(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))))), r3)
      +e5 = column_sound(f, u, and_left(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})))), r4))
      +r5 = and_right(E.column_same(f, u), Bool.and(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})))), r4)
      +e6 = column_sound(g, v, and_left(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))), r5))
      +r6 = and_right(E.column_same(g, v), Bool.and(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}))), r5)
      +e7 = column_sound(h, w, and_left(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})), r6))
      +r7 = and_right(E.column_same(h, w), Bool.and(E.column_same(i, x), Bool.and(E.column_same(j, y), True{})), r6)
      +e8 = column_sound(i, x, and_left(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}), r7))
      +r8 = and_right(E.column_same(i, x), Bool.and(E.column_same(j, y), True{}), r7)
      +e9 = column_sound(j, y, and_left(E.column_same(j, y), True{}, r8))
      %e0 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{_, q, r, s, t, u, v, w, x, y} : G.Board}
      %e1 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, _, r, s, t, u, v, w, x, y} : G.Board}
      %e2 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, _, s, t, u, v, w, x, y} : G.Board}
      %e3 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, _, t, u, v, w, x, y} : G.Board}
      %e4 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, d, _, u, v, w, x, y} : G.Board}
      %e5 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, d, e, _, v, w, x, y} : G.Board}
      %e6 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, d, e, f, _, w, x, y} : G.Board}
      %e7 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, d, e, f, g, _, x, y} : G.Board}
      %e8 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, d, e, f, g, h, _, y} : G.Board}
      %e9 : {G.Board{a, b, c, d, e, f, g, h, i, j} == G.Board{a, b, c, d, e, f, g, h, i, _} : G.Board}
      {==}

def board_refl(+value: G.Board) -> {E.board_same(value, value) == True{} : Bool}:
  match value:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %Equal.sym(Bool, E.column_same(a, a), True{}, column_refl(a)) : {Bool.and(_, Bool.and(E.column_same(b, b), Bool.and(E.column_same(c, c), Bool.and(E.column_same(d, d), Bool.and(E.column_same(e, e), Bool.and(E.column_same(f, f), Bool.and(E.column_same(g, g), Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(b, b), True{}, column_refl(b)) : {Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(c, c), Bool.and(E.column_same(d, d), Bool.and(E.column_same(e, e), Bool.and(E.column_same(f, f), Bool.and(E.column_same(g, g), Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(c, c), True{}, column_refl(c)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(d, d), Bool.and(E.column_same(e, e), Bool.and(E.column_same(f, f), Bool.and(E.column_same(g, g), Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(d, d), True{}, column_refl(d)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(e, e), Bool.and(E.column_same(f, f), Bool.and(E.column_same(g, g), Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(e, e), True{}, column_refl(e)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(f, f), Bool.and(E.column_same(g, g), Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(f, f), True{}, column_refl(f)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(g, g), Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(g, g), True{}, column_refl(g)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(h, h), Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(h, h), True{}, column_refl(h)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(i, i), Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(i, i), True{}, column_refl(i)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(E.column_same(j, j), True{})))))))))) == True{} : Bool}
      %Equal.sym(Bool, E.column_same(j, j), True{}, column_refl(j)) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, True{})))))))))) == True{} : Bool}
      {==}

def state_sound(+left: G.State, +right: G.State, +same: {E.state_same(left, right) == True{} : Bool}) -> {left == right : G.State}:
  match left right:
    case G.State{+a, +am} G.State{+b, +bm}:
      +boards = board_sound(a, b, and_left(E.board_same(a, b), E.column_same(am, bm), same))
      +bags = column_sound(am, bm, and_right(E.board_same(a, b), E.column_same(am, bm), same))
      %boards : {G.State{a, am} == G.State{_, bm} : G.State}
      %bags : {G.State{a, am} == G.State{a, _} : G.State}
      {==}

def state_refl(+state: G.State) -> {E.state_same(state, state) == True{} : Bool}:
  match state:
    case G.State{+board, +bag}:
      %Equal.sym(Bool, E.board_same(board, board), True{}, board_refl(board)) : {Bool.and(_, E.column_same(bag, bag)) == True{} : Bool}
      column_refl(bag)

def state_complete(+left: G.State, +right: G.State, same: {left == right : G.State}) -> {E.state_same(left, right) == True{} : Bool}:
  %same : {E.state_same(left, _) == True{} : Bool}
  state_refl(left)
