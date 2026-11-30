import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ../Tetris/State.bend as R
import ./Arithmetic.bend as A
import ./Loss.bend as Loss

def on_bits(+b31: Bool, +b30: Bool, +b29: Bool, +b28: Bool, +b27: Bool, +b26: Bool, +b25: Bool, +b24: Bool, +b23: Bool, +b22: Bool, +b21: Bool, +b20: Bool, +b19: Bool, +b18: Bool, +b17: Bool, +b16: Bool, +b15: Bool, +b14: Bool, +b13: Bool, +b12: Bool, +b11: Bool, +b10: Bool, +b9: Bool, +b8: Bool, +b7: Bool, +b6: Bool, +b5: Bool, +b4: Bool, +b3: Bool, +b2: Bool, +b1: Bool, +b0: Bool) ->
  {Nat.is_le(G.height(U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}), 20n) == Bool.not(R.above(U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}})) : Bool}:
  match b31 b30 b29 b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0:
    case True{} b30 b29 b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} True{} b29 b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} True{} b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} True{} b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} True{} b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} True{} b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} True{} b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} True{} b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} True{} b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{}: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{}: {==}

def ceiling(+column: U32) -> {Nat.is_le(G.height(column), 20n) == Bool.not(R.above(column)) : Bool}:
  match column:
    case U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}:
      on_bits(b31, b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def from_above(+column: U32, below: {R.above(column) == False{} : Bool}) -> {Nat.is_le(G.height(column), 20n) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_le(G.height(column), 20n), Bool.not(R.above(column)), ceiling(column)) : {_ == True{} : Bool}
  %Equal.sym(Bool, R.above(column), False{}, below) : {Bool.not(_) == True{} : Bool}
  {==}

def AllFalse(a: Bool, b: Bool, c: Bool, d: Bool, e: Bool, f: Bool, g: Bool, h: Bool, i: Bool, j: Bool) -> Type:
  {a == False{} : Bool} & {b == False{} : Bool} & {c == False{} : Bool} & {d == False{} : Bool} & {e == False{} : Bool} & {f == False{} : Bool} & {g == False{} : Bool} & {h == False{} : Bool} & {i == False{} : Bool} & {j == False{} : Bool}

def all_false(+a: Bool, +b: Bool, +c: Bool, +d: Bool, +e: Bool, +f: Bool, +g: Bool, +h: Bool, +i: Bool, +j: Bool, clear: {Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(a, b), c), d), e), f), g), h), i), j) == False{} : Bool}) -> AllFalse(a, b, c, d, e, f, g, h, i, j):
  match a b c d e f g h i j:
    case True{} b c d e f g h i j:
      Empty.absurd(AllFalse(True{}, b, c, d, e, f, g, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} True{} c d e f g h i j:
      Empty.absurd(AllFalse(False{}, True{}, c, d, e, f, g, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} True{} d e f g h i j:
      Empty.absurd(AllFalse(False{}, False{}, True{}, d, e, f, g, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} True{} e f g h i j:
      Empty.absurd(AllFalse(False{}, False{}, False{}, True{}, e, f, g, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} True{} f g h i j:
      Empty.absurd(AllFalse(False{}, False{}, False{}, False{}, True{}, f, g, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} False{} True{} g h i j:
      Empty.absurd(AllFalse(False{}, False{}, False{}, False{}, False{}, True{}, g, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} False{} False{} True{} h i j:
      Empty.absurd(AllFalse(False{}, False{}, False{}, False{}, False{}, False{}, True{}, h, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} False{} False{} False{} True{} i j:
      Empty.absurd(AllFalse(False{}, False{}, False{}, False{}, False{}, False{}, False{}, True{}, i, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} False{} False{} False{} False{} True{} j:
      Empty.absurd(AllFalse(False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, True{}, j), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} True{}:
      Empty.absurd(AllFalse(False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, True{}), A.false_true(Equal.sym(Bool, True{}, False{}, clear)))
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{}: ({==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==})

def Flags(board: G.Board) -> Type:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  AllFalse(R.above(a), R.above(b), R.above(c), R.above(d), R.above(e), R.above(f), R.above(g), R.above(h), R.above(i), R.above(j))

def from_flags(board: G.Board, flags: Flags(board)) -> P.Heights(board):
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      match flags:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (from_above(a, pa), from_above(b, pb), from_above(c, pc), from_above(d, pd), from_above(e, pe), from_above(f, pf), from_above(g, pg), from_above(h, ph), from_above(i, pi), from_above(j, pj))

def live_flags(+board: G.Board, live: {G.is_lost(board) == False{} : Bool}) -> Flags(board):
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      all_false(R.above(a), R.above(b), R.above(c), R.above(d), R.above(e),
        R.above(f), R.above(g), R.above(h), R.above(i), R.above(j),
        Equal.trans(Bool, R.overflow(G.Board{a, b, c, d, e, f, g, h, i, j}),
          G.is_lost(G.Board{a, b, c, d, e, f, g, h, i, j}), False{},
          Equal.sym(Bool, G.is_lost(G.Board{a, b, c, d, e, f, g, h, i, j}),
            R.overflow(G.Board{a, b, c, d, e, f, g, h, i, j}),
            Loss.ceiling(G.Board{a, b, c, d, e, f, g, h, i, j})), live))

def of_board(+board: G.Board, live: {G.is_lost(board) == False{} : Bool}) -> P.Heights(board):
  from_flags(board, live_flags(board, live))

def window(+column: Nat, +board: G.Board, heights: P.Heights(board)) -> P.WindowHeights(G.read_window(column, board)):
  match column board:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pa, pb, pc, pd)
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pb, pc, pd, pe)
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pc, pd, pe, pf)
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pd, pe, pf, pg)
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pe, pf, pg, ph)
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pf, pg, ph, pi)
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pg, ph, pi, pj)
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (ph, pi, pj, {==})
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pi, pj, {==}, {==})
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j}:
      match heights:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          (pj, {==}, {==}, {==})
    case 10n+p G.Board{a, b, c, d, e, f, g, h, i, j}: ({==}, {==}, {==}, {==})

def window_of_live(+column: Nat, +board: G.Board, live: {G.is_lost(board) == False{} : Bool}) -> P.WindowHeights(G.read_window(column, board)):
  window(column, board, of_board(board, live))
