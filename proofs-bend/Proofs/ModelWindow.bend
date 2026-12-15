import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelPlace.bend as MP
import ./ModelLanding.bend as ML

# The window of a move for the model bridge (Proofs/Model.bend, facts 1-2, 4-5).
#
# A model board stands for the ten column words `cub(board)` (`decode_cu`).
# `G.read_window` and `G.put_window` on those words are `M.read` and
# `M.write` on the columns (`read_cu`, `write_cu`), off-board fields being
# the empty column on both sides:
#
#   column 7   read   {h, i, j, floor}     write {P, Q, R, _}: R lands in j
#
# and `Fast.place` on the four words of a window is `M.place` at the
# model's landing row y = `M.base` (`window_place`): the shift is K - y
# (`ML.window_land`), each placed word is the word of `M.put` (`put_col`).

def cub(board: M.Board) -> G.Board:
  match board:
    case M.Board{a, b, c, d, e, f, g, h, i, j, rows}:
      G.Board{MC.cu(a), MC.cu(b), MC.cu(c), MC.cu(d), MC.cu(e), MC.cu(f), MC.cu(g), MC.cu(h), MC.cu(i), MC.cu(j)}

def cuw(w: M.W4) -> G.Window4:
  match w:
    case M.W4{a, b, c, d}: G.Window4{MC.cu(a), MC.cu(b), MC.cu(c), MC.cu(d)}

def board_eq(-x0: U32, -x1: U32, -x2: U32, -x3: U32, -x4: U32, -x5: U32, -x6: U32, -x7: U32, -x8: U32, -x9: U32,
  -y0: U32, -y1: U32, -y2: U32, -y3: U32, -y4: U32, -y5: U32, -y6: U32, -y7: U32, -y8: U32, -y9: U32,
  e0: {x0 == y0 : U32}, e1: {x1 == y1 : U32}, e2: {x2 == y2 : U32}, e3: {x3 == y3 : U32}, e4: {x4 == y4 : U32},
  e5: {x5 == y5 : U32}, e6: {x6 == y6 : U32}, e7: {x7 == y7 : U32}, e8: {x8 == y8 : U32}, e9: {x9 == y9 : U32}) ->
  {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{y0, y1, y2, y3, y4, y5, y6, y7, y8, y9} : G.Board}:
  %e0 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{_, y1, y2, y3, y4, y5, y6, y7, y8, y9} : G.Board}
  %e1 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, _, y2, y3, y4, y5, y6, y7, y8, y9} : G.Board}
  %e2 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, _, y3, y4, y5, y6, y7, y8, y9} : G.Board}
  %e3 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, _, y4, y5, y6, y7, y8, y9} : G.Board}
  %e4 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, x3, _, y5, y6, y7, y8, y9} : G.Board}
  %e5 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, x3, x4, _, y6, y7, y8, y9} : G.Board}
  %e6 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, x3, x4, x5, _, y7, y8, y9} : G.Board}
  %e7 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, x3, x4, x5, x6, _, y8, y9} : G.Board}
  %e8 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, x3, x4, x5, x6, x7, _, y9} : G.Board}
  %e9 : {G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, x9} == G.Board{x0, x1, x2, x3, x4, x5, x6, x7, x8, _} : G.Board}
  {==}

def window_eq(-x0: U32, -x1: U32, -x2: U32, -x3: U32, -y0: U32, -y1: U32, -y2: U32, -y3: U32,
  e0: {x0 == y0 : U32}, e1: {x1 == y1 : U32}, e2: {x2 == y2 : U32}, e3: {x3 == y3 : U32}) ->
  {G.Window4{x0, x1, x2, x3} == G.Window4{y0, y1, y2, y3} : G.Window4}:
  %e0 : {G.Window4{x0, x1, x2, x3} == G.Window4{_, y1, y2, y3} : G.Window4}
  %e1 : {G.Window4{x0, x1, x2, x3} == G.Window4{x0, _, y2, y3} : G.Window4}
  %e2 : {G.Window4{x0, x1, x2, x3} == G.Window4{x0, x1, _, y3} : G.Window4}
  %e3 : {G.Window4{x0, x1, x2, x3} == G.Window4{x0, x1, x2, _} : G.Window4}
  {==}

def word_eq(+col: M.Col) -> {M.word(col) == MC.cu(col) : U32}:
  MC.model_word_bits(col)

# ===========================================================================
# 1. Board words, read and write (facts 1-2)
# ===========================================================================

# Guarantees: the `G.Board` a model board decodes to is the ten column words `cu` of its columns, for every model board.
# Why it matters: the bridge works on `cu` words, whose bits are the model's cells.
law decode_cu:
  for board: M.Board
  {M.decode(board) == cub(board) : G.Board}

def decode_cu(board):
  match board:
    case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, rows}:
      board_eq(M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j),
        MC.cu(a), MC.cu(b), MC.cu(c), MC.cu(d), MC.cu(e), MC.cu(f), MC.cu(g), MC.cu(h), MC.cu(i), MC.cu(j),
        word_eq(a), word_eq(b), word_eq(c), word_eq(d), word_eq(e), word_eq(f), word_eq(g), word_eq(h), word_eq(i), word_eq(j))

# Guarantees: `G.read_window` of a model board's words is the words of `M.read`'s window, for every column (off-board fields are empty on both sides).
# Why it matters: fact 2 of the bridge; both sides drop the piece onto the same four columns.
law read_cu:
  for column: Nat
  for board: M.Board
  {G.read_window(column, cub(board)) == cuw(M.read(column, board)) : G.Window4}

def read_cu(column, board):
  match column board:
    case 0n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 1n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 2n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 3n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 4n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 5n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 6n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 7n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 8n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 9n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}
    case 10n+t M.Board{a, b, c, d, e, f, g, h, i, j, rows}: {==}

# Guarantees: `G.put_window` of a window's words into a model board's words is the words of `M.write`, for every column, board and window.
# Why it matters: fact 2 of the bridge; both sides write the placed window back into the same columns.
law write_cu:
  for column: Nat
  for board: M.Board
  for w: M.W4
  {G.put_window(column, cub(board), cuw(w)) == cub(M.write(column, board, w)) : G.Board}

def write_cu(column, board, w):
  match column board w:
    case 0n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 1n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 2n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 3n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 4n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 5n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 6n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 7n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 8n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 9n M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}
    case 10n+t M.Board{a, b, c, d, e, f, g, h, i, j, rows} M.W4{p, q, r, s}: {==}

# ---------------------------------------------------------------------------
# Order facts.

def le_max_l(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n k: A.zero_le(k)
    case 1n+x 0n: A.le_refl(1n+x)
    case 1n+x 1n+y: le_max_l(x, y)

def le_max_r(+a: Nat, +b: Nat) -> {Nat.is_le(b, Nat.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n k: A.le_refl(k)
    case 1n+x 0n: {==}
    case 1n+x 1n+y: le_max_r(x, y)

def max_le(+a: Nat, +b: Nat, +c: Nat, ac: {Nat.is_le(a, c) == True{} : Bool}, bc: {Nat.is_le(b, c) == True{} : Bool}) ->
  {Nat.is_le(Nat.max(a, b), c) == True{} : Bool}:
  match a b c:
    case 0n _ _: bc
    case 1n+x 0n _: ac
    case 1n+x 1n+y 0n: Empty.absurd({Nat.is_le(1n+Nat.max(x, y), 0n) == True{} : Bool}, A.false_true(ac))
    case 1n+x 1n+y 1n+z: max_le(x, y, z, ac, bc)

def sub_add_cancel(b: Nat, +K: Nat, +y: Nat) -> {Nat.sub(Nat.add(b, K), Nat.add(b, y)) == Nat.sub(K, y) : Nat}:
  match b:
    case 0n: {==}
    case 1n+c: sub_add_cancel(c, K, y)

def need_low(+b: Nat, +h: Nat, +y: Nat, e: {Nat.is_le(Nat.sub(h, b), y) == True{} : Bool}) -> {Nat.is_le(h, Nat.add(b, y)) == True{} : Bool}:
  match b h:
    case 0n 0n: A.zero_le(y)
    case 0n 1n+g: e
    case 1n+c 0n: A.zero_le(Nat.add(1n+c, y))
    case 1n+c 1n+g: need_low(c, g, y, e)

def le_add_l(b: Nat, +y: Nat, +K: Nat, e: {Nat.is_le(y, K) == True{} : Bool}) -> {Nat.is_le(Nat.add(b, y), Nat.add(b, K)) == True{} : Bool}:
  match b:
    case 0n: e
    case 1n+c: le_add_l(c, y, K, e)

def need_le20(+pc: M.PC, +col: M.Col, ok: {M.col_ok(col) == True{} : Bool}) -> {Nat.is_le(M.need(pc, col), 20n) == True{} : Bool}:
  match pc col:
    case M.Blank{} c: {==}
    case M.Cells{+b, n} M.Col{+h, holes}:
      A.le_trans(Nat.sub(h, b), h, 20n, A.sub_le(h, b), MC.and_l(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok))

# ---------------------------------------------------------------------------
# One placed column.

def put_blank(+kind: Fast.Col, +bits: U32, +shift: Nat, r: {ML.blank(kind) == True{} : Bool}) -> {Fast.put(kind, bits, shift) == bits : U32}:
  match kind:
    case Fast.Blank{}: {==}
    case Fast.C1000{}: Empty.absurd({Fast.put(Fast.C1000{}, bits, shift) == bits : U32}, A.false_true(r))
    case Fast.C1100{}: Empty.absurd({Fast.put(Fast.C1100{}, bits, shift) == bits : U32}, A.false_true(r))
    case Fast.C0100{}: Empty.absurd({Fast.put(Fast.C0100{}, bits, shift) == bits : U32}, A.false_true(r))
    case Fast.C1111{}: Empty.absurd({Fast.put(Fast.C1111{}, bits, shift) == bits : U32}, A.false_true(r))
    case Fast.C0110{}: Empty.absurd({Fast.put(Fast.C0110{}, bits, shift) == bits : U32}, A.false_true(r))
    case Fast.C1110{}: Empty.absurd({Fast.put(Fast.C1110{}, bits, shift) == bits : U32}, A.false_true(r))
    case Fast.C0010{}: Empty.absurd({Fast.put(Fast.C0010{}, bits, shift) == bits : U32}, A.false_true(r))

# The shift K - y read as the distance from the shape column's lowest cell.
def shift_eq(+kind: Fast.Col, +b: Nat, +K: Nat, +n: Nat, +y: Nat, r: {ML.rel(K, kind, M.Cells{b, n}) == True{} : Bool}) ->
  {Nat.sub(MP.kK(kind), Nat.add(b, y)) == Nat.sub(K, y) : Nat}:
  %ML.kk_r(kind, b, K, n, r) : {Nat.sub(_, Nat.add(b, y)) == Nat.sub(K, y) : Nat}
  sub_add_cancel(b, K, y)

def le_kk(+kind: Fast.Col, +b: Nat, +K: Nat, +n: Nat, +y: Nat, r: {ML.rel(K, kind, M.Cells{b, n}) == True{} : Bool},
  le: {Nat.is_le(Nat.add(b, y), Nat.add(b, K)) == True{} : Bool}) -> {Nat.is_le(Nat.add(b, y), MP.kK(kind)) == True{} : Bool}:
  %ML.kk_r(kind, b, K, n, r) : {Nat.is_le(Nat.add(b, y), _) == True{} : Bool}
  le

# Guarantees: on a column accepted by `M.col_ok`, `Fast.put` at shift K - y of a shape column related to a piece column is the word of `M.put` at landing row y, whenever y is at least the column's need and at most K.
# Why it matters: fact 5 of the bridge over a whole window column, blank columns included.
law put_col:
  for +K: Nat
  for +kind: Fast.Col
  for +pc: M.PC
  for +col: M.Col
  for +y: Nat
  for +r: {ML.rel(K, kind, pc) == True{} : Bool}
  for ok: {M.col_ok(col) == True{} : Bool}
  for ny: {Nat.is_le(M.need(pc, col), y) == True{} : Bool}
  for yk: {Nat.is_le(y, K) == True{} : Bool}
  {Fast.put(kind, MC.cu(col), Nat.sub(K, y)) == MC.cu(M.put(pc, y, col)) : U32}

def put_col(K, kind, pc, col, y, r, ok, ny, yk):
  match pc col:
    case M.Blank{} c: put_blank(kind, MC.cu(c), Nat.sub(K, y), r)
    case M.Cells{+b, +n} M.Col{+h, +holes}:
      %shift_eq(kind, b, K, n, y, r) : {Fast.put(kind, MC.cu(M.Col{h, holes}), _) == MC.cu(M.Col{Nat.add(n, Nat.add(b, y)), M.gap(Nat.sub(Nat.add(b, y), h), h, holes)}) : U32}
      %ML.kn_eq(kind, b, K, n, r) : {Fast.put(kind, MC.cu(M.Col{h, holes}), Nat.sub(MP.kK(kind), Nat.add(b, y))) == MC.cu(M.Col{Nat.add(_, Nat.add(b, y)), M.gap(Nat.sub(Nat.add(b, y), h), h, holes)}) : U32}
      MP.model_put_same(kind, h, holes, Nat.add(b, y), ML.solid_of(kind, b, K, n, r), need_low(b, h, y, ny),
        MC.and_r(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok), le_kk(kind, b, K, n, y, r, le_add_l(b, y, K, yk)))

def window_land_r(+K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC,
  +A1: M.Col, +B1: M.Col, +C1: M.Col, +D1: M.Col, +width: Nat, +tall: Nat, +cells: +List<Nat>,
  +kle: {Nat.is_le(K, 32n) == True{} : Bool},
  +rp: {ML.rel(K, p, P) == True{} : Bool}, +rq: {ML.rel(K, q, Q) == True{} : Bool}, +rr: {ML.rel(K, r, R) == True{} : Bool}, +rs: {ML.rel(K, s, S) == True{} : Bool},
  +oa: {M.col_ok(A1) == True{} : Bool}, +ob: {M.col_ok(B1) == True{} : Bool}, +oc: {M.col_ok(C1) == True{} : Bool}, +od: {M.col_ok(D1) == True{} : Bool},
  any: {ML.anchor(P, Q, R) == True{} : Bool}) ->
  {Nat.sub(K, M.base(M.W4{A1, B1, C1, D1}, M.Shape{P, Q, R, S, width, tall, cells}))
    == ML.min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))) : Nat}:
  Equal.sym(Nat, ML.min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))),
    Nat.sub(K, M.base(M.W4{A1, B1, C1, D1}, M.Shape{P, Q, R, S, width, tall, cells})),
    ML.window_land(K, p, q, r, s, P, Q, R, S, A1, B1, C1, D1, width, tall, cells, kle, rp, rq, rr, rs, oa, ob, oc, od, any))

# ===========================================================================
# 2. The placed window (facts 4-5)
# ===========================================================================

# Guarantees: on four columns accepted by `M.col_ok`, under related shape and piece columns with a lowest-cell column among the first three and 20 <= K <= 32, `Fast.place` on the window's words is the words of `M.place` at the model's landing row `M.base`.
# Why it matters: facts 4 and 5 of the bridge; the placed window of `Fast.play` is the model's placed window.
law window_place:
  for +K: Nat
  for +p: Fast.Col
  for +q: Fast.Col
  for +r: Fast.Col
  for +s: Fast.Col
  for +P: M.PC
  for +Q: M.PC
  for +R: M.PC
  for +S: M.PC
  for +A1: M.Col
  for +B1: M.Col
  for +C1: M.Col
  for +D1: M.Col
  for +width: Nat
  for +tall: Nat
  for +cells: +List<Nat>
  for +kle: {Nat.is_le(K, 32n) == True{} : Bool}
  for +k20: {Nat.is_le(20n, K) == True{} : Bool}
  for +rp: {ML.rel(K, p, P) == True{} : Bool}
  for +rq: {ML.rel(K, q, Q) == True{} : Bool}
  for +rr: {ML.rel(K, r, R) == True{} : Bool}
  for +rs: {ML.rel(K, s, S) == True{} : Bool}
  for +oa: {M.col_ok(A1) == True{} : Bool}
  for +ob: {M.col_ok(B1) == True{} : Bool}
  for +oc: {M.col_ok(C1) == True{} : Bool}
  for +od: {M.col_ok(D1) == True{} : Bool}
  for any: {ML.anchor(P, Q, R) == True{} : Bool}
  {Fast.place(cuw(M.W4{A1, B1, C1, D1}), p, q, r, s)
    == cuw(M.place(M.base(M.W4{A1, B1, C1, D1}, M.Shape{P, Q, R, S, width, tall, cells}), M.W4{A1, B1, C1, D1}, M.Shape{P, Q, R, S, width, tall, cells})) : G.Window4}

def window_place(K, p, q, r, s, P, Q, R, S, A1, B1, C1, D1, width, tall, cells, kle, k20, rp, rq, rr, rs, oa, ob, oc, od, any):
  +na = M.need(P, A1)
  +nb = M.need(Q, B1)
  +nc = M.need(R, C1)
  +nd = M.need(S, D1)
  +y = Nat.max(Nat.max(na, nb), Nat.max(nc, nd))
  +y20 = max_le(Nat.max(na, nb), Nat.max(nc, nd), 20n, max_le(na, nb, 20n, need_le20(P, A1, oa), need_le20(Q, B1, ob)), max_le(nc, nd, 20n, need_le20(R, C1, oc), need_le20(S, D1, od)))
  +yk = A.le_trans(y, 20n, K, y20, k20)
  +ya = A.le_trans(na, Nat.max(na, nb), y, le_max_l(na, nb), le_max_l(Nat.max(na, nb), Nat.max(nc, nd)))
  +yb = A.le_trans(nb, Nat.max(na, nb), y, le_max_r(na, nb), le_max_l(Nat.max(na, nb), Nat.max(nc, nd)))
  +yc = A.le_trans(nc, Nat.max(nc, nd), y, le_max_l(nc, nd), le_max_r(Nat.max(na, nb), Nat.max(nc, nd)))
  +yd = A.le_trans(nd, Nat.max(nc, nd), y, le_max_r(nc, nd), le_max_r(Nat.max(na, nb), Nat.max(nc, nd)))
  %window_land_r(K, p, q, r, s, P, Q, R, S, A1, B1, C1, D1, width, tall, cells, kle, rp, rq, rr, rs, oa, ob, oc, od, any) :
    {G.Window4{Fast.put(p, MC.cu(A1), _), Fast.put(q, MC.cu(B1), _), Fast.put(r, MC.cu(C1), _), Fast.put(s, MC.cu(D1), _)}
      == G.Window4{MC.cu(M.put(P, y, A1)), MC.cu(M.put(Q, y, B1)), MC.cu(M.put(R, y, C1)), MC.cu(M.put(S, y, D1))} : G.Window4}
  window_eq(Fast.put(p, MC.cu(A1), Nat.sub(K, y)), Fast.put(q, MC.cu(B1), Nat.sub(K, y)), Fast.put(r, MC.cu(C1), Nat.sub(K, y)), Fast.put(s, MC.cu(D1), Nat.sub(K, y)),
    MC.cu(M.put(P, y, A1)), MC.cu(M.put(Q, y, B1)), MC.cu(M.put(R, y, C1)), MC.cu(M.put(S, y, D1)),
    put_col(K, p, P, A1, y, rp, oa, ya, yk), put_col(K, q, Q, B1, y, rq, ob, yb, yk),
    put_col(K, r, R, C1, y, rr, oc, yc, yk), put_col(K, s, S, D1, y, rs, od, yd, yk))
