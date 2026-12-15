import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelPlace.bend as MP

# Full rows after a placement, one row at a time (Proofs/Model.bend, fact 6).
#
# Row t of a column is empty (1) or filled (0); the piece puts c cells into
# row t of a window column, only on empty cells, so c <= e there. The
# placed row is full exactly when every column's cells fill its empties:
#
#   column     0 1 2 3 4 5 6 7 8 9        e: empties before   c: piece cells
#   e          0 0 1 1 0 0 1 0 0 0        full after  <=>  sum e <= sum c
#   c          0 0 1 1 0 0 0 0 0 0        (here 3 > 2: not full)
#
# because c <= e column by column (`fold`, `sum10`). So row t of the board
# `M.write(col, B, M.place(y, M.read(col, B), S))` is full exactly when
# `M.empties(t, B) <= pcw(S, y, t)`, the piece's cell count in row t
# (`row_full`). The ten-column chain and the cases of `col` are written
# out by the ignored generator artifacts/w1/bridge2/gen/gen_rows.py in the
# worker-1 worktree.

# The piece cells a piece column lays in row t when its piece lands at row y.
def cb(pc: M.PC, +y: Nat, +t: Nat) -> Nat:
  match pc:
    case M.Blank{}: 0n
    case M.Cells{+b, n}: Bool.pick(Nat, Bool.and(Nat.is_le(Nat.add(b, y), t), Nat.is_lt(t, Nat.add(Nat.add(b, y), n))), 1n, 0n)

def pcw(P: M.PC, Q: M.PC, R: M.PC, S: M.PC, +y: Nat, +t: Nat) -> Nat:
  Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), cb(S, y, t))))

def wok(w: M.W4) -> Bool:
  match w:
    case M.W4{a, b, c, d}: Bool.and(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d))))

def okneed(w: M.W4, P: M.PC, Q: M.PC, R: M.PC, S: M.PC, +y: Nat) -> Bool:
  match w:
    case M.W4{a, b, c, d}: Bool.and(Nat.is_le(M.need(P, a), y), Bool.and(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y))))

def blankpc(pc: M.PC) -> Bool:
  match pc:
    case M.Blank{}: True{}
    case M.Cells{b, n}: False{}

# Piece columns past the right wall are blank.
def fits(col: Nat, P: M.PC, Q: M.PC, R: M.PC, S: M.PC) -> Bool:
  match col:
    case 0n: True{}
    case 1n: True{}
    case 2n: True{}
    case 3n: True{}
    case 4n: True{}
    case 5n: True{}
    case 6n: True{}
    case 7n: blankpc(S)
    case 8n: Bool.and(blankpc(R), blankpc(S))
    case 9n: Bool.and(blankpc(Q), Bool.and(blankpc(R), blankpc(S)))
    case _: False{}

def e1(f: Bool) -> Nat:
  Bool.pick(Nat, f, 0n, 1n)

# ---------------------------------------------------------------------------
# Counting facts.

def not_le(+x: Nat, +c: Nat, le: {Nat.is_le(c, x) == True{} : Bool}) -> {Nat.is_le(1n+x, c) == False{} : Bool}:
  match x c:
    case _ 0n: {==}
    case 0n 1n+k: Empty.absurd({Nat.is_le(1n, 1n+k) == False{} : Bool}, A.false_true(le))
    case 1n+p 1n+k: not_le(p, k, le)

# With c <= e and C <= E: e + E <= c + C exactly when e <= c and E <= C.
def fold(+e: Nat, +c: Nat, +E: Nat, +C: Nat, ce: {Nat.is_le(c, e) == True{} : Bool}, ce2: {Nat.is_le(C, E) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(e, E), Nat.add(c, C)) == Bool.and(Nat.is_le(e, c), Nat.is_le(E, C)) : Bool}:
  match e c:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({Nat.is_le(E, Nat.add(1n+k, C)) == Bool.and(Nat.is_le(0n, 1n+k), Nat.is_le(E, C)) : Bool}, A.false_true(ce))
    case 1n+p 0n: not_le(Nat.add(p, E), C, A.le_trans(C, E, Nat.add(p, E), ce2, MP.le_add(p, E)))
    case 1n+p 1n+k: fold(p, k, E, C, ce, ce2)

def and_cong(-x1: Bool, -y1: Bool, -x2: Bool, -y2: Bool, e1: {x1 == y1 : Bool}, e2: {x2 == y2 : Bool}) ->
  {Bool.and(x1, x2) == Bool.and(y1, y2) : Bool}:
  %e1 : {Bool.and(x1, x2) == Bool.and(_, y2) : Bool}
  %e2 : {Bool.and(x1, x2) == Bool.and(x1, _) : Bool}
  {==}

# One more column in front of a row: g, G' the filled tests after, e, E the empties before, c, C the piece cells.
def fold_step(-g: Bool, -G1: Bool, +e: Nat, +c: Nat, +E: Nat, +C: Nat, ge: {g == Nat.is_le(e, c) : Bool}, ce: {Nat.is_le(c, e) == True{} : Bool},
  rest: {G1 == Nat.is_le(E, C) : Bool}, ce2: {Nat.is_le(C, E) == True{} : Bool}) ->
  {Bool.and(g, G1) == Nat.is_le(Nat.add(e, E), Nat.add(c, C)) : Bool}:
  Equal.trans(Bool, Bool.and(g, G1), Bool.and(Nat.is_le(e, c), Nat.is_le(E, C)), Nat.is_le(Nat.add(e, E), Nat.add(c, C)),
    and_cong(g, Nat.is_le(e, c), G1, Nat.is_le(E, C), ge, rest),
    Equal.sym(Bool, Nat.is_le(Nat.add(e, E), Nat.add(c, C)), Bool.and(Nat.is_le(e, c), Nat.is_le(E, C)), fold(e, c, E, C, ce, ce2)))


# Ten columns: the row is full after the drop exactly when its empties are at most its piece cells.
def sum10(+f0: Bool, +f1: Bool, +f2: Bool, +f3: Bool, +f4: Bool, +f5: Bool, +f6: Bool, +f7: Bool, +f8: Bool, +f9: Bool, -g0: Bool, -g1: Bool, -g2: Bool, -g3: Bool, -g4: Bool, -g5: Bool, -g6: Bool, -g7: Bool, -g8: Bool, -g9: Bool, +c0: Nat, +c1: Nat, +c2: Nat, +c3: Nat, +c4: Nat, +c5: Nat, +c6: Nat, +c7: Nat, +c8: Nat, +c9: Nat,
  h0: {g0 == Nat.is_le(e1(f0), c0) : Bool},
  h1: {g1 == Nat.is_le(e1(f1), c1) : Bool},
  h2: {g2 == Nat.is_le(e1(f2), c2) : Bool},
  h3: {g3 == Nat.is_le(e1(f3), c3) : Bool},
  h4: {g4 == Nat.is_le(e1(f4), c4) : Bool},
  h5: {g5 == Nat.is_le(e1(f5), c5) : Bool},
  h6: {g6 == Nat.is_le(e1(f6), c6) : Bool},
  h7: {g7 == Nat.is_le(e1(f7), c7) : Bool},
  h8: {g8 == Nat.is_le(e1(f8), c8) : Bool},
  h9: {g9 == Nat.is_le(e1(f9), c9) : Bool},
  +l0: {Nat.is_le(c0, e1(f0)) == True{} : Bool},
  +l1: {Nat.is_le(c1, e1(f1)) == True{} : Bool},
  +l2: {Nat.is_le(c2, e1(f2)) == True{} : Bool},
  +l3: {Nat.is_le(c3, e1(f3)) == True{} : Bool},
  +l4: {Nat.is_le(c4, e1(f4)) == True{} : Bool},
  +l5: {Nat.is_le(c5, e1(f5)) == True{} : Bool},
  +l6: {Nat.is_le(c6, e1(f6)) == True{} : Bool},
  +l7: {Nat.is_le(c7, e1(f7)) == True{} : Bool},
  +l8: {Nat.is_le(c8, e1(f8)) == True{} : Bool},
  +l9: {Nat.is_le(c9, e1(f9)) == True{} : Bool}) ->
  {Bool.and(g0, Bool.and(g1, Bool.and(g2, Bool.and(g3, Bool.and(g4, Bool.and(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9))))))))) == Nat.is_le(Nat.add(e1(f0), Nat.add(e1(f1), Nat.add(e1(f2), Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))))))))), Nat.add(c0, Nat.add(c1, Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))))))) : Bool}:
  +b9 = l9
  +b8 = A.add_bounds(c8, e1(f8), c9, e1(f9), l8, b9)
  +b7 = A.add_bounds(c7, e1(f7), Nat.add(c8, c9), Nat.add(e1(f8), e1(f9)), l7, b8)
  +b6 = A.add_bounds(c6, e1(f6), Nat.add(c7, Nat.add(c8, c9)), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))), l6, b7)
  +b5 = A.add_bounds(c5, e1(f5), Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))), l5, b6)
  +b4 = A.add_bounds(c4, e1(f4), Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))))), l4, b5)
  +b3 = A.add_bounds(c3, e1(f3), Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))))), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))))), l3, b4)
  +b2 = A.add_bounds(c2, e1(f2), Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))), Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))))))), l2, b3)
  +b1 = A.add_bounds(c1, e1(f1), Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))))))), Nat.add(e1(f2), Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))))))), l1, b2)
  +b0 = A.add_bounds(c0, e1(f0), Nat.add(c1, Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))))), Nat.add(e1(f1), Nat.add(e1(f2), Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))))))))), l0, b1)
  +r9 = h9
  +r8 = fold_step(g8, g9, e1(f8), c8, e1(f9), c9, h8, l8, r9, b9)
  +r7 = fold_step(g7, Bool.and(g8, g9), e1(f7), c7, Nat.add(e1(f8), e1(f9)), Nat.add(c8, c9), h7, l7, r8, b8)
  +r6 = fold_step(g6, Bool.and(g7, Bool.and(g8, g9)), e1(f6), c6, Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))), Nat.add(c7, Nat.add(c8, c9)), h6, l6, r7, b7)
  +r5 = fold_step(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9))), e1(f5), c5, Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))), Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))), h5, l5, r6, b6)
  +r4 = fold_step(g4, Bool.and(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9)))), e1(f4), c4, Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))))), Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))), h4, l4, r5, b5)
  +r3 = fold_step(g3, Bool.and(g4, Bool.and(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9))))), e1(f3), c3, Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))))), Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))))), h3, l3, r4, b4)
  +r2 = fold_step(g2, Bool.and(g3, Bool.and(g4, Bool.and(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9)))))), e1(f2), c2, Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))))))), Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))), h2, l2, r3, b3)
  +r1 = fold_step(g1, Bool.and(g2, Bool.and(g3, Bool.and(g4, Bool.and(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9))))))), e1(f1), c1, Nat.add(e1(f2), Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9)))))))), Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))))))), h1, l1, r2, b2)
  +r0 = fold_step(g0, Bool.and(g1, Bool.and(g2, Bool.and(g3, Bool.and(g4, Bool.and(g5, Bool.and(g6, Bool.and(g7, Bool.and(g8, g9)))))))), e1(f0), c0, Nat.add(e1(f1), Nat.add(e1(f2), Nat.add(e1(f3), Nat.add(e1(f4), Nat.add(e1(f5), Nat.add(e1(f6), Nat.add(e1(f7), Nat.add(e1(f8), e1(f9))))))))), Nat.add(c1, Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))))), h0, l0, r1, b1)
  r0

# ---------------------------------------------------------------------------
# One column of a row.

def bool_same(+f: Bool) -> {f == Nat.is_le(e1(f), 0n) : Bool}:
  match f:
    case True{}: {==}
    case False{}: {==}

def bool_or(+f: Bool, +cell: Bool, imp: {cell == True{} : Bool} -> {f == False{} : Bool}) ->
  {Bool.or(f, cell) == Nat.is_le(e1(f), Bool.pick(Nat, cell, 1n, 0n)) : Bool}:
  match f cell:
    case True{} True{}: Empty.absurd({True{} == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, imp({==}))))
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def le_pick(+f: Bool, +cell: Bool, imp: {cell == True{} : Bool} -> {f == False{} : Bool}) ->
  {Nat.is_le(Bool.pick(Nat, cell, 1n, 0n), e1(f)) == True{} : Bool}:
  match f cell:
    case True{} True{}: Empty.absurd({Nat.is_le(1n, 0n) == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, imp({==}))))
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# A piece cell lies on an empty cell: at or above the landing row, so at or above the column top.
def on_empty(+t: Nat, +h: Nat, +holes: +List<Nat>, +low: Nat, +n: Nat, hl: {Nat.is_le(h, low) == True{} : Bool},
  e: {Bool.and(Nat.is_le(low, t), Nat.is_lt(t, Nat.add(low, n))) == True{} : Bool}) -> {M.filled(t, M.Col{h, holes}) == False{} : Bool}:
  MC.filled_low(h, t, holes, A.le_trans(h, low, t, hl, MC.and_l(Nat.is_le(low, t), Nat.is_lt(t, Nat.add(low, n)), e)))

def ok_holes(+h: Nat, +holes: +List<Nat>, ok: {M.col_ok(M.Col{h, holes}) == True{} : Bool}) -> {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}:
  MC.and_r(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok)

def need_low(+b: Nat, +h: Nat, +y: Nat, e: {Nat.is_le(Nat.sub(h, b), y) == True{} : Bool}) -> {Nat.is_le(h, Nat.add(b, y)) == True{} : Bool}:
  match b h:
    case 0n 0n: A.zero_le(y)
    case 0n 1n+g: e
    case 1n+c 0n: A.zero_le(Nat.add(1n+c, y))
    case 1n+c 1n+g: need_low(c, g, y, e)

# Guarantees: row t of a column after `M.put` at landing row y is filled exactly when its emptiness before is at most the piece's cells there, for a column accepted by `M.col_ok` and y at least its need.
# Why it matters: the per-column step of fact 6 of the bridge.
law col_row:
  for +pc: M.PC
  for +y: Nat
  for +col: M.Col
  for +t: Nat
  for ok: {M.col_ok(col) == True{} : Bool}
  for ny: {Nat.is_le(M.need(pc, col), y) == True{} : Bool}
  {M.filled(t, M.put(pc, y, col)) == Nat.is_le(e1(M.filled(t, col)), cb(pc, y, t)) : Bool}

def col_row(pc, y, col, t, ok, ny):
  match pc col:
    case M.Blank{} c: bool_same(M.filled(t, c))
    case M.Cells{+b, +n} M.Col{+h, +holes}:
      +hl = need_low(b, h, y, ny)
      %MP.put_bit(t, h, holes, Nat.add(b, y), n, hl, ok_holes(h, holes, ok)) : {_ == Nat.is_le(e1(M.filled(t, M.Col{h, holes})), Bool.pick(Nat, Bool.and(Nat.is_le(Nat.add(b, y), t), Nat.is_lt(t, Nat.add(Nat.add(b, y), n))), 1n, 0n)) : Bool}
      bool_or(M.filled(t, M.Col{h, holes}), Bool.and(Nat.is_le(Nat.add(b, y), t), Nat.is_lt(t, Nat.add(Nat.add(b, y), n))),
        e => on_empty(t, h, holes, Nat.add(b, y), n, hl, e))

def col_le(+pc: M.PC, +y: Nat, +col: M.Col, +t: Nat, ny: {Nat.is_le(M.need(pc, col), y) == True{} : Bool}) ->
  {Nat.is_le(cb(pc, y, t), e1(M.filled(t, col))) == True{} : Bool}:
  match pc col:
    case M.Blank{} c: A.zero_le(e1(M.filled(t, c)))
    case M.Cells{+b, +n} M.Col{+h, +holes}:
      le_pick(M.filled(t, M.Col{h, holes}), Bool.and(Nat.is_le(Nat.add(b, y), t), Nat.is_lt(t, Nat.add(Nat.add(b, y), n))),
        e => on_empty(t, h, holes, Nat.add(b, y), n, need_low(b, h, y, ny), e))

def okw_a(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, ok: {wok(M.W4{a, b, c, d}) == True{} : Bool}) -> {M.col_ok(a) == True{} : Bool}:
  MC.and_l(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d))), ok)

def okw_b(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, ok: {wok(M.W4{a, b, c, d}) == True{} : Bool}) -> {M.col_ok(b) == True{} : Bool}:
  MC.and_l(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d)), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d))), ok))

def okw_c(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, ok: {wok(M.W4{a, b, c, d}) == True{} : Bool}) -> {M.col_ok(c) == True{} : Bool}:
  MC.and_l(M.col_ok(c), M.col_ok(d), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d)), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d))), ok)))

def okw_d(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, ok: {wok(M.W4{a, b, c, d}) == True{} : Bool}) -> {M.col_ok(d) == True{} : Bool}:
  MC.and_r(M.col_ok(c), M.col_ok(d), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d)), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d))), ok)))

def nd_a(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, e: {okneed(M.W4{a, b, c, d}, P, Q, R, S, y) == True{} : Bool}) -> {Nat.is_le(M.need(P, a), y) == True{} : Bool}:
  MC.and_l(Nat.is_le(M.need(P, a), y), Bool.and(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y))), e)

def nd_b(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, e: {okneed(M.W4{a, b, c, d}, P, Q, R, S, y) == True{} : Bool}) -> {Nat.is_le(M.need(Q, b), y) == True{} : Bool}:
  MC.and_l(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y)),
    MC.and_r(Nat.is_le(M.need(P, a), y), Bool.and(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y))), e))

def nd_c(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, e: {okneed(M.W4{a, b, c, d}, P, Q, R, S, y) == True{} : Bool}) -> {Nat.is_le(M.need(R, c), y) == True{} : Bool}:
  MC.and_l(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y),
    MC.and_r(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y)),
      MC.and_r(Nat.is_le(M.need(P, a), y), Bool.and(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y))), e)))

def nd_d(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, e: {okneed(M.W4{a, b, c, d}, P, Q, R, S, y) == True{} : Bool}) -> {Nat.is_le(M.need(S, d), y) == True{} : Bool}:
  MC.and_r(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y),
    MC.and_r(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y)),
      MC.and_r(Nat.is_le(M.need(P, a), y), Bool.and(Nat.is_le(M.need(Q, b), y), Bool.and(Nat.is_le(M.need(R, c), y), Nat.is_le(M.need(S, d), y))), e)))


def row_at0(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{a, b, c, d}) == True{} : Bool}, +ny: {okneed(M.W4{a, b, c, d}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{M.put(P, y, a), M.put(Q, y, b), M.put(R, y, c), M.put(S, y, d), e, f, g, h, i, j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), Nat.add(cb(S, y, t), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, M.put(P, y, a)),
    M.filled(t, M.put(Q, y, b)),
    M.filled(t, M.put(R, y, c)),
    M.filled(t, M.put(S, y, d)),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    col_row(P, y, a, t, okw_a(a, b, c, d, ok), nd_a(a, b, c, d, P, Q, R, S, y, ny)),
    col_row(Q, y, b, t, okw_b(a, b, c, d, ok), nd_b(a, b, c, d, P, Q, R, S, y, ny)),
    col_row(R, y, c, t, okw_c(a, b, c, d, ok), nd_c(a, b, c, d, P, Q, R, S, y, ny)),
    col_row(S, y, d, t, okw_d(a, b, c, d, ok), nd_d(a, b, c, d, P, Q, R, S, y, ny)),
    bool_same(M.filled(t, e)),
    bool_same(M.filled(t, f)),
    bool_same(M.filled(t, g)),
    bool_same(M.filled(t, h)),
    bool_same(M.filled(t, i)),
    bool_same(M.filled(t, j)),
    col_le(P, y, a, t, nd_a(a, b, c, d, P, Q, R, S, y, ny)),
    col_le(Q, y, b, t, nd_b(a, b, c, d, P, Q, R, S, y, ny)),
    col_le(R, y, c, t, nd_c(a, b, c, d, P, Q, R, S, y, ny)),
    col_le(S, y, d, t, nd_d(a, b, c, d, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, e))),
    A.zero_le(e1(M.filled(t, f))),
    A.zero_le(e1(M.filled(t, g))),
    A.zero_le(e1(M.filled(t, h))),
    A.zero_le(e1(M.filled(t, i))),
    A.zero_le(e1(M.filled(t, j))))

def row_at1(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{b, c, d, e}) == True{} : Bool}, +ny: {okneed(M.W4{b, c, d, e}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, M.put(P, y, b), M.put(Q, y, c), M.put(R, y, d), M.put(S, y, e), f, g, h, i, j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), Nat.add(cb(S, y, t), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, M.put(P, y, b)),
    M.filled(t, M.put(Q, y, c)),
    M.filled(t, M.put(R, y, d)),
    M.filled(t, M.put(S, y, e)),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    0n,
    0n,
    0n,
    0n,
    0n,
    bool_same(M.filled(t, a)),
    col_row(P, y, b, t, okw_a(b, c, d, e, ok), nd_a(b, c, d, e, P, Q, R, S, y, ny)),
    col_row(Q, y, c, t, okw_b(b, c, d, e, ok), nd_b(b, c, d, e, P, Q, R, S, y, ny)),
    col_row(R, y, d, t, okw_c(b, c, d, e, ok), nd_c(b, c, d, e, P, Q, R, S, y, ny)),
    col_row(S, y, e, t, okw_d(b, c, d, e, ok), nd_d(b, c, d, e, P, Q, R, S, y, ny)),
    bool_same(M.filled(t, f)),
    bool_same(M.filled(t, g)),
    bool_same(M.filled(t, h)),
    bool_same(M.filled(t, i)),
    bool_same(M.filled(t, j)),
    A.zero_le(e1(M.filled(t, a))),
    col_le(P, y, b, t, nd_a(b, c, d, e, P, Q, R, S, y, ny)),
    col_le(Q, y, c, t, nd_b(b, c, d, e, P, Q, R, S, y, ny)),
    col_le(R, y, d, t, nd_c(b, c, d, e, P, Q, R, S, y, ny)),
    col_le(S, y, e, t, nd_d(b, c, d, e, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, f))),
    A.zero_le(e1(M.filled(t, g))),
    A.zero_le(e1(M.filled(t, h))),
    A.zero_le(e1(M.filled(t, i))),
    A.zero_le(e1(M.filled(t, j))))

def row_at2(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{c, d, e, f}) == True{} : Bool}, +ny: {okneed(M.W4{c, d, e, f}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, M.put(P, y, c), M.put(Q, y, d), M.put(R, y, e), M.put(S, y, f), g, h, i, j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), Nat.add(cb(S, y, t), Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, M.put(P, y, c)),
    M.filled(t, M.put(Q, y, d)),
    M.filled(t, M.put(R, y, e)),
    M.filled(t, M.put(S, y, f)),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    0n,
    0n,
    0n,
    0n,
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    col_row(P, y, c, t, okw_a(c, d, e, f, ok), nd_a(c, d, e, f, P, Q, R, S, y, ny)),
    col_row(Q, y, d, t, okw_b(c, d, e, f, ok), nd_b(c, d, e, f, P, Q, R, S, y, ny)),
    col_row(R, y, e, t, okw_c(c, d, e, f, ok), nd_c(c, d, e, f, P, Q, R, S, y, ny)),
    col_row(S, y, f, t, okw_d(c, d, e, f, ok), nd_d(c, d, e, f, P, Q, R, S, y, ny)),
    bool_same(M.filled(t, g)),
    bool_same(M.filled(t, h)),
    bool_same(M.filled(t, i)),
    bool_same(M.filled(t, j)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    col_le(P, y, c, t, nd_a(c, d, e, f, P, Q, R, S, y, ny)),
    col_le(Q, y, d, t, nd_b(c, d, e, f, P, Q, R, S, y, ny)),
    col_le(R, y, e, t, nd_c(c, d, e, f, P, Q, R, S, y, ny)),
    col_le(S, y, f, t, nd_d(c, d, e, f, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, g))),
    A.zero_le(e1(M.filled(t, h))),
    A.zero_le(e1(M.filled(t, i))),
    A.zero_le(e1(M.filled(t, j))))

def row_at3(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{d, e, f, g}) == True{} : Bool}, +ny: {okneed(M.W4{d, e, f, g}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, M.put(P, y, d), M.put(Q, y, e), M.put(R, y, f), M.put(S, y, g), h, i, j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), Nat.add(cb(S, y, t), Nat.add(0n, Nat.add(0n, 0n)))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, M.put(P, y, d)),
    M.filled(t, M.put(Q, y, e)),
    M.filled(t, M.put(R, y, f)),
    M.filled(t, M.put(S, y, g)),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    0n,
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    0n,
    0n,
    0n,
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    col_row(P, y, d, t, okw_a(d, e, f, g, ok), nd_a(d, e, f, g, P, Q, R, S, y, ny)),
    col_row(Q, y, e, t, okw_b(d, e, f, g, ok), nd_b(d, e, f, g, P, Q, R, S, y, ny)),
    col_row(R, y, f, t, okw_c(d, e, f, g, ok), nd_c(d, e, f, g, P, Q, R, S, y, ny)),
    col_row(S, y, g, t, okw_d(d, e, f, g, ok), nd_d(d, e, f, g, P, Q, R, S, y, ny)),
    bool_same(M.filled(t, h)),
    bool_same(M.filled(t, i)),
    bool_same(M.filled(t, j)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    col_le(P, y, d, t, nd_a(d, e, f, g, P, Q, R, S, y, ny)),
    col_le(Q, y, e, t, nd_b(d, e, f, g, P, Q, R, S, y, ny)),
    col_le(R, y, f, t, nd_c(d, e, f, g, P, Q, R, S, y, ny)),
    col_le(S, y, g, t, nd_d(d, e, f, g, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, h))),
    A.zero_le(e1(M.filled(t, i))),
    A.zero_le(e1(M.filled(t, j))))

def row_at4(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{e, f, g, h}) == True{} : Bool}, +ny: {okneed(M.W4{e, f, g, h}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, M.put(P, y, e), M.put(Q, y, f), M.put(R, y, g), M.put(S, y, h), i, j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), Nat.add(cb(S, y, t), Nat.add(0n, 0n)))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, M.put(P, y, e)),
    M.filled(t, M.put(Q, y, f)),
    M.filled(t, M.put(R, y, g)),
    M.filled(t, M.put(S, y, h)),
    M.filled(t, i),
    M.filled(t, j),
    0n,
    0n,
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    0n,
    0n,
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    bool_same(M.filled(t, d)),
    col_row(P, y, e, t, okw_a(e, f, g, h, ok), nd_a(e, f, g, h, P, Q, R, S, y, ny)),
    col_row(Q, y, f, t, okw_b(e, f, g, h, ok), nd_b(e, f, g, h, P, Q, R, S, y, ny)),
    col_row(R, y, g, t, okw_c(e, f, g, h, ok), nd_c(e, f, g, h, P, Q, R, S, y, ny)),
    col_row(S, y, h, t, okw_d(e, f, g, h, ok), nd_d(e, f, g, h, P, Q, R, S, y, ny)),
    bool_same(M.filled(t, i)),
    bool_same(M.filled(t, j)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    A.zero_le(e1(M.filled(t, d))),
    col_le(P, y, e, t, nd_a(e, f, g, h, P, Q, R, S, y, ny)),
    col_le(Q, y, f, t, nd_b(e, f, g, h, P, Q, R, S, y, ny)),
    col_le(R, y, g, t, nd_c(e, f, g, h, P, Q, R, S, y, ny)),
    col_le(S, y, h, t, nd_d(e, f, g, h, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, i))),
    A.zero_le(e1(M.filled(t, j))))

def row_at5(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{f, g, h, i}) == True{} : Bool}, +ny: {okneed(M.W4{f, g, h, i}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, e, M.put(P, y, f), M.put(Q, y, g), M.put(R, y, h), M.put(S, y, i), j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), Nat.add(cb(S, y, t), 0n)))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, M.put(P, y, f)),
    M.filled(t, M.put(Q, y, g)),
    M.filled(t, M.put(R, y, h)),
    M.filled(t, M.put(S, y, i)),
    M.filled(t, j),
    0n,
    0n,
    0n,
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    0n,
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    bool_same(M.filled(t, d)),
    bool_same(M.filled(t, e)),
    col_row(P, y, f, t, okw_a(f, g, h, i, ok), nd_a(f, g, h, i, P, Q, R, S, y, ny)),
    col_row(Q, y, g, t, okw_b(f, g, h, i, ok), nd_b(f, g, h, i, P, Q, R, S, y, ny)),
    col_row(R, y, h, t, okw_c(f, g, h, i, ok), nd_c(f, g, h, i, P, Q, R, S, y, ny)),
    col_row(S, y, i, t, okw_d(f, g, h, i, ok), nd_d(f, g, h, i, P, Q, R, S, y, ny)),
    bool_same(M.filled(t, j)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    A.zero_le(e1(M.filled(t, d))),
    A.zero_le(e1(M.filled(t, e))),
    col_le(P, y, f, t, nd_a(f, g, h, i, P, Q, R, S, y, ny)),
    col_le(Q, y, g, t, nd_b(f, g, h, i, P, Q, R, S, y, ny)),
    col_le(R, y, h, t, nd_c(f, g, h, i, P, Q, R, S, y, ny)),
    col_le(S, y, i, t, nd_d(f, g, h, i, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, j))))

def row_at6(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{g, h, i, j}) == True{} : Bool}, +ny: {okneed(M.W4{g, h, i, j}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, e, f, M.put(P, y, g), M.put(Q, y, h), M.put(R, y, i), M.put(S, y, j), rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), cb(S, y, t))))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, M.put(P, y, g)),
    M.filled(t, M.put(Q, y, h)),
    M.filled(t, M.put(R, y, i)),
    M.filled(t, M.put(S, y, j)),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    cb(S, y, t),
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    bool_same(M.filled(t, d)),
    bool_same(M.filled(t, e)),
    bool_same(M.filled(t, f)),
    col_row(P, y, g, t, okw_a(g, h, i, j, ok), nd_a(g, h, i, j, P, Q, R, S, y, ny)),
    col_row(Q, y, h, t, okw_b(g, h, i, j, ok), nd_b(g, h, i, j, P, Q, R, S, y, ny)),
    col_row(R, y, i, t, okw_c(g, h, i, j, ok), nd_c(g, h, i, j, P, Q, R, S, y, ny)),
    col_row(S, y, j, t, okw_d(g, h, i, j, ok), nd_d(g, h, i, j, P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    A.zero_le(e1(M.filled(t, d))),
    A.zero_le(e1(M.filled(t, e))),
    A.zero_le(e1(M.filled(t, f))),
    col_le(P, y, g, t, nd_a(g, h, i, j, P, Q, R, S, y, ny)),
    col_le(Q, y, h, t, nd_b(g, h, i, j, P, Q, R, S, y, ny)),
    col_le(R, y, i, t, nd_c(g, h, i, j, P, Q, R, S, y, ny)),
    col_le(S, y, j, t, nd_d(g, h, i, j, P, Q, R, S, y, ny)))

def row_at7(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{h, i, j, M.floor()}) == True{} : Bool}, +ny: {okneed(M.W4{h, i, j, M.floor()}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, e, f, g, M.put(P, y, h), M.put(Q, y, i), M.put(R, y, j), rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), cb(R, y, t))))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, M.put(P, y, h)),
    M.filled(t, M.put(Q, y, i)),
    M.filled(t, M.put(R, y, j)),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    cb(R, y, t),
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    bool_same(M.filled(t, d)),
    bool_same(M.filled(t, e)),
    bool_same(M.filled(t, f)),
    bool_same(M.filled(t, g)),
    col_row(P, y, h, t, okw_a(h, i, j, M.floor(), ok), nd_a(h, i, j, M.floor(), P, Q, R, S, y, ny)),
    col_row(Q, y, i, t, okw_b(h, i, j, M.floor(), ok), nd_b(h, i, j, M.floor(), P, Q, R, S, y, ny)),
    col_row(R, y, j, t, okw_c(h, i, j, M.floor(), ok), nd_c(h, i, j, M.floor(), P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    A.zero_le(e1(M.filled(t, d))),
    A.zero_le(e1(M.filled(t, e))),
    A.zero_le(e1(M.filled(t, f))),
    A.zero_le(e1(M.filled(t, g))),
    col_le(P, y, h, t, nd_a(h, i, j, M.floor(), P, Q, R, S, y, ny)),
    col_le(Q, y, i, t, nd_b(h, i, j, M.floor(), P, Q, R, S, y, ny)),
    col_le(R, y, j, t, nd_c(h, i, j, M.floor(), P, Q, R, S, y, ny)))

def row_at8(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{i, j, M.floor(), M.floor()}) == True{} : Bool}, +ny: {okneed(M.W4{i, j, M.floor(), M.floor()}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, M.put(P, y, i), M.put(Q, y, j), rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(cb(P, y, t), cb(Q, y, t))))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, M.put(P, y, i)),
    M.filled(t, M.put(Q, y, j)),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    cb(P, y, t),
    cb(Q, y, t),
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    bool_same(M.filled(t, d)),
    bool_same(M.filled(t, e)),
    bool_same(M.filled(t, f)),
    bool_same(M.filled(t, g)),
    bool_same(M.filled(t, h)),
    col_row(P, y, i, t, okw_a(i, j, M.floor(), M.floor(), ok), nd_a(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny)),
    col_row(Q, y, j, t, okw_b(i, j, M.floor(), M.floor(), ok), nd_b(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    A.zero_le(e1(M.filled(t, d))),
    A.zero_le(e1(M.filled(t, e))),
    A.zero_le(e1(M.filled(t, f))),
    A.zero_le(e1(M.filled(t, g))),
    A.zero_le(e1(M.filled(t, h))),
    col_le(P, y, i, t, nd_a(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny)),
    col_le(Q, y, j, t, nd_b(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny)))

def row_at9(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {wok(M.W4{j, M.floor(), M.floor(), M.floor()}) == True{} : Bool}, +ny: {okneed(M.W4{j, M.floor(), M.floor(), M.floor()}, P, Q, R, S, y) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, M.put(P, y, j), rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, cb(P, y, t))))))))))) : Bool}:
  sum10(M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, j),
    M.filled(t, a),
    M.filled(t, b),
    M.filled(t, c),
    M.filled(t, d),
    M.filled(t, e),
    M.filled(t, f),
    M.filled(t, g),
    M.filled(t, h),
    M.filled(t, i),
    M.filled(t, M.put(P, y, j)),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    cb(P, y, t),
    bool_same(M.filled(t, a)),
    bool_same(M.filled(t, b)),
    bool_same(M.filled(t, c)),
    bool_same(M.filled(t, d)),
    bool_same(M.filled(t, e)),
    bool_same(M.filled(t, f)),
    bool_same(M.filled(t, g)),
    bool_same(M.filled(t, h)),
    bool_same(M.filled(t, i)),
    col_row(P, y, j, t, okw_a(j, M.floor(), M.floor(), M.floor(), ok), nd_a(j, M.floor(), M.floor(), M.floor(), P, Q, R, S, y, ny)),
    A.zero_le(e1(M.filled(t, a))),
    A.zero_le(e1(M.filled(t, b))),
    A.zero_le(e1(M.filled(t, c))),
    A.zero_le(e1(M.filled(t, d))),
    A.zero_le(e1(M.filled(t, e))),
    A.zero_le(e1(M.filled(t, f))),
    A.zero_le(e1(M.filled(t, g))),
    A.zero_le(e1(M.filled(t, h))),
    A.zero_le(e1(M.filled(t, i))),
    col_le(P, y, j, t, nd_a(j, M.floor(), M.floor(), M.floor(), P, Q, R, S, y, ny)))

def row7(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +ok: {wok(M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}, +ny: {okneed(M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, ft: {blankpc(S) == True{} : Bool}) ->
  {M.full(t, M.write(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, R, S, y, t)) : Bool}:
  match S:
    case M.Blank{}:
      %Equal.sym(Nat, Nat.add(cb(R, y, t), 0n), cb(R, y, t), A.add_zero(cb(R, y, t))) : {M.full(t, M.write(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, M.Blank{}, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), _))) : Bool}
      row_at7(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, M.Blank{}, y, t, ok, ny)
    case M.Cells{bb, nn}: Empty.absurd({M.full(t, M.write(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, M.Cells{bb, nn}, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, R, M.Cells{bb, nn}, y, t)) : Bool}, A.false_true(ft))

def row8(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +ok: {wok(M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}, +ny: {okneed(M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, ft: {Bool.and(blankpc(R), blankpc(S)) == True{} : Bool}) ->
  {M.full(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, R, S, y, t)) : Bool}:
  match R S:
    case M.Blank{} M.Blank{}:
      %Equal.sym(Nat, Nat.add(cb(Q, y, t), 0n), cb(Q, y, t), A.add_zero(cb(Q, y, t))) : {M.full(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, M.Blank{}, M.Blank{}, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), _)) : Bool}
      row_at8(a, b, c, d, e, f, g, h, i, j, rows, P, Q, M.Blank{}, M.Blank{}, y, t, ok, ny)
    case M.Blank{} M.Cells{bb, nn}: Empty.absurd({M.full(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, M.Blank{}, M.Cells{bb, nn}, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, M.Blank{}, M.Cells{bb, nn}, y, t)) : Bool}, A.false_true(ft))
    case M.Cells{bb, nn} s2: Empty.absurd({M.full(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, M.Cells{bb, nn}, s2, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, M.Cells{bb, nn}, s2, y, t)) : Bool}, A.false_true(ft))

def row9(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +ok: {wok(M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}, +ny: {okneed(M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, ft: {Bool.and(blankpc(Q), Bool.and(blankpc(R), blankpc(S))) == True{} : Bool}) ->
  {M.full(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, R, S, y, t)) : Bool}:
  match Q R S:
    case M.Blank{} M.Blank{} M.Blank{}:
      %Equal.sym(Nat, Nat.add(cb(P, y, t), 0n), cb(P, y, t), A.add_zero(cb(P, y, t))) : {M.full(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Blank{}, M.Blank{}, M.Blank{}, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _) : Bool}
      row_at9(a, b, c, d, e, f, g, h, i, j, rows, P, M.Blank{}, M.Blank{}, M.Blank{}, y, t, ok, ny)
    case M.Blank{} M.Blank{} M.Cells{bb, nn}: Empty.absurd({M.full(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Blank{}, M.Blank{}, M.Cells{bb, nn}, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, M.Blank{}, M.Blank{}, M.Cells{bb, nn}, y, t)) : Bool}, A.false_true(ft))
    case M.Blank{} M.Cells{bb, nn} s2: Empty.absurd({M.full(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Blank{}, M.Cells{bb, nn}, s2, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, M.Blank{}, M.Cells{bb, nn}, s2, y, t)) : Bool}, A.false_true(ft))
    case M.Cells{bb, nn} r2 s2: Empty.absurd({M.full(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Cells{bb, nn}, r2, s2, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, M.Cells{bb, nn}, r2, s2, y, t)) : Bool}, A.false_true(ft))

# ===========================================================================
# 1. Full rows after a placement (fact 6, the board side)
# ===========================================================================

# Guarantees: on window columns accepted by `M.col_ok`, a landing row y at least each window column's need and piece columns past the wall blank, row t of the placed board is full exactly when the old board's empties in row t are at most the piece's cells there, for every row t.
# Why it matters: fact 6 of the bridge, the board side; with the row list of `M.normal` it gives the rows `M.fill` reports full.
law row_full:
  for +col: Nat
  for +a: M.Col
  for +b: M.Col
  for +c: M.Col
  for +d: M.Col
  for +e: M.Col
  for +f: M.Col
  for +g: M.Col
  for +h: M.Col
  for +i: M.Col
  for +j: M.Col
  for +rows: +List<Nat>
  for +P: M.PC
  for +Q: M.PC
  for +R: M.PC
  for +S: M.PC
  for +width: Nat
  for +tall: Nat
  for +cells: +List<Nat>
  for +y: Nat
  for +t: Nat
  for +ok: {wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}
  for +ny: {okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}
  for ft: {fits(col, P, Q, R, S) == True{} : Bool}
  {M.full(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, R, S, y, t)) : Bool}

def row_full(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft):
  match col:
    case 0n:
      %A.add_zero(cb(S, y, t)) : {M.full(t, M.write(0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), _)))) : Bool}
      row_at0(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 1n:
      %A.add_zero(cb(S, y, t)) : {M.full(t, M.write(1n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(1n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), _)))) : Bool}
      row_at1(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 2n:
      %A.add_zero(cb(S, y, t)) : {M.full(t, M.write(2n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(2n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), _)))) : Bool}
      row_at2(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 3n:
      %A.add_zero(cb(S, y, t)) : {M.full(t, M.write(3n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(3n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), _)))) : Bool}
      row_at3(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 4n:
      %A.add_zero(cb(S, y, t)) : {M.full(t, M.write(4n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(4n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), _)))) : Bool}
      row_at4(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 5n:
      %A.add_zero(cb(S, y, t)) : {M.full(t, M.write(5n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(5n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.add(cb(P, y, t), Nat.add(cb(Q, y, t), Nat.add(cb(R, y, t), _)))) : Bool}
      row_at5(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 6n: row_at6(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 7n: row7(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)
    case 8n: row8(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)
    case 9n: row9(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)
    case 10n+u: Empty.absurd({M.full(t, M.write((10n+u), M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read((10n+u), M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), pcw(P, Q, R, S, y, t)) : Bool}, A.false_true(ft))

# Guarantees: a row of a model board is full exactly when its empties are at most 0, for every board and row.
# Why it matters: a row the piece does not reach keeps the fullness it had, which `M.normal` rules out.
law full_empties:
  for +a: M.Col
  for +b: M.Col
  for +c: M.Col
  for +d: M.Col
  for +e: M.Col
  for +f: M.Col
  for +g: M.Col
  for +h: M.Col
  for +i: M.Col
  for +j: M.Col
  for +rows: +List<Nat>
  for +t: Nat
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), 0n) : Bool}

def full_empties(a, b, c, d, e, f, g, h, i, j, rows, t):
  sum10(M.filled(t, a), M.filled(t, b), M.filled(t, c), M.filled(t, d), M.filled(t, e), M.filled(t, f), M.filled(t, g), M.filled(t, h), M.filled(t, i), M.filled(t, j), M.filled(t, a), M.filled(t, b), M.filled(t, c), M.filled(t, d), M.filled(t, e), M.filled(t, f), M.filled(t, g), M.filled(t, h), M.filled(t, i), M.filled(t, j), 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n,
    bool_same(M.filled(t, a)), bool_same(M.filled(t, b)), bool_same(M.filled(t, c)), bool_same(M.filled(t, d)), bool_same(M.filled(t, e)), bool_same(M.filled(t, f)), bool_same(M.filled(t, g)), bool_same(M.filled(t, h)), bool_same(M.filled(t, i)), bool_same(M.filled(t, j)),
    A.zero_le(e1(M.filled(t, a))), A.zero_le(e1(M.filled(t, b))), A.zero_le(e1(M.filled(t, c))), A.zero_le(e1(M.filled(t, d))), A.zero_le(e1(M.filled(t, e))), A.zero_le(e1(M.filled(t, f))), A.zero_le(e1(M.filled(t, g))), A.zero_le(e1(M.filled(t, h))), A.zero_le(e1(M.filled(t, i))), A.zero_le(e1(M.filled(t, j))))
