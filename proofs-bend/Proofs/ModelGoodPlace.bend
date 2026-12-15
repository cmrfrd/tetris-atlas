import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelRows.bend as MR
import ./ModelFull.bend as MFu
import ./ModelLoss.bend as MLo
import ./ModelTopOut.bend as MT
import ./ModelWet.bend as MWt

# The placed board of a move, row by row and column by column, for the
# invariant a model replay keeps (Proofs/ModelGood.bend).
#
# A piece cell lands only on an empty cell (`MR.col_row`, `MR.col_le`), so
# in every column the cells after the drop plus the piece's cells equal the
# cells before; summed over the ten columns (`add10`), row t of the placed
# board has the old row's empties less the piece's cells (`emp_placed`):
#
#   column      0 1 2 3 4 5 6 7 8 9
#   empty before  1 1 1 0 0 1 1 0 0 1      7
#   piece cells   1 1 0 0 0 0 0 0 0 0      2
#   empty after   0 0 1 0 0 1 1 0 0 1      5 = 7 - 2
#
# Every placed column also has a filled top cell (`wok_placed`, from
# `MT.wok_put`). The column cases are written out by the ignored generator
# artifacts/w1/replay/gen/gen_place.py in the worker-1 worktree.

# One column: cells after plus piece cells equal cells before (as empties).
def col_add(+f: Bool, -g: Bool, +c: Nat, h: {g == Nat.is_le(MR.e1(f), c) : Bool}, l: {Nat.is_le(c, MR.e1(f)) == True{} : Bool}) ->
  {Nat.add(MR.e1(g), c) == MR.e1(f) : Nat}:
  match f c:
    case True{} 0n:
      %Equal.sym(Bool, g, True{}, h) : {Nat.add(MR.e1(_), 0n) == 0n : Nat}
      {==}
    case True{} 1n+k: Empty.absurd({Nat.add(MR.e1(g), 1n+k) == 0n : Nat}, A.false_true(l))
    case False{} 0n:
      %Equal.sym(Bool, g, False{}, h) : {Nat.add(MR.e1(_), 0n) == 1n : Nat}
      {==}
    case False{} 1n:
      %Equal.sym(Bool, g, True{}, h) : {Nat.add(MR.e1(_), 1n) == 1n : Nat}
      {==}
    case False{} 2n+k: Empty.absurd({Nat.add(MR.e1(g), 2n+k) == 1n : Nat}, A.false_true(l))

def succ_cong(-a: Nat, -b: Nat, e: {a == b : Nat}) -> {1n+a == 1n+b : Nat}:
  Equal.cong(Nat, Nat, v => 1n+v, a, b, e)

def swap(+X: Nat, +c: Nat, +C: Nat) -> {Nat.add(X, Nat.add(c, C)) == Nat.add(c, Nat.add(X, C)) : Nat}:
  match X:
    case 0n: {==}
    case 1n+ +p:
      Equal.trans(Nat, 1n+Nat.add(p, Nat.add(c, C)), 1n+Nat.add(c, Nat.add(p, C)), Nat.add(c, 1n+Nat.add(p, C)),
        succ_cong(Nat.add(p, Nat.add(c, C)), Nat.add(c, Nat.add(p, C)), swap(p, c, C)),
        Equal.sym(Nat, Nat.add(c, 1n+Nat.add(p, C)), 1n+Nat.add(c, Nat.add(p, C)), A.add_succ(c, Nat.add(p, C))))

def add_pair(+x: Nat, +X: Nat, +c: Nat, +C: Nat) -> {Nat.add(Nat.add(x, X), Nat.add(c, C)) == Nat.add(Nat.add(x, c), Nat.add(X, C)) : Nat}:
  match x:
    case 0n: swap(X, c, C)
    case 1n+ +p: succ_cong(Nat.add(Nat.add(p, X), Nat.add(c, C)), Nat.add(Nat.add(p, c), Nat.add(X, C)), add_pair(p, X, c, C))

def add_cong(-a: Nat, -b: Nat, -c: Nat, -d: Nat, e1: {a == b : Nat}, e2: {c == d : Nat}) -> {Nat.add(a, c) == Nat.add(b, d) : Nat}:
  %e1 : {Nat.add(a, c) == Nat.add(_, d) : Nat}
  %e2 : {Nat.add(a, c) == Nat.add(a, _) : Nat}
  {==}

# One more column in front: x + c = e and X + C = E give (x + X) + (c + C) = e + E.
def add_step(+x: Nat, +X: Nat, +c: Nat, +C: Nat, -e: Nat, -E: Nat, h1: {Nat.add(x, c) == e : Nat}, h2: {Nat.add(X, C) == E : Nat}) ->
  {Nat.add(Nat.add(x, X), Nat.add(c, C)) == Nat.add(e, E) : Nat}:
  Equal.trans(Nat, Nat.add(Nat.add(x, X), Nat.add(c, C)), Nat.add(Nat.add(x, c), Nat.add(X, C)), Nat.add(e, E),
    add_pair(x, X, c, C), add_cong(Nat.add(x, c), e, Nat.add(X, C), E, h1, h2))

# Ten columns: the row's empties after plus the piece's cells equal its empties before.
def add10(+x0: Nat, +x1: Nat, +x2: Nat, +x3: Nat, +x4: Nat, +x5: Nat, +x6: Nat, +x7: Nat, +x8: Nat, +x9: Nat, +c0: Nat, +c1: Nat, +c2: Nat, +c3: Nat, +c4: Nat, +c5: Nat, +c6: Nat, +c7: Nat, +c8: Nat, +c9: Nat, -e0: Nat, -e1: Nat, -e2: Nat, -e3: Nat, -e4: Nat, -e5: Nat, -e6: Nat, -e7: Nat, -e8: Nat, -e9: Nat,
  h0: {Nat.add(x0, c0) == e0 : Nat}, h1: {Nat.add(x1, c1) == e1 : Nat}, h2: {Nat.add(x2, c2) == e2 : Nat}, h3: {Nat.add(x3, c3) == e3 : Nat}, h4: {Nat.add(x4, c4) == e4 : Nat}, h5: {Nat.add(x5, c5) == e5 : Nat}, h6: {Nat.add(x6, c6) == e6 : Nat}, h7: {Nat.add(x7, c7) == e7 : Nat}, h8: {Nat.add(x8, c8) == e8 : Nat}, h9: {Nat.add(x9, c9) == e9 : Nat}) ->
  {Nat.add(Nat.add(x0, Nat.add(x1, Nat.add(x2, Nat.add(x3, Nat.add(x4, Nat.add(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9))))))))), Nat.add(c0, Nat.add(c1, Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))))))) == Nat.add(e0, Nat.add(e1, Nat.add(e2, Nat.add(e3, Nat.add(e4, Nat.add(e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9))))))))) : Nat}:
  +r9 = h9
  +r8 = add_step(x8, x9, c8, c9, e8, e9, h8, r9)
  +r7 = add_step(x7, Nat.add(x8, x9), c7, Nat.add(c8, c9), e7, Nat.add(e8, e9), h7, r8)
  +r6 = add_step(x6, Nat.add(x7, Nat.add(x8, x9)), c6, Nat.add(c7, Nat.add(c8, c9)), e6, Nat.add(e7, Nat.add(e8, e9)), h6, r7)
  +r5 = add_step(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9))), c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))), e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9))), h5, r6)
  +r4 = add_step(x4, Nat.add(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9)))), c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))), e4, Nat.add(e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9)))), h4, r5)
  +r3 = add_step(x3, Nat.add(x4, Nat.add(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9))))), c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))))), e3, Nat.add(e4, Nat.add(e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9))))), h3, r4)
  +r2 = add_step(x2, Nat.add(x3, Nat.add(x4, Nat.add(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9)))))), c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))), e2, Nat.add(e3, Nat.add(e4, Nat.add(e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9)))))), h2, r3)
  +r1 = add_step(x1, Nat.add(x2, Nat.add(x3, Nat.add(x4, Nat.add(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9))))))), c1, Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9))))))), e1, Nat.add(e2, Nat.add(e3, Nat.add(e4, Nat.add(e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9))))))), h1, r2)
  +r0 = add_step(x0, Nat.add(x1, Nat.add(x2, Nat.add(x3, Nat.add(x4, Nat.add(x5, Nat.add(x6, Nat.add(x7, Nat.add(x8, x9)))))))), c0, Nat.add(c1, Nat.add(c2, Nat.add(c3, Nat.add(c4, Nat.add(c5, Nat.add(c6, Nat.add(c7, Nat.add(c8, c9)))))))), e0, Nat.add(e1, Nat.add(e2, Nat.add(e3, Nat.add(e4, Nat.add(e5, Nat.add(e6, Nat.add(e7, Nat.add(e8, e9)))))))), h0, r1)
  r0

def emp_at0(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{a, b, c, d}) == True{} : Bool}, +ny: {MR.okneed(M.W4{a, b, c, d}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{M.put(P, y, a), M.put(Q, y, b), M.put(R, y, c), M.put(S, y, d), e, f, g, h, i, j, rows}), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), Nat.add(MR.cb(S, y, t), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, M.put(P, y, a))),
    MR.e1(M.filled(t, M.put(Q, y, b))),
    MR.e1(M.filled(t, M.put(R, y, c))),
    MR.e1(M.filled(t, M.put(S, y, d))),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    col_add(M.filled(t, a), M.filled(t, M.put(P, y, a)), MR.cb(P, y, t), MR.col_row(P, y, a, t, MR.okw_a(a, b, c, d, ok), MR.nd_a(a, b, c, d, P, Q, R, S, y, ny)), MR.col_le(P, y, a, t, MR.nd_a(a, b, c, d, P, Q, R, S, y, ny))),
    col_add(M.filled(t, b), M.filled(t, M.put(Q, y, b)), MR.cb(Q, y, t), MR.col_row(Q, y, b, t, MR.okw_b(a, b, c, d, ok), MR.nd_b(a, b, c, d, P, Q, R, S, y, ny)), MR.col_le(Q, y, b, t, MR.nd_b(a, b, c, d, P, Q, R, S, y, ny))),
    col_add(M.filled(t, c), M.filled(t, M.put(R, y, c)), MR.cb(R, y, t), MR.col_row(R, y, c, t, MR.okw_c(a, b, c, d, ok), MR.nd_c(a, b, c, d, P, Q, R, S, y, ny)), MR.col_le(R, y, c, t, MR.nd_c(a, b, c, d, P, Q, R, S, y, ny))),
    col_add(M.filled(t, d), M.filled(t, M.put(S, y, d)), MR.cb(S, y, t), MR.col_row(S, y, d, t, MR.okw_d(a, b, c, d, ok), MR.nd_d(a, b, c, d, P, Q, R, S, y, ny)), MR.col_le(S, y, d, t, MR.nd_d(a, b, c, d, P, Q, R, S, y, ny))),
    A.add_zero(MR.e1(M.filled(t, e))),
    A.add_zero(MR.e1(M.filled(t, f))),
    A.add_zero(MR.e1(M.filled(t, g))),
    A.add_zero(MR.e1(M.filled(t, h))),
    A.add_zero(MR.e1(M.filled(t, i))),
    A.add_zero(MR.e1(M.filled(t, j))))

def emp_at1(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{b, c, d, e}) == True{} : Bool}, +ny: {MR.okneed(M.W4{b, c, d, e}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, M.put(P, y, b), M.put(Q, y, c), M.put(R, y, d), M.put(S, y, e), f, g, h, i, j, rows}), Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), Nat.add(MR.cb(S, y, t), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, M.put(P, y, b))),
    MR.e1(M.filled(t, M.put(Q, y, c))),
    MR.e1(M.filled(t, M.put(R, y, d))),
    MR.e1(M.filled(t, M.put(S, y, e))),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    col_add(M.filled(t, b), M.filled(t, M.put(P, y, b)), MR.cb(P, y, t), MR.col_row(P, y, b, t, MR.okw_a(b, c, d, e, ok), MR.nd_a(b, c, d, e, P, Q, R, S, y, ny)), MR.col_le(P, y, b, t, MR.nd_a(b, c, d, e, P, Q, R, S, y, ny))),
    col_add(M.filled(t, c), M.filled(t, M.put(Q, y, c)), MR.cb(Q, y, t), MR.col_row(Q, y, c, t, MR.okw_b(b, c, d, e, ok), MR.nd_b(b, c, d, e, P, Q, R, S, y, ny)), MR.col_le(Q, y, c, t, MR.nd_b(b, c, d, e, P, Q, R, S, y, ny))),
    col_add(M.filled(t, d), M.filled(t, M.put(R, y, d)), MR.cb(R, y, t), MR.col_row(R, y, d, t, MR.okw_c(b, c, d, e, ok), MR.nd_c(b, c, d, e, P, Q, R, S, y, ny)), MR.col_le(R, y, d, t, MR.nd_c(b, c, d, e, P, Q, R, S, y, ny))),
    col_add(M.filled(t, e), M.filled(t, M.put(S, y, e)), MR.cb(S, y, t), MR.col_row(S, y, e, t, MR.okw_d(b, c, d, e, ok), MR.nd_d(b, c, d, e, P, Q, R, S, y, ny)), MR.col_le(S, y, e, t, MR.nd_d(b, c, d, e, P, Q, R, S, y, ny))),
    A.add_zero(MR.e1(M.filled(t, f))),
    A.add_zero(MR.e1(M.filled(t, g))),
    A.add_zero(MR.e1(M.filled(t, h))),
    A.add_zero(MR.e1(M.filled(t, i))),
    A.add_zero(MR.e1(M.filled(t, j))))

def emp_at2(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{c, d, e, f}) == True{} : Bool}, +ny: {MR.okneed(M.W4{c, d, e, f}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, M.put(P, y, c), M.put(Q, y, d), M.put(R, y, e), M.put(S, y, f), g, h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), Nat.add(MR.cb(S, y, t), Nat.add(0n, Nat.add(0n, Nat.add(0n, 0n)))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, M.put(P, y, c))),
    MR.e1(M.filled(t, M.put(Q, y, d))),
    MR.e1(M.filled(t, M.put(R, y, e))),
    MR.e1(M.filled(t, M.put(S, y, f))),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    0n,
    0n,
    0n,
    0n,
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    col_add(M.filled(t, c), M.filled(t, M.put(P, y, c)), MR.cb(P, y, t), MR.col_row(P, y, c, t, MR.okw_a(c, d, e, f, ok), MR.nd_a(c, d, e, f, P, Q, R, S, y, ny)), MR.col_le(P, y, c, t, MR.nd_a(c, d, e, f, P, Q, R, S, y, ny))),
    col_add(M.filled(t, d), M.filled(t, M.put(Q, y, d)), MR.cb(Q, y, t), MR.col_row(Q, y, d, t, MR.okw_b(c, d, e, f, ok), MR.nd_b(c, d, e, f, P, Q, R, S, y, ny)), MR.col_le(Q, y, d, t, MR.nd_b(c, d, e, f, P, Q, R, S, y, ny))),
    col_add(M.filled(t, e), M.filled(t, M.put(R, y, e)), MR.cb(R, y, t), MR.col_row(R, y, e, t, MR.okw_c(c, d, e, f, ok), MR.nd_c(c, d, e, f, P, Q, R, S, y, ny)), MR.col_le(R, y, e, t, MR.nd_c(c, d, e, f, P, Q, R, S, y, ny))),
    col_add(M.filled(t, f), M.filled(t, M.put(S, y, f)), MR.cb(S, y, t), MR.col_row(S, y, f, t, MR.okw_d(c, d, e, f, ok), MR.nd_d(c, d, e, f, P, Q, R, S, y, ny)), MR.col_le(S, y, f, t, MR.nd_d(c, d, e, f, P, Q, R, S, y, ny))),
    A.add_zero(MR.e1(M.filled(t, g))),
    A.add_zero(MR.e1(M.filled(t, h))),
    A.add_zero(MR.e1(M.filled(t, i))),
    A.add_zero(MR.e1(M.filled(t, j))))

def emp_at3(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{d, e, f, g}) == True{} : Bool}, +ny: {MR.okneed(M.W4{d, e, f, g}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, M.put(P, y, d), M.put(Q, y, e), M.put(R, y, f), M.put(S, y, g), h, i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), Nat.add(MR.cb(S, y, t), Nat.add(0n, Nat.add(0n, 0n)))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, M.put(P, y, d))),
    MR.e1(M.filled(t, M.put(Q, y, e))),
    MR.e1(M.filled(t, M.put(R, y, f))),
    MR.e1(M.filled(t, M.put(S, y, g))),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    0n,
    0n,
    0n,
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    col_add(M.filled(t, d), M.filled(t, M.put(P, y, d)), MR.cb(P, y, t), MR.col_row(P, y, d, t, MR.okw_a(d, e, f, g, ok), MR.nd_a(d, e, f, g, P, Q, R, S, y, ny)), MR.col_le(P, y, d, t, MR.nd_a(d, e, f, g, P, Q, R, S, y, ny))),
    col_add(M.filled(t, e), M.filled(t, M.put(Q, y, e)), MR.cb(Q, y, t), MR.col_row(Q, y, e, t, MR.okw_b(d, e, f, g, ok), MR.nd_b(d, e, f, g, P, Q, R, S, y, ny)), MR.col_le(Q, y, e, t, MR.nd_b(d, e, f, g, P, Q, R, S, y, ny))),
    col_add(M.filled(t, f), M.filled(t, M.put(R, y, f)), MR.cb(R, y, t), MR.col_row(R, y, f, t, MR.okw_c(d, e, f, g, ok), MR.nd_c(d, e, f, g, P, Q, R, S, y, ny)), MR.col_le(R, y, f, t, MR.nd_c(d, e, f, g, P, Q, R, S, y, ny))),
    col_add(M.filled(t, g), M.filled(t, M.put(S, y, g)), MR.cb(S, y, t), MR.col_row(S, y, g, t, MR.okw_d(d, e, f, g, ok), MR.nd_d(d, e, f, g, P, Q, R, S, y, ny)), MR.col_le(S, y, g, t, MR.nd_d(d, e, f, g, P, Q, R, S, y, ny))),
    A.add_zero(MR.e1(M.filled(t, h))),
    A.add_zero(MR.e1(M.filled(t, i))),
    A.add_zero(MR.e1(M.filled(t, j))))

def emp_at4(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{e, f, g, h}) == True{} : Bool}, +ny: {MR.okneed(M.W4{e, f, g, h}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, d, M.put(P, y, e), M.put(Q, y, f), M.put(R, y, g), M.put(S, y, h), i, j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), Nat.add(MR.cb(S, y, t), Nat.add(0n, 0n)))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, M.put(P, y, e))),
    MR.e1(M.filled(t, M.put(Q, y, f))),
    MR.e1(M.filled(t, M.put(R, y, g))),
    MR.e1(M.filled(t, M.put(S, y, h))),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    0n,
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    0n,
    0n,
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    A.add_zero(MR.e1(M.filled(t, d))),
    col_add(M.filled(t, e), M.filled(t, M.put(P, y, e)), MR.cb(P, y, t), MR.col_row(P, y, e, t, MR.okw_a(e, f, g, h, ok), MR.nd_a(e, f, g, h, P, Q, R, S, y, ny)), MR.col_le(P, y, e, t, MR.nd_a(e, f, g, h, P, Q, R, S, y, ny))),
    col_add(M.filled(t, f), M.filled(t, M.put(Q, y, f)), MR.cb(Q, y, t), MR.col_row(Q, y, f, t, MR.okw_b(e, f, g, h, ok), MR.nd_b(e, f, g, h, P, Q, R, S, y, ny)), MR.col_le(Q, y, f, t, MR.nd_b(e, f, g, h, P, Q, R, S, y, ny))),
    col_add(M.filled(t, g), M.filled(t, M.put(R, y, g)), MR.cb(R, y, t), MR.col_row(R, y, g, t, MR.okw_c(e, f, g, h, ok), MR.nd_c(e, f, g, h, P, Q, R, S, y, ny)), MR.col_le(R, y, g, t, MR.nd_c(e, f, g, h, P, Q, R, S, y, ny))),
    col_add(M.filled(t, h), M.filled(t, M.put(S, y, h)), MR.cb(S, y, t), MR.col_row(S, y, h, t, MR.okw_d(e, f, g, h, ok), MR.nd_d(e, f, g, h, P, Q, R, S, y, ny)), MR.col_le(S, y, h, t, MR.nd_d(e, f, g, h, P, Q, R, S, y, ny))),
    A.add_zero(MR.e1(M.filled(t, i))),
    A.add_zero(MR.e1(M.filled(t, j))))

def emp_at5(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{f, g, h, i}) == True{} : Bool}, +ny: {MR.okneed(M.W4{f, g, h, i}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, d, e, M.put(P, y, f), M.put(Q, y, g), M.put(R, y, h), M.put(S, y, i), j, rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), Nat.add(MR.cb(S, y, t), 0n)))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, M.put(P, y, f))),
    MR.e1(M.filled(t, M.put(Q, y, g))),
    MR.e1(M.filled(t, M.put(R, y, h))),
    MR.e1(M.filled(t, M.put(S, y, i))),
    MR.e1(M.filled(t, j)),
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    0n,
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    A.add_zero(MR.e1(M.filled(t, d))),
    A.add_zero(MR.e1(M.filled(t, e))),
    col_add(M.filled(t, f), M.filled(t, M.put(P, y, f)), MR.cb(P, y, t), MR.col_row(P, y, f, t, MR.okw_a(f, g, h, i, ok), MR.nd_a(f, g, h, i, P, Q, R, S, y, ny)), MR.col_le(P, y, f, t, MR.nd_a(f, g, h, i, P, Q, R, S, y, ny))),
    col_add(M.filled(t, g), M.filled(t, M.put(Q, y, g)), MR.cb(Q, y, t), MR.col_row(Q, y, g, t, MR.okw_b(f, g, h, i, ok), MR.nd_b(f, g, h, i, P, Q, R, S, y, ny)), MR.col_le(Q, y, g, t, MR.nd_b(f, g, h, i, P, Q, R, S, y, ny))),
    col_add(M.filled(t, h), M.filled(t, M.put(R, y, h)), MR.cb(R, y, t), MR.col_row(R, y, h, t, MR.okw_c(f, g, h, i, ok), MR.nd_c(f, g, h, i, P, Q, R, S, y, ny)), MR.col_le(R, y, h, t, MR.nd_c(f, g, h, i, P, Q, R, S, y, ny))),
    col_add(M.filled(t, i), M.filled(t, M.put(S, y, i)), MR.cb(S, y, t), MR.col_row(S, y, i, t, MR.okw_d(f, g, h, i, ok), MR.nd_d(f, g, h, i, P, Q, R, S, y, ny)), MR.col_le(S, y, i, t, MR.nd_d(f, g, h, i, P, Q, R, S, y, ny))),
    A.add_zero(MR.e1(M.filled(t, j))))

def emp_at6(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{g, h, i, j}) == True{} : Bool}, +ny: {MR.okneed(M.W4{g, h, i, j}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, d, e, f, M.put(P, y, g), M.put(Q, y, h), M.put(R, y, i), M.put(S, y, j), rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), MR.cb(S, y, t))))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, M.put(P, y, g))),
    MR.e1(M.filled(t, M.put(Q, y, h))),
    MR.e1(M.filled(t, M.put(R, y, i))),
    MR.e1(M.filled(t, M.put(S, y, j))),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.cb(S, y, t),
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    A.add_zero(MR.e1(M.filled(t, d))),
    A.add_zero(MR.e1(M.filled(t, e))),
    A.add_zero(MR.e1(M.filled(t, f))),
    col_add(M.filled(t, g), M.filled(t, M.put(P, y, g)), MR.cb(P, y, t), MR.col_row(P, y, g, t, MR.okw_a(g, h, i, j, ok), MR.nd_a(g, h, i, j, P, Q, R, S, y, ny)), MR.col_le(P, y, g, t, MR.nd_a(g, h, i, j, P, Q, R, S, y, ny))),
    col_add(M.filled(t, h), M.filled(t, M.put(Q, y, h)), MR.cb(Q, y, t), MR.col_row(Q, y, h, t, MR.okw_b(g, h, i, j, ok), MR.nd_b(g, h, i, j, P, Q, R, S, y, ny)), MR.col_le(Q, y, h, t, MR.nd_b(g, h, i, j, P, Q, R, S, y, ny))),
    col_add(M.filled(t, i), M.filled(t, M.put(R, y, i)), MR.cb(R, y, t), MR.col_row(R, y, i, t, MR.okw_c(g, h, i, j, ok), MR.nd_c(g, h, i, j, P, Q, R, S, y, ny)), MR.col_le(R, y, i, t, MR.nd_c(g, h, i, j, P, Q, R, S, y, ny))),
    col_add(M.filled(t, j), M.filled(t, M.put(S, y, j)), MR.cb(S, y, t), MR.col_row(S, y, j, t, MR.okw_d(g, h, i, j, ok), MR.nd_d(g, h, i, j, P, Q, R, S, y, ny)), MR.col_le(S, y, j, t, MR.nd_d(g, h, i, j, P, Q, R, S, y, ny))))

def emp_at7(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{h, i, j, M.floor()}) == True{} : Bool}, +ny: {MR.okneed(M.W4{h, i, j, M.floor()}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, d, e, f, g, M.put(P, y, h), M.put(Q, y, i), M.put(R, y, j), rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), MR.cb(R, y, t))))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, M.put(P, y, h))),
    MR.e1(M.filled(t, M.put(Q, y, i))),
    MR.e1(M.filled(t, M.put(R, y, j))),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.cb(R, y, t),
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    A.add_zero(MR.e1(M.filled(t, d))),
    A.add_zero(MR.e1(M.filled(t, e))),
    A.add_zero(MR.e1(M.filled(t, f))),
    A.add_zero(MR.e1(M.filled(t, g))),
    col_add(M.filled(t, h), M.filled(t, M.put(P, y, h)), MR.cb(P, y, t), MR.col_row(P, y, h, t, MR.okw_a(h, i, j, M.floor(), ok), MR.nd_a(h, i, j, M.floor(), P, Q, R, S, y, ny)), MR.col_le(P, y, h, t, MR.nd_a(h, i, j, M.floor(), P, Q, R, S, y, ny))),
    col_add(M.filled(t, i), M.filled(t, M.put(Q, y, i)), MR.cb(Q, y, t), MR.col_row(Q, y, i, t, MR.okw_b(h, i, j, M.floor(), ok), MR.nd_b(h, i, j, M.floor(), P, Q, R, S, y, ny)), MR.col_le(Q, y, i, t, MR.nd_b(h, i, j, M.floor(), P, Q, R, S, y, ny))),
    col_add(M.filled(t, j), M.filled(t, M.put(R, y, j)), MR.cb(R, y, t), MR.col_row(R, y, j, t, MR.okw_c(h, i, j, M.floor(), ok), MR.nd_c(h, i, j, M.floor(), P, Q, R, S, y, ny)), MR.col_le(R, y, j, t, MR.nd_c(h, i, j, M.floor(), P, Q, R, S, y, ny))))

def emp_at8(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{i, j, M.floor(), M.floor()}) == True{} : Bool}, +ny: {MR.okneed(M.W4{i, j, M.floor(), M.floor()}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, d, e, f, g, h, M.put(P, y, i), M.put(Q, y, j), rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(MR.cb(P, y, t), MR.cb(Q, y, t))))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, M.put(P, y, i))),
    MR.e1(M.filled(t, M.put(Q, y, j))),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.cb(Q, y, t),
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    A.add_zero(MR.e1(M.filled(t, d))),
    A.add_zero(MR.e1(M.filled(t, e))),
    A.add_zero(MR.e1(M.filled(t, f))),
    A.add_zero(MR.e1(M.filled(t, g))),
    A.add_zero(MR.e1(M.filled(t, h))),
    col_add(M.filled(t, i), M.filled(t, M.put(P, y, i)), MR.cb(P, y, t), MR.col_row(P, y, i, t, MR.okw_a(i, j, M.floor(), M.floor(), ok), MR.nd_a(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny)), MR.col_le(P, y, i, t, MR.nd_a(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny))),
    col_add(M.filled(t, j), M.filled(t, M.put(Q, y, j)), MR.cb(Q, y, t), MR.col_row(Q, y, j, t, MR.okw_b(i, j, M.floor(), M.floor(), ok), MR.nd_b(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny)), MR.col_le(Q, y, j, t, MR.nd_b(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny))))

def emp_at9(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +y: Nat, +t: Nat, +ok: {MR.wok(M.W4{j, M.floor(), M.floor(), M.floor()}) == True{} : Bool}, +ny: {MR.okneed(M.W4{j, M.floor(), M.floor(), M.floor()}, P, Q, R, S, y) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, M.put(P, y, j), rows}), Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, Nat.add(0n, MR.cb(P, y, t))))))))))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  add10(MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, M.put(P, y, j))),
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    0n,
    MR.cb(P, y, t),
    MR.e1(M.filled(t, a)),
    MR.e1(M.filled(t, b)),
    MR.e1(M.filled(t, c)),
    MR.e1(M.filled(t, d)),
    MR.e1(M.filled(t, e)),
    MR.e1(M.filled(t, f)),
    MR.e1(M.filled(t, g)),
    MR.e1(M.filled(t, h)),
    MR.e1(M.filled(t, i)),
    MR.e1(M.filled(t, j)),
    A.add_zero(MR.e1(M.filled(t, a))),
    A.add_zero(MR.e1(M.filled(t, b))),
    A.add_zero(MR.e1(M.filled(t, c))),
    A.add_zero(MR.e1(M.filled(t, d))),
    A.add_zero(MR.e1(M.filled(t, e))),
    A.add_zero(MR.e1(M.filled(t, f))),
    A.add_zero(MR.e1(M.filled(t, g))),
    A.add_zero(MR.e1(M.filled(t, h))),
    A.add_zero(MR.e1(M.filled(t, i))),
    col_add(M.filled(t, j), M.filled(t, M.put(P, y, j)), MR.cb(P, y, t), MR.col_row(P, y, j, t, MR.okw_a(j, M.floor(), M.floor(), M.floor(), ok), MR.nd_a(j, M.floor(), M.floor(), M.floor(), P, Q, R, S, y, ny)), MR.col_le(P, y, j, t, MR.nd_a(j, M.floor(), M.floor(), M.floor(), P, Q, R, S, y, ny))))

def emp7(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +ok: {MR.wok(M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}, +ny: {MR.okneed(M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, ft: {MR.blankpc(S) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.write(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MR.pcw(P, Q, R, S, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  match S:
    case M.Blank{}:
      %Equal.sym(Nat, Nat.add(MR.cb(R, y, t), 0n), MR.cb(R, y, t), A.add_zero(MR.cb(R, y, t))) : {Nat.add(M.empties(t, M.write(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, M.Blank{}, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), _))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at7(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, M.Blank{}, y, t, ok, ny)
    case M.Cells{bb, nn}: Empty.absurd({Nat.add(M.empties(t, M.write(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(7n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, M.Cells{bb, nn}, width, tall, cells}))), MR.pcw(P, Q, R, M.Cells{bb, nn}, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))

def emp8(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +ok: {MR.wok(M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}, +ny: {MR.okneed(M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, ft: {Bool.and(MR.blankpc(R), MR.blankpc(S)) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MR.pcw(P, Q, R, S, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  match R S:
    case M.Blank{} M.Blank{}:
      %Equal.sym(Nat, Nat.add(MR.cb(Q, y, t), 0n), MR.cb(Q, y, t), A.add_zero(MR.cb(Q, y, t))) : {Nat.add(M.empties(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, M.Blank{}, M.Blank{}, width, tall, cells}))), Nat.add(MR.cb(P, y, t), _)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at8(a, b, c, d, e, f, g, h, i, j, rows, P, Q, M.Blank{}, M.Blank{}, y, t, ok, ny)
    case M.Blank{} M.Cells{bb, nn}: Empty.absurd({Nat.add(M.empties(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, M.Blank{}, M.Cells{bb, nn}, width, tall, cells}))), MR.pcw(P, Q, M.Blank{}, M.Cells{bb, nn}, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))
    case M.Cells{bb, nn} s2: Empty.absurd({Nat.add(M.empties(t, M.write(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(8n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, M.Cells{bb, nn}, s2, width, tall, cells}))), MR.pcw(P, Q, M.Cells{bb, nn}, s2, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))

def emp9(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>,
  +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +ok: {MR.wok(M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}, +ny: {MR.okneed(M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, ft: {Bool.and(MR.blankpc(Q), Bool.and(MR.blankpc(R), MR.blankpc(S))) == True{} : Bool}) ->
  {Nat.add(M.empties(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MR.pcw(P, Q, R, S, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  match Q R S:
    case M.Blank{} M.Blank{} M.Blank{}:
      %Equal.sym(Nat, Nat.add(MR.cb(P, y, t), 0n), MR.cb(P, y, t), A.add_zero(MR.cb(P, y, t))) : {Nat.add(M.empties(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Blank{}, M.Blank{}, M.Blank{}, width, tall, cells}))), _) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at9(a, b, c, d, e, f, g, h, i, j, rows, P, M.Blank{}, M.Blank{}, M.Blank{}, y, t, ok, ny)
    case M.Blank{} M.Blank{} M.Cells{bb, nn}: Empty.absurd({Nat.add(M.empties(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Blank{}, M.Blank{}, M.Cells{bb, nn}, width, tall, cells}))), MR.pcw(P, M.Blank{}, M.Blank{}, M.Cells{bb, nn}, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))
    case M.Blank{} M.Cells{bb, nn} s2: Empty.absurd({Nat.add(M.empties(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Blank{}, M.Cells{bb, nn}, s2, width, tall, cells}))), MR.pcw(P, M.Blank{}, M.Cells{bb, nn}, s2, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))
    case M.Cells{bb, nn} r2 s2: Empty.absurd({Nat.add(M.empties(t, M.write(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(9n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, M.Cells{bb, nn}, r2, s2, width, tall, cells}))), MR.pcw(P, M.Cells{bb, nn}, r2, s2, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))

# ===========================================================================
# 1. Empties of the placed board
# ===========================================================================

# Guarantees: on window columns accepted by `M.col_ok`, a landing row y at least each window column's need and piece columns past the wall blank, row t of the placed board has as many empties as the old row less the piece's cells there, for every row t.
# Why it matters: the new row list, which subtracts the piece's cells from the old list, lists the placed board's empties.
law emp_placed:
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
  for +ok: {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}
  for +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}
  for ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}
  {Nat.add(M.empties(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MR.pcw(P, Q, R, S, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}

def emp_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft):
  match col:
    case 0n:
      %A.add_zero(MR.cb(S, y, t)) : {Nat.add(M.empties(t, M.write(0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), _)))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at0(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 1n:
      %A.add_zero(MR.cb(S, y, t)) : {Nat.add(M.empties(t, M.write(1n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(1n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), _)))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at1(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 2n:
      %A.add_zero(MR.cb(S, y, t)) : {Nat.add(M.empties(t, M.write(2n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(2n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), _)))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at2(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 3n:
      %A.add_zero(MR.cb(S, y, t)) : {Nat.add(M.empties(t, M.write(3n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(3n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), _)))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at3(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 4n:
      %A.add_zero(MR.cb(S, y, t)) : {Nat.add(M.empties(t, M.write(4n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(4n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), _)))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at4(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 5n:
      %A.add_zero(MR.cb(S, y, t)) : {Nat.add(M.empties(t, M.write(5n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(5n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.add(MR.cb(P, y, t), Nat.add(MR.cb(Q, y, t), Nat.add(MR.cb(R, y, t), _)))) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      emp_at5(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 6n: emp_at6(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, y, t, ok, ny)
    case 7n: emp7(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)
    case 8n: emp8(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)
    case 9n: emp9(a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)
    case 10n+u: Empty.absurd({Nat.add(M.empties(t, M.write((10n+u), M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read((10n+u), M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MR.pcw(P, Q, R, S, y, t)) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}, A.false_true(ft))

def wok10(board: M.Board) -> Bool:
  match board:
    case M.Board{a, b, c, d, e, f, g, h, i, j, rows}:
      Bool.and(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))))

# ===========================================================================
# 2. Tops of the placed board
# ===========================================================================

# Guarantees: on a normal board, every column of the board after a piece lands at a row y <= 20 at least each window column's need has a filled top cell and height at most 32.
# Why it matters: the loss test reads the placed board correctly, and with the hole order of `MWt.good_placed` each placed column keeps its holes below its top.
law wok_placed:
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
  for +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  for +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}
  for +y20: {Nat.is_le(y, 20n) == True{} : Bool}
  for +pk: {MT.wok4(P, Q, R, S) == True{} : Bool}
  {wok10(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == True{} : Bool}

def wok_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, nrm, ny, y20, pk):
  match col:
    case 0n:
      MWt.tt10(MLo.wok(M.put(P, y, a)), MLo.wok(M.put(Q, y, b)), MLo.wok(M.put(R, y, c)), MLo.wok(M.put(S, y, d)), MLo.wok(e), MLo.wok(f), MLo.wok(g), MLo.wok(h), MLo.wok(i), MLo.wok(j),
        MT.wok_put(P, y, a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 1n:
      MWt.tt10(MLo.wok(a), MLo.wok(M.put(P, y, b)), MLo.wok(M.put(Q, y, c)), MLo.wok(M.put(R, y, d)), MLo.wok(M.put(S, y, e)), MLo.wok(f), MLo.wok(g), MLo.wok(h), MLo.wok(i), MLo.wok(j),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 2n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(M.put(P, y, c)), MLo.wok(M.put(Q, y, d)), MLo.wok(M.put(R, y, e)), MLo.wok(M.put(S, y, f)), MLo.wok(g), MLo.wok(h), MLo.wok(i), MLo.wok(j),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 3n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(M.put(P, y, d)), MLo.wok(M.put(Q, y, e)), MLo.wok(M.put(R, y, f)), MLo.wok(M.put(S, y, g)), MLo.wok(h), MLo.wok(i), MLo.wok(j),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 4n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(M.put(P, y, e)), MLo.wok(M.put(Q, y, f)), MLo.wok(M.put(R, y, g)), MLo.wok(M.put(S, y, h)), MLo.wok(i), MLo.wok(j),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 5n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(e), MLo.wok(M.put(P, y, f)), MLo.wok(M.put(Q, y, g)), MLo.wok(M.put(R, y, h)), MLo.wok(M.put(S, y, i)), MLo.wok(j),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 6n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(e), MLo.wok(f), MLo.wok(M.put(P, y, g)), MLo.wok(M.put(Q, y, h)), MLo.wok(M.put(R, y, i)), MLo.wok(M.put(S, y, j)),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MT.wok_put(S, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)))
    case 7n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(e), MLo.wok(f), MLo.wok(g), MLo.wok(M.put(P, y, h)), MLo.wok(M.put(Q, y, i)), MLo.wok(M.put(R, y, j)),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(h, i, j, M.floor(), P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(h, i, j, M.floor(), P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MT.wok_put(R, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(h, i, j, M.floor(), P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)))
    case 8n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(e), MLo.wok(f), MLo.wok(g), MLo.wok(h), MLo.wok(M.put(P, y, i)), MLo.wok(M.put(Q, y, j)),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MT.wok_put(Q, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)))
    case 9n:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(e), MLo.wok(f), MLo.wok(g), MLo.wok(h), MLo.wok(i), MLo.wok(M.put(P, y, j)),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_put(P, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(j, M.floor(), M.floor(), M.floor(), P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)))
    case 10n+u:
      MWt.tt10(MLo.wok(a), MLo.wok(b), MLo.wok(c), MLo.wok(d), MLo.wok(e), MLo.wok(f), MLo.wok(g), MLo.wok(h), MLo.wok(i), MLo.wok(j),
        MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))

