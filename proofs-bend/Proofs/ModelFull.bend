import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelWindow.bend as MW
import ./ModelRows.bend as MR
import ./ModelFill.bend as MF
import ./ModelShapes.bend as MS
import ./ModelPlace.bend as MP

# The full-row mask for the model bridge (Proofs/Model.bend, fact 6).
#
# On a board accepted by `M.normal`, row t of the placed board is full
# exactly when t is in the full list of the row walk `M.fill` (`bit_same`):
#
#   piece row t     both read the board's empties in row t against the piece's cells
#   other rows      no row of a normal board is full, and the piece adds no cell
#
# so `G.full_rows` of the placed words is the word of that list (`full_word`).
# The ten-column chains are written out by the ignored generator
# artifacts/w1/bridge2/gen/gen_full.py in the worker-1 worktree.

def norm_cols(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {Bool.and(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))))) == True{} : Bool}:
  MC.and_l(Bool.and(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))))), Bool.and(M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n), M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n)), nm)

def norm_rest(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {Bool.and(M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n), M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n)) == True{} : Bool}:
  MC.and_r(Bool.and(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))))), Bool.and(M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n), M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n)), nm)

def norm_nf(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n) == True{} : Bool}:
  MC.and_l(M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n), M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n), norm_rest(a, b, c, d, e, f, g, h, i, j, rows, nm))

def norm_rows(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n) == True{} : Bool}:
  MC.and_r(M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n), M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n), norm_rest(a, b, c, d, e, f, g, h, i, j, rows, nm))

def norm_a(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(a) == True{} : Bool}:
  MC.and_l(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm))

def norm_b(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(b) == True{} : Bool}:
  MC.and_l(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm)))

def norm_c(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(c) == True{} : Bool}:
  MC.and_l(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm))))

def norm_d(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(d) == True{} : Bool}:
  MC.and_l(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm)))))

def norm_e(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(e) == True{} : Bool}:
  MC.and_l(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm))))))

def norm_f(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(f) == True{} : Bool}:
  MC.and_l(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm)))))))

def norm_g(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(g) == True{} : Bool}:
  MC.and_l(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm))))))))

def norm_h(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(h) == True{} : Bool}:
  MC.and_l(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm)))))))))

def norm_i(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(i) == True{} : Bool}:
  MC.and_l(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm))))))))))

def norm_j(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, nm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.col_ok(j) == True{} : Bool}:
  MC.and_r(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nm))))))))))

def not_lt_le(+t: Nat, +k: Nat, e: {Nat.is_lt(t, k) == False{} : Bool}) -> {Nat.is_le(k, t) == True{} : Bool}:
  match t k:
    case u 0n: A.zero_le(u)
    case 0n 1n+q: Empty.absurd({Nat.is_le(1n+q, 0n) == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, e)))
    case 1n+s 1n+q: not_lt_le(s, q, e)

def high_row(+hh: Nat, +holes: +List<Nat>, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +t: Nat, ok: {M.col_ok(M.Col{hh, holes}) == True{} : Bool},
  le: {Nat.is_le(20n, t) == True{} : Bool}) -> {M.full(t, M.Board{M.Col{hh, holes}, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}:
  %Equal.sym(Bool, M.filled(t, M.Col{hh, holes}), False{}, MC.filled_low(hh, t, holes, A.le_trans(hh, 20n, t, MC.and_l(Nat.is_le(hh, 20n), M.holes_ok(holes, Nat.sub(hh, 1n)), ok), le))) :
    {Bool.and(_, Bool.and(M.filled(t, b), Bool.and(M.filled(t, c), Bool.and(M.filled(t, d), Bool.and(M.filled(t, e), Bool.and(M.filled(t, f), Bool.and(M.filled(t, g), Bool.and(M.filled(t, h), Bool.and(M.filled(t, i), M.filled(t, j)))))))))) == False{} : Bool}
  {==}

def false_split(lt: Bool, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +t: Nat, he: {Nat.is_lt(t, 20n) == lt : Bool}, +nf: {M.no_full(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n) == True{} : Bool}, oka: {M.col_ok(a) == True{} : Bool}) ->
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}:
  match lt:
    case True{}: MF.no_full_lt(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, t, nf, he)
    case False{}:
      match a:
        case M.Col{+hh, +holes}: high_row(hh, holes, b, c, d, e, f, g, h, i, j, rows, t, oka, not_lt_le(t, 20n, he))

# Guarantees: no row of a board accepted by `M.normal` is full, at any height.
# Why it matters: a row the piece does not reach is not full after the drop.
law full_false:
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
  for +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}

def full_false(a, b, c, d, e, f, g, h, i, j, rows, t, nrm):
  false_split(Nat.is_lt(t, 20n), a, b, c, d, e, f, g, h, i, j, rows, t, {==}, norm_nf(a, b, c, d, e, f, g, h, i, j, rows, nrm), norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm))

def lt_le_lt(+t: Nat, +x: Nat, +k: Nat, lt: {Nat.is_lt(t, x) == True{} : Bool}, le: {Nat.is_le(x, k) == True{} : Bool}) -> {Nat.is_lt(t, k) == True{} : Bool}:
  A.succ_le_lt(t, k, A.le_trans(1n+t, x, k, A.lt_succ_le(t, x, lt), le))

def rowat_eq(+t: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, ro: {M.rows_ok(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n) == True{} : Bool}, lt: {Nat.is_lt(t, 24n) == True{} : Bool}) ->
  {M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == MF.rowat(rows, t) : Nat}:
  %Equal.sym(Nat, MF.rowat(rows, t), M.empties(Nat.add(t, 0n), M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MF.rows_at(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n, t, ro, lt)) : {M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == _ : Nat}
  %Equal.sym(Nat, Nat.add(t, 0n), t, A.add_zero(t)) : {M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == M.empties(_, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
  {==}

def bit_split(sp: Bool, +col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat, +t: Nat,
  +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ok: {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool},
  +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool},
  +pe: {MR.pcw(P, Q, R, S, y, t) == MF.pcf(cells, y, t) : Nat}, +y20: {Nat.is_le(y, 20n) == True{} : Bool}, +c4: {Nat.is_le(M.count(cells), 4n) == True{} : Bool},
  +he: {MF.inspan(cells, y, t) == sp : Bool}) ->
  {M.full(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))) : Bool}:
  match sp:
    case True{}:
      %Equal.sym(Bool, M.full(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MR.pcw(P, Q, R, S, y, t)), MR.row_full(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)) : {_ == M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))) : Bool}
      %Equal.sym(Bool, M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))), Bool.and(MF.inspan(cells, y, t), Nat.is_le(MF.rowat(rows, t), MF.pcf(cells, y, t))), MF.fill_full(cells, y, rows, t)) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MR.pcw(P, Q, R, S, y, t)) == _ : Bool}
      %Equal.sym(Bool, MF.inspan(cells, y, t), True{}, he) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MR.pcw(P, Q, R, S, y, t)) == Bool.and(_, Nat.is_le(MF.rowat(rows, t), MF.pcf(cells, y, t))) : Bool}
      %Equal.sym(Nat, MR.pcw(P, Q, R, S, y, t), MF.pcf(cells, y, t), pe) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _) == Nat.is_le(MF.rowat(rows, t), MF.pcf(cells, y, t)) : Bool}
      %rowat_eq(t, a, b, c, d, e, f, g, h, i, j, rows, norm_rows(a, b, c, d, e, f, g, h, i, j, rows, nrm), lt_le_lt(t, Nat.add(y, M.count(cells)), 24n, MF.span_lt(cells, y, t, he), A.add_bounds(y, 20n, M.count(cells), 4n, y20, c4))) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MF.pcf(cells, y, t)) == Nat.is_le(_, MF.pcf(cells, y, t)) : Bool}
      {==}
    case False{}:
      %Equal.sym(Bool, M.full(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MR.pcw(P, Q, R, S, y, t)), MR.row_full(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, ok, ny, ft)) : {_ == M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))) : Bool}
      %Equal.sym(Bool, M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))), Bool.and(MF.inspan(cells, y, t), Nat.is_le(MF.rowat(rows, t), MF.pcf(cells, y, t))), MF.fill_full(cells, y, rows, t)) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MR.pcw(P, Q, R, S, y, t)) == _ : Bool}
      %Equal.sym(Bool, MF.inspan(cells, y, t), False{}, he) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MR.pcw(P, Q, R, S, y, t)) == Bool.and(_, Nat.is_le(MF.rowat(rows, t), MF.pcf(cells, y, t))) : Bool}
      %Equal.sym(Nat, MR.pcw(P, Q, R, S, y, t), MF.pcf(cells, y, t), pe) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _) == False{} : Bool}
      %Equal.sym(Nat, MF.pcf(cells, y, t), 0n, MF.pcf_out(cells, y, t, he)) : {Nat.is_le(M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _) == False{} : Bool}
      %MR.full_empties(a, b, c, d, e, f, g, h, i, j, rows, t) : {_ == False{} : Bool}
      full_false(a, b, c, d, e, f, g, h, i, j, rows, t, nrm)

# ===========================================================================
# 1. One row (fact 6)
# ===========================================================================

# Guarantees: on a board accepted by `M.normal`, under the window conditions of `MR.row_full`, a landing row y <= 20 and a piece of at most four rows whose column and row cell counts agree in row t, row t of the placed board is full exactly when the walk `M.fill` reports it.
# Why it matters: fact 6 of the bridge, one row at a time; the model clears exactly the rows the game clears.
law bit_same:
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
  for +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  for +ok: {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}
  for +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}
  for +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}
  for +pe: {MR.pcw(P, Q, R, S, y, t) == MF.pcf(cells, y, t) : Nat}
  for +y20: {Nat.is_le(y, 20n) == True{} : Bool}
  for +c4: {Nat.is_le(M.count(cells), 4n) == True{} : Bool}
  {M.full(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))) : Bool}

def bit_same(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, nrm, ok, ny, ft, pe, y20, c4):
  bit_split(MF.inspan(cells, y, t), col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, nrm, ok, ny, ft, pe, y20, c4, {==})

# A board's row-fullness word: bit r is `M.full(r, board)`.
def fw(n: Nat, +r: Nat, +board: M.Board) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p: WCon{M.full(r, board), fw(p, 1n+r, board)}

def and10(+x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool, +x5: Bool, +x6: Bool, +x7: Bool, +x8: Bool, +x9: Bool) ->
  {Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(x0, x1), x2), x3), x4), x5), x6), x7), x8), x9) == Bool.and(x0, Bool.and(x1, Bool.and(x2, Bool.and(x3, Bool.and(x4, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) : Bool}:
  match x0:
    case False{}: {==}
    case True{}:
      match x1:
        case False{}: {==}
        case True{}:
          match x2:
            case False{}: {==}
            case True{}:
              match x3:
                case False{}: {==}
                case True{}:
                  match x4:
                    case False{}: {==}
                    case True{}:
                      match x5:
                        case False{}: {==}
                        case True{}:
                          match x6:
                            case False{}: {==}
                            case True{}:
                              match x7:
                                case False{}: {==}
                                case True{}:
                                  match x8:
                                    case False{}: {==}
                                    case True{}:
                                      {==}

def and_word(n: Nat, +r: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>) ->
  {Word.and(n, Word.and(n, Word.and(n, Word.and(n, Word.and(n, Word.and(n, Word.and(n, Word.and(n, Word.and(n, MC.cw(n, r, a), MC.cw(n, r, b)), MC.cw(n, r, c)), MC.cw(n, r, d)), MC.cw(n, r, e)), MC.cw(n, r, f)), MC.cw(n, r, g)), MC.cw(n, r, h)), MC.cw(n, r, i)), MC.cw(n, r, j)) == fw(n, r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      MP.cons2(p, Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(M.filled(r, a), M.filled(r, b)), M.filled(r, c)), M.filled(r, d)), M.filled(r, e)), M.filled(r, f)), M.filled(r, g)), M.filled(r, h)), M.filled(r, i)), M.filled(r, j)), M.full(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Word.and(p, Word.and(p, Word.and(p, Word.and(p, Word.and(p, Word.and(p, Word.and(p, Word.and(p, Word.and(p, MC.cw(p, 1n+r, a), MC.cw(p, 1n+r, b)), MC.cw(p, 1n+r, c)), MC.cw(p, 1n+r, d)), MC.cw(p, 1n+r, e)), MC.cw(p, 1n+r, f)), MC.cw(p, 1n+r, g)), MC.cw(p, 1n+r, h)), MC.cw(p, 1n+r, i)), MC.cw(p, 1n+r, j)), fw(p, 1n+r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}),
        and10(M.filled(r, a), M.filled(r, b), M.filled(r, c), M.filled(r, d), M.filled(r, e), M.filled(r, f), M.filled(r, g), M.filled(r, h), M.filled(r, i), M.filled(r, j)), and_word(p, 1n+r, a, b, c, d, e, f, g, h, i, j, rows))

# Guarantees: `G.full_rows` of a model board's words is its row-fullness word, for every model board.
# Why it matters: the game's full-row mask is read one row at a time on the model.
law full_word:
  for board: M.Board
  {G.full_rows(MW.cub(board)) == U32{fw(32n, 0n, board)} : U32}

def full_word(board):
  match board:
    case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}:
      Equal.cong(Word(32n), U32, w => U32{w}, Word.and(32n, Word.and(32n, Word.and(32n, Word.and(32n, Word.and(32n, Word.and(32n, Word.and(32n, Word.and(32n, Word.and(32n, MC.cw(32n, 0n, a), MC.cw(32n, 0n, b)), MC.cw(32n, 0n, c)), MC.cw(32n, 0n, d)), MC.cw(32n, 0n, e)), MC.cw(32n, 0n, f)), MC.cw(32n, 0n, g)), MC.cw(32n, 0n, h)), MC.cw(32n, 0n, i)), MC.cw(32n, 0n, j)), fw(32n, 0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), and_word(32n, 0n, a, b, c, d, e, f, g, h, i, j, rows))

def pe_from(+piece: G.Piece, +rotation: G.Rotation, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +y: Nat, +t: Nat) ->
  {MR.pcw(P, Q, R, S, y, t) == MF.pcf(cells, y, t) : Nat}:
  %es : {MR.pcw(MS.sP(_), MS.sQ(_), MS.sR(_), MS.sS(_), y, t) == MF.pcf(MS.scells(_), y, t) : Nat}
  MS.cells_same(piece, rotation, y, t)

def c4_from(+piece: G.Piece, +rotation: G.Rotation, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}) ->
  {Nat.is_le(M.count(cells), 4n) == True{} : Bool}:
  %es : {Nat.is_le(M.count(MS.scells(_)), 4n) == True{} : Bool}
  MS.cells_count(piece, rotation)

def words_same(n: Nat, +r: Nat, +piece: G.Piece, +rotation: G.Rotation, +col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +y: Nat,
  +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ok: {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool},
  +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool},
  +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +y20: {Nat.is_le(y, 20n) == True{} : Bool}) ->
  {fw(n, r, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == MC.mw(n, r, MF.fullof(M.fill(cells, y, rows, 0n))) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      MP.cons2(p, M.full(r, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), M.member(r, MF.fullof(M.fill(cells, y, rows, 0n))), fw(p, 1n+r, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MC.mw(p, 1n+r, MF.fullof(M.fill(cells, y, rows, 0n))),
        bit_same(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, r, nrm, ok, ny, ft, pe_from(piece, rotation, P, Q, R, S, width, tall, cells, es, y, r), y20, c4_from(piece, rotation, P, Q, R, S, width, tall, cells, es)),
        words_same(p, 1n+r, piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, nrm, ok, ny, ft, es, y20))

# ===========================================================================
# 2. The full-row mask (fact 6)
# ===========================================================================

# Guarantees: on a board accepted by `M.normal`, for the piece columns of `M.shape(piece, rotation)`, window conditions of `MR.row_full` and a landing row y <= 20, `G.full_rows` of the placed board's words is the word of the rows the walk `M.fill` reports full.
# Why it matters: fact 6 of the bridge; the game clears exactly the rows the model clears.
law mask_same:
  for +piece: G.Piece
  for +rotation: G.Rotation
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
  for +ok: {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}
  for +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}
  for +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}
  for +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}
  for +y20: {Nat.is_le(y, 20n) == True{} : Bool}
  {G.full_rows(MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))) == U32{MC.mw(32n, 0n, MF.fullof(M.fill(cells, y, rows, 0n)))} : U32}

def mask_same(piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, nrm, ok, ny, ft, es, y20):
  %Equal.sym(U32, G.full_rows(MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))), U32{fw(32n, 0n, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))}, full_word(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))) : {_ == U32{MC.mw(32n, 0n, MF.fullof(M.fill(cells, y, rows, 0n)))} : U32}
  Equal.cong(Word(32n), U32, w => U32{w}, fw(32n, 0n, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MC.mw(32n, 0n, MF.fullof(M.fill(cells, y, rows, 0n))),
    words_same(32n, 0n, piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, nrm, ok, ny, ft, es, y20))
