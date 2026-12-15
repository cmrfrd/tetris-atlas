import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelPlace.bend as MP

# Landing over the window for the model bridge (Proofs/Model.bend, fact 4).
#
# `Fast.place` drops the piece by the least of the four column distances;
# `M.base` raises it to the greatest of the four needs. With K = 32 - tall,
# a piece column with lowest cell b rows above the piece's lowest cell has
#
#   distance   d = (K + b) - h          need   n = h - b    (Nat, truncated)
#
# and min(d, K) = K - n on every column (`cap_dist`, blank columns too).
# Some column has b = 0, so the least distance is at most K and capping by
# K does not change it; K - x turns max into min (`sub_max`), so
#
#   min(d1, d2, d3, d4) = min(min(d1, K), .., min(d4, K)) = K - max(n1, .., n4).

# A blank shape column.
def blank(kind: Fast.Col) -> Bool:
  match kind:
    case Fast.Blank{}: True{}
    case _: False{}

# A shape column of `Fast` and a piece column of the model describe the
# same cells, the piece's lowest cell being at row K when the shift is 0.
def rel(+K: Nat, +kind: Fast.Col, pc: M.PC) -> Bool:
  match pc:
    case M.Blank{}: blank(kind)
    case M.Cells{+b, n}: Bool.and(MP.solid(kind), Bool.and(Nat.is_eq(MP.kK(kind), Nat.add(b, K)), Nat.is_eq(MP.kn(kind), n)))

# A piece column that holds the piece's lowest cell.
def low0(pc: M.PC) -> Bool:
  match pc:
    case M.Blank{}: False{}
    case M.Cells{b, n}:
      match b:
        case 0n: True{}
        case 1n+t: False{}

def anchor(P: M.PC, Q: M.PC, R: M.PC) -> Bool:
  Bool.or(low0(P), Bool.or(low0(Q), low0(R)))

def min4(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> Nat:
  Nat.min(Nat.min(a, b), Nat.min(c, d))

# ---------------------------------------------------------------------------
# Order facts on min, max and truncated subtraction.

def min_l(+a: Nat, +b: Nat, le: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n _: {==}
    case 1n+p 0n: Empty.absurd({0n == 1n+p : Nat}, A.false_true(le))
    case 1n+ +p 1n+ +q: Equal.cong(Nat, Nat, v => 1n+v, Nat.min(p, q), p, min_l(p, q, le))

def min_r(+a: Nat, +b: Nat, le: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+q: Empty.absurd({0n == 1n+q : Nat}, A.false_true(le))
    case 1n+p 0n: {==}
    case 1n+ +p 1n+ +q: Equal.cong(Nat, Nat, v => 1n+v, Nat.min(p, q), q, min_r(p, q, le))

# Capping a minimum by K caps each side.
def min_cap(+x: Nat, +y: Nat, +K: Nat) -> {Nat.min(Nat.min(x, y), K) == Nat.min(Nat.min(x, K), Nat.min(y, K)) : Nat}:
  match x y K:
    case 0n _ _: {==}
    case 1n+p 0n 0n: {==}
    case 1n+p 0n 1n+k: {==}
    case 1n+p 1n+q 0n: {==}
    case 1n+ +p 1n+ +q 1n+ +k:
      Equal.cong(Nat, Nat, v => 1n+v, Nat.min(Nat.min(p, q), k), Nat.min(Nat.min(p, k), Nat.min(q, k)), min_cap(p, q, k))

# K - x is antitone, so it turns the larger need into the smaller distance.
def sub_max(+K: Nat, +x: Nat, +y: Nat) -> {Nat.min(Nat.sub(K, x), Nat.sub(K, y)) == Nat.sub(K, Nat.max(x, y)) : Nat}:
  match K x y:
    case 0n _ _: {==}
    case 1n+ +k 0n _: min_r(1n+k, Nat.sub(1n+k, y), A.sub_le(1n+k, y))
    case 1n+ +k 1n+ +p 0n: min_l(Nat.sub(k, p), 1n+k, A.le_step(Nat.sub(k, p), k, A.sub_le(k, p)))
    case 1n+ +k 1n+ +p 1n+ +q: sub_max(k, p, q)

# One piece column: min((b + K) - h, K) = K - (h - b), with no bound on h.
def cap_cells(+b: Nat, +K: Nat, +h: Nat) -> {Nat.min(Nat.sub(Nat.add(b, K), h), K) == Nat.sub(K, Nat.sub(h, b)) : Nat}:
  match b h:
    case 0n _:
      %Equal.sym(Nat, Nat.sub(h, 0n), h, A.sub_zero(h)) : {Nat.min(Nat.sub(K, h), K) == Nat.sub(K, _) : Nat}
      min_l(Nat.sub(K, h), K, A.sub_le(K, h))
    case 1n+ +c 0n:
      %Equal.sym(Nat, Nat.sub(K, 0n), K, A.sub_zero(K)) : {Nat.min(1n+Nat.add(c, K), K) == _ : Nat}
      min_r(1n+Nat.add(c, K), K, A.le_step(K, Nat.add(c, K), MP.le_add(c, K)))
    case 1n+ +c 1n+ +g: cap_cells(c, K, g)

def kk_eq(+kind: Fast.Col, +b: Nat, +K: Nat, +n: Nat, r: {rel(K, kind, M.Cells{b, n}) == True{} : Bool}) -> {MP.kK(kind) == Nat.add(b, K) : Nat}:
  MC.nat_eq(MP.kK(kind), Nat.add(b, K), MC.and_l(Nat.is_eq(MP.kK(kind), Nat.add(b, K)), Nat.is_eq(MP.kn(kind), n),
    MC.and_r(MP.solid(kind), Bool.and(Nat.is_eq(MP.kK(kind), Nat.add(b, K)), Nat.is_eq(MP.kn(kind), n)), r)))

def kn_eq(+kind: Fast.Col, +b: Nat, +K: Nat, +n: Nat, r: {rel(K, kind, M.Cells{b, n}) == True{} : Bool}) -> {MP.kn(kind) == n : Nat}:
  MC.nat_eq(MP.kn(kind), n, MC.and_r(Nat.is_eq(MP.kK(kind), Nat.add(b, K)), Nat.is_eq(MP.kn(kind), n),
    MC.and_r(MP.solid(kind), Bool.and(Nat.is_eq(MP.kK(kind), Nat.add(b, K)), Nat.is_eq(MP.kn(kind), n)), r)))

def solid_of(+kind: Fast.Col, +b: Nat, +K: Nat, +n: Nat, r: {rel(K, kind, M.Cells{b, n}) == True{} : Bool}) -> {MP.solid(kind) == True{} : Bool}:
  MC.and_l(MP.solid(kind), Bool.and(Nat.is_eq(MP.kK(kind), Nat.add(b, K)), Nat.is_eq(MP.kn(kind), n)), r)

def cap_blank(+kind: Fast.Col, +K: Nat, +bits: U32, kle: {Nat.is_le(K, 32n) == True{} : Bool}, r: {blank(kind) == True{} : Bool}) ->
  {Nat.min(Fast.dist(kind, bits), K) == Nat.sub(K, 0n) : Nat}:
  match kind:
    case Fast.Blank{}:
      %Equal.sym(Nat, Nat.sub(K, 0n), K, A.sub_zero(K)) : {Nat.min(32n, K) == _ : Nat}
      min_r(32n, K, kle)
    case Fast.C1000{}: Empty.absurd({Nat.min(Fast.dist(Fast.C1000{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))
    case Fast.C1100{}: Empty.absurd({Nat.min(Fast.dist(Fast.C1100{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))
    case Fast.C0100{}: Empty.absurd({Nat.min(Fast.dist(Fast.C0100{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))
    case Fast.C1111{}: Empty.absurd({Nat.min(Fast.dist(Fast.C1111{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))
    case Fast.C0110{}: Empty.absurd({Nat.min(Fast.dist(Fast.C0110{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))
    case Fast.C1110{}: Empty.absurd({Nat.min(Fast.dist(Fast.C1110{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))
    case Fast.C0010{}: Empty.absurd({Nat.min(Fast.dist(Fast.C0010{}, bits), K) == Nat.sub(K, 0n) : Nat}, A.false_true(r))

# The same equalities read right to left, for rewriting.
def dist_r(+kind: Fast.Col, +h: Nat, +holes: +List<Nat>, sk: {MP.solid(kind) == True{} : Bool}, ok: {M.col_ok(M.Col{h, holes}) == True{} : Bool}) ->
  {Nat.sub(MP.kK(kind), h) == Fast.dist(kind, MC.cu(M.Col{h, holes})) : Nat}:
  Equal.sym(Nat, Fast.dist(kind, MC.cu(M.Col{h, holes})), Nat.sub(MP.kK(kind), h), MP.model_dist_same(kind, h, holes, sk, ok))

def kk_r(+kind: Fast.Col, +b: Nat, +K: Nat, +n: Nat, r: {rel(K, kind, M.Cells{b, n}) == True{} : Bool}) -> {Nat.add(b, K) == MP.kK(kind) : Nat}:
  Equal.sym(Nat, MP.kK(kind), Nat.add(b, K), kk_eq(kind, b, K, n, r))

def min_cap_r(+x: Nat, +y: Nat, +K: Nat) -> {Nat.min(Nat.min(x, K), Nat.min(y, K)) == Nat.min(Nat.min(x, y), K) : Nat}:
  Equal.sym(Nat, Nat.min(Nat.min(x, y), K), Nat.min(Nat.min(x, K), Nat.min(y, K)), min_cap(x, y, K))

def sub_max_r(+K: Nat, +x: Nat, +y: Nat) -> {Nat.sub(K, Nat.max(x, y)) == Nat.min(Nat.sub(K, x), Nat.sub(K, y)) : Nat}:
  Equal.sym(Nat, Nat.min(Nat.sub(K, x), Nat.sub(K, y)), Nat.sub(K, Nat.max(x, y)), sub_max(K, x, y))

# ===========================================================================
# 1. One window column
# ===========================================================================

# Guarantees: on a column accepted by `M.col_ok`, the `Fast` distance of a shape column capped by K is K minus the model's need `M.need(pc, col)`, for every pair of related shape and piece columns (blank ones included) and every K <= 32.
# Why it matters: fact 4 of the bridge reduces to this per-column identity, which holds without any case split on the column height.
law cap_dist:
  for +K: Nat
  for +kind: Fast.Col
  for +pc: M.PC
  for +col: M.Col
  for +kle: {Nat.is_le(K, 32n) == True{} : Bool}
  for +r: {rel(K, kind, pc) == True{} : Bool}
  for ok: {M.col_ok(col) == True{} : Bool}
  {Nat.min(Fast.dist(kind, MC.cu(col)), K) == Nat.sub(K, M.need(pc, col)) : Nat}

def cap_dist(K, kind, pc, col, kle, r, ok):
  match pc col:
    case M.Blank{} M.Col{+h, +holes}: cap_blank(kind, K, MC.cu(M.Col{h, holes}), kle, r)
    case M.Cells{+b, +n} M.Col{+h, +holes}:
      %dist_r(kind, h, holes, solid_of(kind, b, K, n, r), ok) : {Nat.min(_, K) == Nat.sub(K, Nat.sub(h, b)) : Nat}
      %kk_r(kind, b, K, n, r) : {Nat.min(Nat.sub(_, h), K) == Nat.sub(K, Nat.sub(h, b)) : Nat}
      cap_cells(b, K, h)

def cap_dist_r(+K: Nat, +kind: Fast.Col, +pc: M.PC, +col: M.Col, kle: {Nat.is_le(K, 32n) == True{} : Bool},
  r: {rel(K, kind, pc) == True{} : Bool}, ok: {M.col_ok(col) == True{} : Bool}) ->
  {Nat.sub(K, M.need(pc, col)) == Nat.min(Fast.dist(kind, MC.cu(col)), K) : Nat}:
  Equal.sym(Nat, Nat.min(Fast.dist(kind, MC.cu(col)), K), Nat.sub(K, M.need(pc, col)), cap_dist(K, kind, pc, col, kle, r, ok))

# A piece column holding the piece's lowest cell lands at most K rows down.
def anchor_b(+b: Nat, +n: Nat, +K: Nat, +kind: Fast.Col, +col: M.Col, +r: {rel(K, kind, M.Cells{b, n}) == True{} : Bool},
  ok: {M.col_ok(col) == True{} : Bool}, a: {low0(M.Cells{b, n}) == True{} : Bool}) ->
  {Nat.is_le(Fast.dist(kind, MC.cu(col)), K) == True{} : Bool}:
  match b col:
    case 0n M.Col{+h, +holes}:
      %dist_r(kind, h, holes, solid_of(kind, 0n, K, n, r), ok) : {Nat.is_le(_, K) == True{} : Bool}
      %kk_r(kind, 0n, K, n, r) : {Nat.is_le(Nat.sub(_, h), K) == True{} : Bool}
      A.sub_le(K, h)
    case 1n+t c: Empty.absurd({Nat.is_le(Fast.dist(kind, MC.cu(c)), K) == True{} : Bool}, A.false_true(a))

def anchor_le(+K: Nat, +kind: Fast.Col, +pc: M.PC, +col: M.Col, r: {rel(K, kind, pc) == True{} : Bool},
  ok: {M.col_ok(col) == True{} : Bool}, a: {low0(pc) == True{} : Bool}) ->
  {Nat.is_le(Fast.dist(kind, MC.cu(col)), K) == True{} : Bool}:
  match pc:
    case M.Blank{}: Empty.absurd({Nat.is_le(Fast.dist(kind, MC.cu(col)), K) == True{} : Bool}, A.false_true(a))
    case M.Cells{+b, +n}: anchor_b(b, n, K, kind, col, r, ok, a)

def min4_le1(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> {Nat.is_le(min4(a, b, c, d), a) == True{} : Bool}:
  A.le_trans(min4(a, b, c, d), Nat.min(a, b), a, A.min_le_l(Nat.min(a, b), Nat.min(c, d)), A.min_le_l(a, b))

def min4_le2(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> {Nat.is_le(min4(a, b, c, d), b) == True{} : Bool}:
  A.le_trans(min4(a, b, c, d), Nat.min(a, b), b, A.min_le_l(Nat.min(a, b), Nat.min(c, d)), A.min_le_r(a, b))

def min4_le3(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> {Nat.is_le(min4(a, b, c, d), c) == True{} : Bool}:
  A.le_trans(min4(a, b, c, d), Nat.min(c, d), c, A.min_le_r(Nat.min(a, b), Nat.min(c, d)), A.min_le_l(c, d))

# The least distance is at most K when one of the first three columns holds the lowest cell.
def least_le(fp: Bool, fq: Bool, +K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col,
  +P: M.PC, +Q: M.PC, +R: M.PC, +A1: M.Col, +B1: M.Col, +C1: M.Col, +D1: M.Col,
  rp: {rel(K, p, P) == True{} : Bool}, rq: {rel(K, q, Q) == True{} : Bool}, rr: {rel(K, r, R) == True{} : Bool},
  oa: {M.col_ok(A1) == True{} : Bool}, ob: {M.col_ok(B1) == True{} : Bool}, oc: {M.col_ok(C1) == True{} : Bool},
  ep: {low0(P) == fp : Bool}, eq: {low0(Q) == fq : Bool}, any: {Bool.or(fp, Bool.or(fq, low0(R))) == True{} : Bool}) ->
  {Nat.is_le(min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), K) == True{} : Bool}:
  match fp:
    case True{}: A.le_trans(min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), Fast.dist(p, MC.cu(A1)), K, min4_le1(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), anchor_le(K, p, P, A1, rp, oa, ep))
    case False{}:
      match fq:
        case True{}: A.le_trans(min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), Fast.dist(q, MC.cu(B1)), K, min4_le2(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), anchor_le(K, q, Q, B1, rq, ob, eq))
        case False{}: A.le_trans(min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), Fast.dist(r, MC.cu(C1)), K, min4_le3(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1))), anchor_le(K, r, R, C1, rr, oc, any))

# ===========================================================================
# 2. The window (fact 4)
# ===========================================================================

# Guarantees: on four columns accepted by `M.col_ok`, under related shape and piece columns of which one of the first three holds the piece's lowest cell, the least `Fast` distance over the window is K minus `M.base`, for every K <= 32.
# Why it matters: fact 4 of the bridge; the drop shift of `Fast.play` is K - y where y is the model's landing row.
law window_land:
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
  for +rp: {rel(K, p, P) == True{} : Bool}
  for +rq: {rel(K, q, Q) == True{} : Bool}
  for +rr: {rel(K, r, R) == True{} : Bool}
  for rs: {rel(K, s, S) == True{} : Bool}
  for +oa: {M.col_ok(A1) == True{} : Bool}
  for +ob: {M.col_ok(B1) == True{} : Bool}
  for +oc: {M.col_ok(C1) == True{} : Bool}
  for od: {M.col_ok(D1) == True{} : Bool}
  for any: {anchor(P, Q, R) == True{} : Bool}
  {min4(Fast.dist(p, MC.cu(A1)), Fast.dist(q, MC.cu(B1)), Fast.dist(r, MC.cu(C1)), Fast.dist(s, MC.cu(D1)))
    == Nat.sub(K, M.base(M.W4{A1, B1, C1, D1}, M.Shape{P, Q, R, S, width, tall, cells})) : Nat}

def window_land(K, p, q, r, s, P, Q, R, S, A1, B1, C1, D1, width, tall, cells, kle, rp, rq, rr, rs, oa, ob, oc, od, any):
  +da = Fast.dist(p, MC.cu(A1))
  +db = Fast.dist(q, MC.cu(B1))
  +dc = Fast.dist(r, MC.cu(C1))
  +dd = Fast.dist(s, MC.cu(D1))
  +na = M.need(P, A1)
  +nb = M.need(Q, B1)
  +nc = M.need(R, C1)
  +nd = M.need(S, D1)
  +le = least_le(low0(P), low0(Q), K, p, q, r, s, P, Q, R, A1, B1, C1, D1, rp, rq, rr, oa, ob, oc, {==}, {==}, any)
  %min_l(min4(da, db, dc, dd), K, le) :
    {_ == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %min_cap_r(Nat.min(da, db), Nat.min(dc, dd), K) : {_ == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %min_cap_r(da, db, K) : {Nat.min(_, Nat.min(Nat.min(dc, dd), K)) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %min_cap_r(dc, dd, K) : {Nat.min(Nat.min(Nat.min(da, K), Nat.min(db, K)), _) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %cap_dist_r(K, p, P, A1, kle, rp, oa) : {Nat.min(Nat.min(_, Nat.min(db, K)), Nat.min(Nat.min(dc, K), Nat.min(dd, K))) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %cap_dist_r(K, q, Q, B1, kle, rq, ob) : {Nat.min(Nat.min(Nat.sub(K, na), _), Nat.min(Nat.min(dc, K), Nat.min(dd, K))) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %cap_dist_r(K, r, R, C1, kle, rr, oc) : {Nat.min(Nat.min(Nat.sub(K, na), Nat.sub(K, nb)), Nat.min(_, Nat.min(dd, K))) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %cap_dist_r(K, s, S, D1, kle, rs, od) : {Nat.min(Nat.min(Nat.sub(K, na), Nat.sub(K, nb)), Nat.min(Nat.sub(K, nc), _)) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %sub_max_r(K, na, nb) : {Nat.min(_, Nat.min(Nat.sub(K, nc), Nat.sub(K, nd))) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  %sub_max_r(K, nc, nd) : {Nat.min(Nat.sub(K, Nat.max(na, nb)), _) == Nat.sub(K, Nat.max(Nat.max(na, nb), Nat.max(nc, nd))) : Nat}
  sub_max(K, Nat.max(na, nb), Nat.max(nc, nd))
