import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC

# Row clears on one model column (Proofs/Model.bend, fact 7).
#
# Clearing the increasing full rows R moves every kept row down by the
# number of cleared rows below it. Read backwards, row i of the cleared
# column is row `ups(R, i)` of the old one:
#
#   ups([3, 5], i)    i = 0 1 2 3 4 5 ...
#                         0 1 2 4 6 7 ...
#
# `clear_bit` proves `M.clear_col` agrees with that on every row: its
# `lower` moves each hole z to z - below(R, z), which is the inverse of
# `ups` (`clear_cmp`), and `uncover` does not change any row (`uncover_bit`).

# The old row of row i after clearing the increasing rows R.
def ups(R: +List<Nat>, +i: Nat) -> Nat:
  match R:
    case Nil{}: i
    case Con{x, rest}: Bool.pick(Nat, Nat.is_lt(i, x), i, ups(rest, 1n+i))

# Strictly increasing, every element at least lo.
def asc(L: +List<Nat>, +lo: Nat) -> Bool:
  match L:
    case Nil{}: True{}
    case Con{+x, rest}: Bool.and(Nat.is_le(lo, x), asc(rest, 1n+x))

# Every element below b.
def blw(L: +List<Nat>, +b: Nat) -> Bool:
  match L:
    case Nil{}: True{}
    case Con{x, rest}: Bool.and(Nat.is_lt(x, b), blw(rest, b))

# No hole is a cleared row.
def disj(holes: +List<Nat>, +R: +List<Nat>) -> Bool:
  match holes:
    case Nil{}: True{}
    case Con{z, rest}: Bool.and(Bool.not(M.member(z, R)), disj(rest, R))

# ---------------------------------------------------------------------------
# Order facts.

def or_l(+a: Bool, b: Bool, e: {Bool.or(a, b) == False{} : Bool}) -> {a == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}: e

def or_r(a: Bool, +b: Bool, e: {Bool.or(a, b) == False{} : Bool}) -> {b == False{} : Bool}:
  match a:
    case False{}: e
    case True{}: Empty.absurd({b == False{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, e)))

def not_true(+b: Bool, e: {Bool.not(b) == True{} : Bool}) -> {b == False{} : Bool}:
  match b:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(e))

def cmp_lt(+a: Nat, +b: Nat, lt: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.cmp(a, b) == LT{} : Cmp}:
  match a b:
    case 0n 0n: Empty.absurd({EQ{} == LT{} : Cmp}, A.false_true(lt))
    case 0n 1n+k: {==}
    case 1n+j 0n: Empty.absurd({GT{} == LT{} : Cmp}, A.false_true(lt))
    case 1n+j 1n+k: cmp_lt(j, k, lt)

def cmp_gt(+a: Nat, +b: Nat, lt: {Nat.is_lt(b, a) == True{} : Bool}) -> {Nat.cmp(a, b) == GT{} : Cmp}:
  match a b:
    case 0n 0n: Empty.absurd({EQ{} == GT{} : Cmp}, A.false_true(lt))
    case 0n 1n+k: Empty.absurd({LT{} == GT{} : Cmp}, A.false_true(lt))
    case 1n+j 0n: {==}
    case 1n+j 1n+k: cmp_gt(j, k, lt)

def lt_le_lt(+a: Nat, +b: Nat, +c: Nat, ab: {Nat.is_lt(a, b) == True{} : Bool}, bc: {Nat.is_le(b, c) == True{} : Bool}) ->
  {Nat.is_lt(a, c) == True{} : Bool}:
  A.succ_le_lt(a, c, A.le_trans(1n+a, b, c, A.lt_succ_le(a, b, ab), bc))

def le_ne_lt(+a: Nat, +b: Nat, le: {Nat.is_le(a, b) == True{} : Bool}, ne: {Nat.is_eq(a, b) == False{} : Bool}) ->
  {Nat.is_lt(a, b) == True{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))
    case 0n 1n+k: {==}
    case 1n+j 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(le))
    case 1n+j 1n+k: le_ne_lt(j, k, le, ne)

def le_succ(+n: Nat) -> {Nat.is_le(n, 1n+n) == True{} : Bool}:
  A.le_step(n, n, A.le_refl(n))

def pick_le(+i: Nat, c: Bool, +v: Nat, le: {Nat.is_le(i, v) == True{} : Bool}) ->
  {Nat.is_le(i, Bool.pick(Nat, c, i, v)) == True{} : Bool}:
  match c:
    case True{}: A.le_refl(i)
    case False{}: le

# The old row is never below the new one.
def ups_ge(R: +List<Nat>, +i: Nat) -> {Nat.is_le(i, ups(R, i)) == True{} : Bool}:
  match R:
    case Nil{}: A.le_refl(i)
    case Con{+x, +rest}:
      pick_le(i, Nat.is_lt(i, x), ups(rest, 1n+i), A.le_trans(i, 1n+i, ups(rest, 1n+i), le_succ(i), ups_ge(rest, 1n+i)))

def sub_succ_le(+z: Nat, +b: Nat, +y: Nat, e: {Nat.is_le(1n+y, Nat.sub(z, b)) == True{} : Bool}) ->
  {Nat.is_le(y, Nat.sub(z, 1n+b)) == True{} : Bool}:
  match z b:
    case 0n _: Empty.absurd({Nat.is_le(y, 0n) == True{} : Bool}, A.false_true(e))
    case 1n+ +k 0n:
      %Equal.sym(Nat, Nat.sub(k, 0n), k, A.sub_zero(k)) : {Nat.is_le(y, _) == True{} : Bool}
      e
    case 1n+k 1n+c: sub_succ_le(k, c, y, e)

def sub_cmp(+z: Nat, +b: Nat, +i: Nat, pos: {Nat.is_le(1n, Nat.sub(z, b)) == True{} : Bool}) ->
  {Nat.cmp(i, Nat.sub(z, 1n+b)) == Nat.cmp(1n+i, Nat.sub(z, b)) : Cmp}:
  match z b:
    case 0n _: Empty.absurd({Nat.cmp(i, 0n) == Nat.cmp(1n+i, 0n) : Cmp}, A.false_true(pos))
    case 1n+ +k 0n:
      %Equal.sym(Nat, Nat.sub(k, 0n), k, A.sub_zero(k)) : {Nat.cmp(i, _) == Nat.cmp(i, k) : Cmp}
      {==}
    case 1n+k 1n+c: sub_cmp(k, c, i, pos)

def pos_nil(+x: Nat, +z: Nat, lt: {Nat.is_lt(x, z) == True{} : Bool}) -> {Nat.is_le(1n+x, Nat.sub(z, 0n)) == True{} : Bool}:
  %Equal.sym(Nat, Nat.sub(z, 0n), z, A.sub_zero(z)) : {Nat.is_le(1n+x, _) == True{} : Bool}
  A.lt_succ_le(x, z, lt)

def pos_con(+y: Nat, +rest: +List<Nat>, +x: Nat, +z: Nat, xy: {Nat.is_le(1n+x, y) == True{} : Bool},
  ih: {Nat.is_lt(y, z) == True{} : Bool} -> {Nat.is_le(1n+y, Nat.sub(z, M.below(rest, z))) == True{} : Bool},
  lt: {Nat.is_lt(x, z) == True{} : Bool}, cut: A.RowCut(y, z)) ->
  {Nat.is_le(1n+x, Nat.sub(z, Bool.pick(Nat, Nat.is_lt(y, z), 1n+M.below(rest, z), 0n))) == True{} : Bool}:
  match cut:
    case Inl{+yz}:
      %Equal.sym(Bool, Nat.is_lt(y, z), True{}, yz) : {Nat.is_le(1n+x, Nat.sub(z, Bool.pick(Nat, _, 1n+M.below(rest, z), 0n))) == True{} : Bool}
      A.le_trans(1n+x, y, Nat.sub(z, 1n+M.below(rest, z)), xy, sub_succ_le(z, M.below(rest, z), y, ih(yz)))
    case Inr{zy}:
      %Equal.sym(Bool, Nat.is_lt(y, z), False{}, MC.le_not_lt(z, y, zy)) : {Nat.is_le(1n+x, Nat.sub(z, Bool.pick(Nat, _, 1n+M.below(rest, z), 0n))) == True{} : Bool}
      pos_nil(x, z, lt)

# The kept rows below z: z - below(L, z) stays above every row below L.
def pos_ge(L: +List<Nat>, +x: Nat, +z: Nat, +asc_l: {asc(L, 1n+x) == True{} : Bool}, lt: {Nat.is_lt(x, z) == True{} : Bool}) ->
  {Nat.is_le(1n+x, Nat.sub(z, M.below(L, z))) == True{} : Bool}:
  match L:
    case Nil{}: pos_nil(x, z, lt)
    case Con{+y, +rest}:
      +ar = MC.and_r(Nat.is_le(1n+x, y), asc(rest, 1n+y), asc_l)
      pos_con(y, rest, x, z, MC.and_l(Nat.is_le(1n+x, y), asc(rest, 1n+y), asc_l), e => pos_ge(rest, y, z, ar, e), lt, A.cut(y, z))

def sub0(+z: Nat) -> {z == Nat.sub(z, 0n) : Nat}:
  Equal.sym(Nat, Nat.sub(z, 0n), z, A.sub_zero(z))

def cmp_con(+x: Nat, +rest: +List<Nat>, +i: Nat, +z: Nat, +ascr: {asc(rest, 1n+x) == True{} : Bool},
  zx: {Nat.is_eq(z, x) == False{} : Bool},
  ih: {Nat.cmp(1n+i, Nat.sub(z, M.below(rest, z))) == Nat.cmp(ups(rest, 1n+i), z) : Cmp},
  cxz: A.RowCut(x, z), cix: A.RowCut(i, x)) ->
  {Nat.cmp(i, Nat.sub(z, Bool.pick(Nat, Nat.is_lt(x, z), 1n+M.below(rest, z), 0n))) == Nat.cmp(Bool.pick(Nat, Nat.is_lt(i, x), i, ups(rest, 1n+i)), z) : Cmp}:
  match cxz cix:
    case Inl{+xz} Inl{+ix}:
      %Equal.sym(Bool, Nat.is_lt(x, z), True{}, xz) :
        {Nat.cmp(i, Nat.sub(z, Bool.pick(Nat, _, 1n+M.below(rest, z), 0n))) == Nat.cmp(Bool.pick(Nat, Nat.is_lt(i, x), i, ups(rest, 1n+i)), z) : Cmp}
      %Equal.sym(Bool, Nat.is_lt(i, x), True{}, ix) :
        {Nat.cmp(i, Nat.sub(z, 1n+M.below(rest, z))) == Nat.cmp(Bool.pick(Nat, _, i, ups(rest, 1n+i)), z) : Cmp}
      +sz = sub_succ_le(z, M.below(rest, z), x, pos_ge(rest, x, z, ascr, xz))
      %Equal.sym(Cmp, Nat.cmp(i, Nat.sub(z, 1n+M.below(rest, z))), LT{}, cmp_lt(i, Nat.sub(z, 1n+M.below(rest, z)), lt_le_lt(i, x, Nat.sub(z, 1n+M.below(rest, z)), ix, sz))) :
        {_ == Nat.cmp(i, z) : Cmp}
      Equal.sym(Cmp, Nat.cmp(i, z), LT{}, cmp_lt(i, z, lt_le_lt(i, x, z, ix, MC.lt_le(x, z, xz))))
    case Inl{+xz} Inr{xi}:
      %Equal.sym(Bool, Nat.is_lt(x, z), True{}, xz) :
        {Nat.cmp(i, Nat.sub(z, Bool.pick(Nat, _, 1n+M.below(rest, z), 0n))) == Nat.cmp(Bool.pick(Nat, Nat.is_lt(i, x), i, ups(rest, 1n+i)), z) : Cmp}
      %Equal.sym(Bool, Nat.is_lt(i, x), False{}, MC.le_not_lt(x, i, xi)) :
        {Nat.cmp(i, Nat.sub(z, 1n+M.below(rest, z))) == Nat.cmp(Bool.pick(Nat, _, i, ups(rest, 1n+i)), z) : Cmp}
      +pos = A.le_trans(1n, 1n+x, Nat.sub(z, M.below(rest, z)), A.zero_le(x), pos_ge(rest, x, z, ascr, xz))
      %Equal.sym(Cmp, Nat.cmp(i, Nat.sub(z, 1n+M.below(rest, z))), Nat.cmp(1n+i, Nat.sub(z, M.below(rest, z))), sub_cmp(z, M.below(rest, z), i, pos)) :
        {_ == Nat.cmp(ups(rest, 1n+i), z) : Cmp}
      ih
    case Inr{+zx2} Inl{ix}:
      %Equal.sym(Bool, Nat.is_lt(x, z), False{}, MC.le_not_lt(z, x, zx2)) :
        {Nat.cmp(i, Nat.sub(z, Bool.pick(Nat, _, 1n+M.below(rest, z), 0n))) == Nat.cmp(Bool.pick(Nat, Nat.is_lt(i, x), i, ups(rest, 1n+i)), z) : Cmp}
      %Equal.sym(Bool, Nat.is_lt(i, x), True{}, ix) :
        {Nat.cmp(i, Nat.sub(z, 0n)) == Nat.cmp(Bool.pick(Nat, _, i, ups(rest, 1n+i)), z) : Cmp}
      %sub0(z) : {Nat.cmp(i, _) == Nat.cmp(i, z) : Cmp}
      {==}
    case Inr{+zx2} Inr{+xi}:
      %Equal.sym(Bool, Nat.is_lt(x, z), False{}, MC.le_not_lt(z, x, zx2)) :
        {Nat.cmp(i, Nat.sub(z, Bool.pick(Nat, _, 1n+M.below(rest, z), 0n))) == Nat.cmp(Bool.pick(Nat, Nat.is_lt(i, x), i, ups(rest, 1n+i)), z) : Cmp}
      %Equal.sym(Bool, Nat.is_lt(i, x), False{}, MC.le_not_lt(x, i, xi)) :
        {Nat.cmp(i, Nat.sub(z, 0n)) == Nat.cmp(Bool.pick(Nat, _, i, ups(rest, 1n+i)), z) : Cmp}
      %sub0(z) : {Nat.cmp(i, _) == Nat.cmp(ups(rest, 1n+i), z) : Cmp}
      +zlx = le_ne_lt(z, x, zx2, zx)
      %Equal.sym(Cmp, Nat.cmp(i, z), GT{}, cmp_gt(i, z, lt_le_lt(z, x, i, zlx, xi))) : {_ == Nat.cmp(ups(rest, 1n+i), z) : Cmp}
      Equal.sym(Cmp, Nat.cmp(ups(rest, 1n+i), z), GT{}, cmp_gt(ups(rest, 1n+i), z,
        lt_le_lt(z, x, ups(rest, 1n+i), zlx, A.le_trans(x, i, ups(rest, 1n+i), xi,
          A.le_trans(i, 1n+i, ups(rest, 1n+i), le_succ(i), ups_ge(rest, 1n+i))))))

# Comparing with a row z that is not cleared: row i sits below z's new
# row exactly when its old row `ups(R, i)` sits below z.
def clear_cmp(R: +List<Nat>, +i: Nat, +z: Nat, +lo: Nat, +asc_r: {asc(R, lo) == True{} : Bool},
  +mem: {M.member(z, R) == False{} : Bool}) ->
  {Nat.cmp(i, Nat.sub(z, M.below(R, z))) == Nat.cmp(ups(R, i), z) : Cmp}:
  match R:
    case Nil{}:
      %sub0(z) : {Nat.cmp(i, _) == Nat.cmp(i, z) : Cmp}
      {==}
    case Con{+x, +rest}:
      +ascr = MC.and_r(Nat.is_le(lo, x), asc(rest, 1n+x), asc_r)
      cmp_con(x, rest, i, z, ascr, or_l(Nat.is_eq(z, x), M.member(z, rest), mem),
        clear_cmp(rest, 1n+i, z, 1n+x, ascr, or_r(Nat.is_eq(z, x), M.member(z, rest), mem)),
        A.cut(x, z), A.cut(i, x))

# A hole z of the column moves to row z - below(R, z), and row i is that
# hole exactly when its old row is z.
def lower_mem(holes: +List<Nat>, +R: +List<Nat>, +i: Nat, +lo: Nat, +asc_r: {asc(R, lo) == True{} : Bool},
  +dj: {disj(holes, R) == True{} : Bool}) ->
  {M.member(i, M.lower(R, holes)) == M.member(ups(R, i), holes) : Bool}:
  match holes:
    case Nil{}: {==}
    case Con{+z, +rest}:
      +mz = not_true(M.member(z, R), MC.and_l(Bool.not(M.member(z, R)), disj(rest, R), dj))
      +e1 = Equal.cong(Cmp, Bool, c => Cmp.is_eq(c), Nat.cmp(i, Nat.sub(z, M.below(R, z))), Nat.cmp(ups(R, i), z), clear_cmp(R, i, z, lo, asc_r, mz))
      %Equal.sym(Bool, Nat.is_eq(i, Nat.sub(z, M.below(R, z))), Nat.is_eq(ups(R, i), z), e1) :
        {Bool.or(_, M.member(i, M.lower(R, rest))) == Bool.or(Nat.is_eq(ups(R, i), z), M.member(ups(R, i), rest)) : Bool}
      %Equal.sym(Bool, M.member(i, M.lower(R, rest)), M.member(ups(R, i), rest), lower_mem(rest, R, i, lo, asc_r, MC.and_r(Bool.not(M.member(z, R)), disj(rest, R), dj))) :
        {Bool.or(Nat.is_eq(ups(R, i), z), _) == Bool.or(Nat.is_eq(ups(R, i), z), M.member(ups(R, i), rest)) : Bool}
      {==}

def count_below(R: +List<Nat>, +h: Nat, +bl: {blw(R, h) == True{} : Bool}) -> {M.count(R) == M.below(R, h) : Nat}:
  match R:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, Nat.is_lt(x, h), True{}, MC.and_l(Nat.is_lt(x, h), blw(rest, h), bl)) :
        {1n+M.count(rest) == Bool.pick(Nat, _, 1n+M.below(rest, h), 0n) : Nat}
      Equal.cong(Nat, Nat, v => 1n+v, M.count(rest), M.below(rest, h), count_below(rest, h, MC.and_r(Nat.is_lt(x, h), blw(rest, h), bl)))

def mem_blw(L: +List<Nat>, +b: Nat, +r: Nat, +bl: {blw(L, b) == True{} : Bool}, +le: {Nat.is_le(b, r) == True{} : Bool}) ->
  {M.member(r, L) == False{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, Nat.is_eq(r, x), False{}, MC.lt_ne(x, r, lt_le_lt(x, b, r, MC.and_l(Nat.is_lt(x, b), blw(rest, b), bl), le))) :
        {Bool.or(_, M.member(r, rest)) == False{} : Bool}
      mem_blw(rest, b, r, MC.and_r(Nat.is_lt(x, b), blw(rest, b), bl), le)

def bcut(+b: Bool) -> Either<&2, &2, {b == True{} : Bool}, {b == False{} : Bool}>:
  match b:
    case True{}: Inl{{==}}
    case False{}: Inr{{==}}

def top_bit(+i: Nat, +x: Nat, +m: Bool) ->
  {Bool.and(Nat.is_lt(i, x), Bool.not(m)) == Bool.and(Nat.is_lt(i, 1n+x), Bool.not(Bool.or(Nat.is_eq(i, x), m))) : Bool}:
  match i x:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+ +j 0n:
      %Equal.sym(Bool, Nat.is_lt(j, 0n), False{}, MC.lt_zero(j)) : {False{} == Bool.and(_, Bool.not(Bool.or(False{}, m))) : Bool}
      {==}
    case 1n+j 1n+k: top_bit(j, k, m)

def unc_con(+x: Nat, +rest: +List<Nat>, +h: Nat, +i: Nat,
  ih: {M.filled(i, M.uncover(rest, x)) == M.filled(i, M.Col{x, rest}) : Bool},
  c: Either<&2, &2, {Nat.is_eq(1n+x, h) == True{} : Bool}, {Nat.is_eq(1n+x, h) == False{} : Bool}>) ->
  {M.filled(i, Bool.pick(M.Col, Nat.is_eq(1n+x, h), M.uncover(rest, x), M.Col{h, Con{x, rest}})) == M.filled(i, M.Col{h, Con{x, rest}}) : Bool}:
  match c:
    case Inl{+e}:
      %Equal.sym(Bool, Nat.is_eq(1n+x, h), True{}, e) :
        {M.filled(i, Bool.pick(M.Col, _, M.uncover(rest, x), M.Col{h, Con{x, rest}})) == M.filled(i, M.Col{h, Con{x, rest}}) : Bool}
      %Equal.sym(Bool, M.filled(i, M.uncover(rest, x)), M.filled(i, M.Col{x, rest}), ih) :
        {_ == M.filled(i, M.Col{h, Con{x, rest}}) : Bool}
      %MC.nat_eq(1n+x, h, e) : {M.filled(i, M.Col{x, rest}) == M.filled(i, M.Col{_, Con{x, rest}}) : Bool}
      top_bit(i, x, M.member(i, rest))
    case Inr{e}:
      %Equal.sym(Bool, Nat.is_eq(1n+x, h), False{}, e) :
        {M.filled(i, Bool.pick(M.Col, _, M.uncover(rest, x), M.Col{h, Con{x, rest}})) == M.filled(i, M.Col{h, Con{x, rest}}) : Bool}
      {==}

# Dropping a top that rests on a hole changes no row.
def uncover_bit(L: +List<Nat>, +h: Nat, +i: Nat) -> {M.filled(i, M.uncover(L, h)) == M.filled(i, M.Col{h, L}) : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}: unc_con(x, rest, h, i, uncover_bit(rest, x, i), bcut(Nat.is_eq(1n+x, h)))

# ===========================================================================
# 1. One cleared column, row by row (fact 7)
# ===========================================================================

# Guarantees: after `M.clear_col` removes the increasing rows R (all below the column top, none a hole), row i is filled exactly when old row `ups(R, i)` was.
# Why it matters: the model clear moves rows like the game's clear, which removes the same rows from every column word.
law clear_bit:
  for +R: +List<Nat>
  for +h: Nat
  for +holes: +List<Nat>
  for +i: Nat
  for +lo: Nat
  for +asc_r: {asc(R, lo) == True{} : Bool}
  for +bl: {blw(R, h) == True{} : Bool}
  for +dj: {disj(holes, R) == True{} : Bool}
  {M.filled(i, M.clear_col(R, M.count(R), M.Col{h, holes})) == M.filled(ups(R, i), M.Col{h, holes}) : Bool}

def clear_bit(R, h, holes, i, lo, asc_r, bl, dj):
  %Equal.sym(Bool, M.filled(i, M.uncover(M.lower(R, holes), Nat.sub(h, M.count(R)))), M.filled(i, M.Col{Nat.sub(h, M.count(R)), M.lower(R, holes)}), uncover_bit(M.lower(R, holes), Nat.sub(h, M.count(R)), i)) :
    {_ == M.filled(ups(R, i), M.Col{h, holes}) : Bool}
  %Equal.sym(Nat, M.count(R), M.below(R, h), count_below(R, h, bl)) :
    {Bool.and(Nat.is_lt(i, Nat.sub(h, _)), Bool.not(M.member(i, M.lower(R, holes)))) == M.filled(ups(R, i), M.Col{h, holes}) : Bool}
  +e_lt = Equal.cong(Cmp, Bool, c => Cmp.is_lt(c), Nat.cmp(i, Nat.sub(h, M.below(R, h))), Nat.cmp(ups(R, i), h), clear_cmp(R, i, h, lo, asc_r, mem_blw(R, h, h, bl, A.le_refl(h))))
  %Equal.sym(Bool, Nat.is_lt(i, Nat.sub(h, M.below(R, h))), Nat.is_lt(ups(R, i), h), e_lt) :
    {Bool.and(_, Bool.not(M.member(i, M.lower(R, holes)))) == M.filled(ups(R, i), M.Col{h, holes}) : Bool}
  %Equal.sym(Bool, M.member(i, M.lower(R, holes)), M.member(ups(R, i), holes), lower_mem(holes, R, i, lo, asc_r, dj)) :
    {Bool.and(Nat.is_lt(ups(R, i), h), Bool.not(_)) == M.filled(ups(R, i), M.Col{h, holes}) : Bool}
  {==}
