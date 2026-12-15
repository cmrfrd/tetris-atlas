import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelClear.bend as MCl

# The game's row clear on one column word (Proofs/Model.bend, fact 7).
#
# `Fast.clear` (equal to `G.clear` by `fast_clear_same`) removes the
# lowest row of the full-row mask from every column, then repeats with the
# mask's own bit removed:
#
#   mask rows [3, 5]   step 1 drops row 3   mask becomes [4]   step 2 drops row 4
#
# On a column word whose row i reads old row upsr(Q, i), dropping row x
# gives the word that reads upsr(x :: Q, i) (`drop_word`). After all steps
# the rows read are ups(R, i) (`clear_link`), which is what the model's
# cleared column holds (`MCl.clear_bit`); `model_clear_same` joins them.

def pred(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

def dec(L: +List<Nat>) -> +List<Nat>:
  match L:
    case Nil{}: []
    case Con{x, rest}: Con{pred(x), dec(rest)}

def ups1(+x: Nat, +i: Nat) -> Nat:
  MCl.ups(Con{x, []}, i)

# Row i reads old row upsr(Q, i): Q holds the dropped rows, latest first.
def upsr(Q: +List<Nat>, +i: Nat) -> Nat:
  match Q:
    case Nil{}: i
    case Con{x, rest}: upsr(rest, ups1(x, i))

def dw(n: Nat, +r: Nat, +Q: +List<Nat>, +col: M.Col) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p: WCon{M.filled(upsr(Q, r), col), dw(p, 1n+r, Q, col)}

# Fast.clear on one column, with the same fuel, mask steps and stop test.
def cl(fuel: Nat, +mask: U32, x: U32, done: Bool) -> U32:
  match fuel done:
    case 0n _: x
    case 1n+p True{}: x
    case 1n+p False{}:
      +next = Fast.drop_col(mask, mask)
      cl(p, next, Fast.drop_col(mask, x), U32.is_zero(next))

# The dropped rows in drop order, the latest first.
def acc(fuel: Nat, L: +List<Nat>, Q: +List<Nat>) -> +List<Nat>:
  match fuel:
    case 0n: Q
    case 1n+p:
      match L:
        case Nil{}: Q
        case Con{x, rest}: acc(p, dec(rest), Con{x, Q})

# ---------------------------------------------------------------------------
# Order facts.

def lt_ne2(+a: Nat, +b: Nat, +lt: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_eq(a, b) == False{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool}, A.false_true(lt))
    case 0n 1n+k: {==}
    case 1n+j 0n: {==}
    case 1n+j 1n+k: lt_ne2(j, k, lt)

def le_le_eq(+a: Nat, +b: Nat, +ab: {Nat.is_le(a, b) == True{} : Bool}, +ba: {Nat.is_le(b, a) == True{} : Bool}) ->
  {Nat.is_eq(a, b) == True{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({False{} == True{} : Bool}, A.false_true(ba))
    case 1n+j 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(ab))
    case 1n+j 1n+k: le_le_eq(j, k, ab, ba)

def or_true(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def succ_pick(c: Bool, +a: Nat, +b: Nat) -> {Bool.pick(Nat, c, 1n+a, 1n+b) == 1n+Bool.pick(Nat, c, a, b) : Nat}:
  match c:
    case True{}: {==}
    case False{}: {==}

def mem_asc_below(L: +List<Nat>, +lo: Nat, +r: Nat, +asc_l: {MCl.asc(L, lo) == True{} : Bool}, +lt: {Nat.is_lt(r, lo) == True{} : Bool}) ->
  {M.member(r, L) == False{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+y, +rest}:
      +ry = MCl.lt_le_lt(r, lo, y, lt, MC.and_l(Nat.is_le(lo, y), MCl.asc(rest, 1n+y), asc_l))
      %Equal.sym(Bool, Nat.is_eq(r, y), False{}, lt_ne2(r, y, ry)) : {Bool.or(_, M.member(r, rest)) == False{} : Bool}
      mem_asc_below(rest, 1n+y, r, MC.and_r(Nat.is_le(lo, y), MCl.asc(rest, 1n+y), asc_l), MCl.lt_le_lt(r, y, 1n+y, ry, MCl.le_succ(y)))

def asc_dec(L: +List<Nat>, +lo: Nat, +asc_l: {MCl.asc(L, 1n+lo) == True{} : Bool}) -> {MCl.asc(dec(L), lo) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{0n, +rest}: Empty.absurd({MCl.asc(Con{0n, dec(rest)}, lo) == True{} : Bool}, A.false_true(MC.and_l(Nat.is_le(1n+lo, 0n), MCl.asc(rest, 1n), asc_l)))
    case Con{1n+ +y, +rest}:
      +ar = MC.and_r(Nat.is_le(lo, y), MCl.asc(rest, 2n+y), asc_l)
      %Equal.sym(Bool, Nat.is_le(lo, y), True{}, MC.and_l(Nat.is_le(lo, y), MCl.asc(rest, 2n+y), asc_l)) :
        {Bool.and(_, MCl.asc(dec(rest), 1n+y)) == True{} : Bool}
      asc_dec(rest, 1n+y, ar)

def asc_low(L: +List<Nat>, +lo: Nat, +asc_l: {MCl.asc(L, lo) == True{} : Bool}) -> {MCl.asc(L, 0n) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+y, rest}:
      %Equal.sym(Bool, Nat.is_le(0n, y), True{}, A.zero_le(y)) : {Bool.and(_, MCl.asc(rest, 1n+y)) == True{} : Bool}
      MC.and_r(Nat.is_le(lo, y), MCl.asc(rest, 1n+y), asc_l)

def pred_lt(+x: Nat, +b: Nat, +lt: {Nat.is_lt(x, b) == True{} : Bool}) -> {Nat.is_lt(pred(x), b) == True{} : Bool}:
  match x:
    case 0n: lt
    case 1n+ +k: MCl.lt_le_lt(k, 1n+k, b, MC.lt_self(k), MC.lt_le(1n+k, b, lt))

def blw_dec(L: +List<Nat>, +b: Nat, +bl: {MCl.blw(L, b) == True{} : Bool}) -> {MCl.blw(dec(L), b) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      +br = MC.and_r(Nat.is_lt(x, b), MCl.blw(rest, b), bl)
      %Equal.sym(Bool, Nat.is_lt(pred(x), b), True{}, pred_lt(x, b, MC.and_l(Nat.is_lt(x, b), MCl.blw(rest, b), bl))) :
        {Bool.and(_, MCl.blw(dec(rest), b)) == True{} : Bool}
      blw_dec(rest, b, br)

def count_dec(L: +List<Nat>) -> {M.count(dec(L)) == M.count(L) : Nat}:
  match L:
    case Nil{}: {==}
    case Con{x, rest}: Equal.cong(Nat, Nat, v => 1n+v, M.count(dec(rest)), M.count(rest), count_dec(rest))

# Row 1 + j of L is row j of L moved down one.
def mem_dec(L: +List<Nat>, +j: Nat, +lo: Nat, +asc_l: {MCl.asc(L, 1n+lo) == True{} : Bool}) ->
  {M.member(1n+j, L) == M.member(j, dec(L)) : Bool}:
  match L:
    case Nil{}: {==}
    case Con{0n, +rest}: Empty.absurd({M.member(1n+j, Con{0n, rest}) == M.member(j, dec(Con{0n, rest})) : Bool}, A.false_true(MC.and_l(Nat.is_le(1n+lo, 0n), MCl.asc(rest, 1n), asc_l)))
    case Con{1n+ +y, +rest}:
      %Equal.sym(Bool, M.member(1n+j, rest), M.member(j, dec(rest)), mem_dec(rest, j, 1n+y, MC.and_r(Nat.is_le(lo, y), MCl.asc(rest, 2n+y), asc_l))) :
        {Bool.or(Nat.is_eq(j, y), _) == Bool.or(Nat.is_eq(j, y), M.member(j, dec(rest))) : Bool}
      {==}

def upsr_ge(Q: +List<Nat>, +i: Nat) -> {Nat.is_le(i, upsr(Q, i)) == True{} : Bool}:
  match Q:
    case Nil{}: A.le_refl(i)
    case Con{+x, +rest}:
      A.le_trans(i, ups1(x, i), upsr(rest, ups1(x, i)), MCl.ups_ge(Con{x, []}, i), upsr_ge(rest, ups1(x, i)))

def eq_refl(+x: Nat) -> {Nat.is_eq(x, x) == True{} : Bool}:
  le_le_eq(x, x, A.le_refl(x), A.le_refl(x))

def bound_step(+h: Nat, +q: Nat, +r: Nat, +b: {Nat.is_le(h, 2n+Nat.add(q, r)) == True{} : Bool}) ->
  {Nat.is_le(h, 1n+Nat.add(q, 1n+r)) == True{} : Bool}:
  A.le_right(h, 2n+Nat.add(q, r), 1n+Nat.add(q, 1n+r),
    Equal.cong(Nat, Nat, v => 1n+v, 1n+Nat.add(q, r), Nat.add(q, 1n+r), Equal.sym(Nat, Nat.add(q, 1n+r), 1n+Nat.add(q, r), A.add_succ(q, r))), b)

def blw_eq(L: +List<Nat>, +b: Nat, +c: Nat, e: {b == c : Nat}, bl: {MCl.blw(L, b) == True{} : Bool}) -> {MCl.blw(L, c) == True{} : Bool}:
  %e : {MCl.blw(L, _) == True{} : Bool}
  bl

# ---------------------------------------------------------------------------
# One step of the game's clear on a column word.

def spw(+p: Nat, +r: Nat, +x: Nat, +Q: +List<Nat>, +h: Nat, +holes: +List<Nat>, +xr: {Nat.is_le(x, r) == True{} : Bool},
  +bound: {Nat.is_le(h, 1n+Nat.add(p, r)) == True{} : Bool}) ->
  {Word.shr.pad(p, dw(p, 1n+r, Q, M.Col{h, holes})) == dw(1n+p, r, Con{x, Q}, M.Col{h, holes}) : Word(1n+p)}:
  match p:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(r, x), False{}, MC.le_not_lt(x, r, xr)) :
        {WCon{False{}, WNil{}} == WCon{M.filled(upsr(Q, Bool.pick(Nat, _, r, 1n+r)), M.Col{h, holes}), WNil{}} : Word(1n)}
      %Equal.sym(Bool, M.filled(upsr(Q, 1n+r), M.Col{h, holes}), False{}, MC.filled_low(h, upsr(Q, 1n+r), holes, A.le_trans(h, 1n+r, upsr(Q, 1n+r), bound, upsr_ge(Q, 1n+r)))) :
        {WCon{False{}, WNil{}} == WCon{_, WNil{}} : Word(1n)}
      {==}
    case 1n+ +q:
      %Equal.sym(Bool, Nat.is_lt(r, x), False{}, MC.le_not_lt(x, r, xr)) :
        {WCon{M.filled(upsr(Q, 1n+r), M.Col{h, holes}), Word.shr.pad(q, dw(q, 2n+r, Q, M.Col{h, holes}))} == WCon{M.filled(upsr(Q, Bool.pick(Nat, _, r, 1n+r)), M.Col{h, holes}), dw(1n+q, 1n+r, Con{x, Q}, M.Col{h, holes})} : Word(2n+q)}
      MC.cons_eq(1n+q, M.filled(upsr(Q, 1n+r), M.Col{h, holes}), Word.shr.pad(q, dw(q, 2n+r, Q, M.Col{h, holes})), dw(1n+q, 1n+r, Con{x, Q}, M.Col{h, holes}),
        spw(q, 1n+r, x, Q, h, holes, A.le_step(x, r, xr), bound_step(h, q, r, bound)))

def dwx(n: Nat, +x: Nat, +rest: +List<Nat>, +Q: +List<Nat>, +h: Nat, +holes: +List<Nat>,
  +bound: {Nat.is_le(h, Nat.add(n, x)) == True{} : Bool}) ->
  {Fast.drop_bits(n, MC.mw(n, x, Con{x, rest}), dw(n, x, Q, M.Col{h, holes})) == dw(n, x, Con{x, Q}, M.Col{h, holes}) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %Equal.sym(Bool, Nat.is_eq(x, x), True{}, eq_refl(x)) :
        {Fast.drop_bits(1n+p, WCon{Bool.or(_, M.member(x, rest)), MC.mw(p, 1n+x, Con{x, rest})}, dw(1n+p, x, Q, M.Col{h, holes})) == dw(1n+p, x, Con{x, Q}, M.Col{h, holes}) : Word(1n+p)}
      spw(p, x, x, Q, h, holes, A.le_refl(x), bound)

def dw_case(+p: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>, +Q: +List<Nat>, +h: Nat, +holes: +List<Nat>,
  +rx: {Nat.is_le(r, x) == True{} : Bool}, +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool},
  +bound: {Nat.is_le(h, Nat.add(1n+p, r)) == True{} : Bool},
  ih: {Nat.is_le(1n+r, x) == True{} : Bool} -> {Fast.drop_bits(p, MC.mw(p, 1n+r, Con{x, rest}), dw(p, 1n+r, Q, M.Col{h, holes})) == dw(p, 1n+r, Con{x, Q}, M.Col{h, holes}) : Word(p)},
  c: A.RowCut(r, x)) ->
  {Fast.drop_bits(1n+p, MC.mw(1n+p, r, Con{x, rest}), dw(1n+p, r, Q, M.Col{h, holes})) == dw(1n+p, r, Con{x, Q}, M.Col{h, holes}) : Word(1n+p)}:
  match c:
    case Inl{+lt}:
      %Equal.sym(Bool, Nat.is_eq(r, x), False{}, lt_ne2(r, x, lt)) :
        {Fast.drop_bits(1n+p, WCon{Bool.or(_, M.member(r, rest)), MC.mw(p, 1n+r, Con{x, rest})}, dw(1n+p, r, Q, M.Col{h, holes})) == dw(1n+p, r, Con{x, Q}, M.Col{h, holes}) : Word(1n+p)}
      %Equal.sym(Bool, M.member(r, rest), False{}, mem_asc_below(rest, 1n+x, r, ascr, MCl.lt_le_lt(r, x, 1n+x, lt, MCl.le_succ(x)))) :
        {Fast.drop_bits(1n+p, WCon{_, MC.mw(p, 1n+r, Con{x, rest})}, dw(1n+p, r, Q, M.Col{h, holes})) == dw(1n+p, r, Con{x, Q}, M.Col{h, holes}) : Word(1n+p)}
      %Equal.sym(Bool, Nat.is_lt(r, x), True{}, lt) :
        {WCon{M.filled(upsr(Q, r), M.Col{h, holes}), Fast.drop_bits(p, MC.mw(p, 1n+r, Con{x, rest}), dw(p, 1n+r, Q, M.Col{h, holes}))} == WCon{M.filled(upsr(Q, Bool.pick(Nat, _, r, 1n+r)), M.Col{h, holes}), dw(p, 1n+r, Con{x, Q}, M.Col{h, holes})} : Word(1n+p)}
      MC.cons_eq(p, M.filled(upsr(Q, r), M.Col{h, holes}), Fast.drop_bits(p, MC.mw(p, 1n+r, Con{x, rest}), dw(p, 1n+r, Q, M.Col{h, holes})), dw(p, 1n+r, Con{x, Q}, M.Col{h, holes}),
        ih(A.lt_succ_le(r, x, lt)))
    case Inr{xr}:
      +same = A.le_antisymm(r, x, rx, xr)
      +bx = A.le_right(h, Nat.add(1n+p, r), Nat.add(1n+p, x), Equal.cong(Nat, Nat, v => Nat.add(1n+p, v), r, x, same), bound)
      %Equal.sym(Nat, r, x, same) :
        {Fast.drop_bits(1n+p, MC.mw(1n+p, _, Con{x, rest}), dw(1n+p, _, Q, M.Col{h, holes})) == dw(1n+p, _, Con{x, Q}, M.Col{h, holes}) : Word(1n+p)}
      dwx(1n+p, x, rest, Q, h, holes, bx)

# Dropping the mask's lowest row x from a column word that reads rows
# upsr(Q, i) gives the word that reads upsr(x :: Q, i).
def drop_word(n: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>, +Q: +List<Nat>, +h: Nat, +holes: +List<Nat>,
  +rx: {Nat.is_le(r, x) == True{} : Bool}, +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool},
  +bound: {Nat.is_le(h, Nat.add(n, r)) == True{} : Bool}) ->
  {Fast.drop_bits(n, MC.mw(n, r, Con{x, rest}), dw(n, r, Q, M.Col{h, holes})) == dw(n, r, Con{x, Q}, M.Col{h, holes}) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      dw_case(p, r, x, rest, Q, h, holes, rx, ascr, bound,
        e => drop_word(p, 1n+r, x, rest, Q, h, holes, e, ascr, A.le_right(h, 1n+Nat.add(p, r), Nat.add(p, 1n+r), Equal.sym(Nat, Nat.add(p, 1n+r), 1n+Nat.add(p, r), A.add_succ(p, r)), bound)),
        A.cut(r, x))

# ---------------------------------------------------------------------------
# One step of the clear on the mask itself: the rows above x move down one.

def spm(+p: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>, +xr: {Nat.is_le(x, r) == True{} : Bool},
  +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool}, +bl: {MCl.blw(rest, 1n+Nat.add(p, r)) == True{} : Bool}) ->
  {Word.shr.pad(p, MC.mw(p, 1n+r, Con{x, rest})) == MC.mw(1n+p, r, dec(rest)) : Word(1n+p)}:
  match p:
    case 0n:
      +gone = Equal.trans(Bool, M.member(r, dec(rest)), M.member(1n+r, rest), False{},
        Equal.sym(Bool, M.member(1n+r, rest), M.member(r, dec(rest)), mem_dec(rest, r, x, ascr)),
        MCl.mem_blw(rest, 1n+r, 1n+r, bl, A.le_refl(1n+r)))
      %Equal.sym(Bool, M.member(r, dec(rest)), False{}, gone) : {WCon{False{}, WNil{}} == WCon{_, WNil{}} : Word(1n)}
      {==}
    case 1n+ +q:
      %Equal.sym(Bool, Nat.is_eq(1n+r, x), False{}, MC.lt_ne(x, 1n+r, A.le_lt(x, r, xr))) :
        {WCon{Bool.or(_, M.member(1n+r, rest)), Word.shr.pad(q, MC.mw(q, 2n+r, Con{x, rest}))} == MC.mw(2n+q, r, dec(rest)) : Word(2n+q)}
      %mem_dec(rest, r, x, ascr) :
        {WCon{M.member(1n+r, rest), Word.shr.pad(q, MC.mw(q, 2n+r, Con{x, rest}))} == WCon{_, MC.mw(1n+q, 1n+r, dec(rest))} : Word(2n+q)}
      MC.cons_eq(1n+q, M.member(1n+r, rest), Word.shr.pad(q, MC.mw(q, 2n+r, Con{x, rest})), MC.mw(1n+q, 1n+r, dec(rest)),
        spm(q, 1n+r, x, rest, A.le_step(x, r, xr), ascr,
          blw_eq(rest, 2n+Nat.add(q, r), 1n+Nat.add(q, 1n+r), Equal.cong(Nat, Nat, v => 1n+v, 1n+Nat.add(q, r), Nat.add(q, 1n+r), Equal.sym(Nat, Nat.add(q, 1n+r), 1n+Nat.add(q, r), A.add_succ(q, r))), bl)))

def dmx(n: Nat, +x: Nat, +rest: +List<Nat>, +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool},
  +bl: {MCl.blw(rest, Nat.add(n, x)) == True{} : Bool}) ->
  {Fast.drop_bits(n, MC.mw(n, x, Con{x, rest}), MC.mw(n, x, Con{x, rest})) == MC.mw(n, x, dec(rest)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %Equal.sym(Bool, Nat.is_eq(x, x), True{}, eq_refl(x)) :
        {Fast.drop_bits(1n+p, WCon{Bool.or(_, M.member(x, rest)), MC.mw(p, 1n+x, Con{x, rest})}, WCon{Bool.or(_, M.member(x, rest)), MC.mw(p, 1n+x, Con{x, rest})}) == MC.mw(1n+p, x, dec(rest)) : Word(1n+p)}
      spm(p, x, x, rest, A.le_refl(x), ascr, bl)

def dm_case(+p: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>,
  +rx: {Nat.is_le(r, x) == True{} : Bool}, +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool},
  +bl: {MCl.blw(rest, Nat.add(1n+p, r)) == True{} : Bool},
  ih: {Nat.is_le(1n+r, x) == True{} : Bool} -> {Fast.drop_bits(p, MC.mw(p, 1n+r, Con{x, rest}), MC.mw(p, 1n+r, Con{x, rest})) == MC.mw(p, 1n+r, dec(rest)) : Word(p)},
  c: A.RowCut(r, x)) ->
  {Fast.drop_bits(1n+p, MC.mw(1n+p, r, Con{x, rest}), MC.mw(1n+p, r, Con{x, rest})) == MC.mw(1n+p, r, dec(rest)) : Word(1n+p)}:
  match c:
    case Inl{+lt}:
      +ne = lt_ne2(r, x, lt)
      +mr = mem_asc_below(rest, 1n+x, r, ascr, MCl.lt_le_lt(r, x, 1n+x, lt, MCl.le_succ(x)))
      %Equal.sym(Bool, Nat.is_eq(r, x), False{}, ne) :
        {Fast.drop_bits(1n+p, WCon{Bool.or(_, M.member(r, rest)), MC.mw(p, 1n+r, Con{x, rest})}, WCon{Bool.or(_, M.member(r, rest)), MC.mw(p, 1n+r, Con{x, rest})}) == MC.mw(1n+p, r, dec(rest)) : Word(1n+p)}
      %Equal.sym(Bool, M.member(r, rest), False{}, mr) :
        {Fast.drop_bits(1n+p, WCon{_, MC.mw(p, 1n+r, Con{x, rest})}, WCon{_, MC.mw(p, 1n+r, Con{x, rest})}) == MC.mw(1n+p, r, dec(rest)) : Word(1n+p)}
      %Equal.sym(Bool, M.member(r, dec(rest)), False{}, mem_asc_below(dec(rest), x, r, asc_dec(rest, x, ascr), lt)) :
        {WCon{False{}, Fast.drop_bits(p, MC.mw(p, 1n+r, Con{x, rest}), MC.mw(p, 1n+r, Con{x, rest}))} == WCon{_, MC.mw(p, 1n+r, dec(rest))} : Word(1n+p)}
      MC.cons_eq(p, False{}, Fast.drop_bits(p, MC.mw(p, 1n+r, Con{x, rest}), MC.mw(p, 1n+r, Con{x, rest})), MC.mw(p, 1n+r, dec(rest)), ih(A.lt_succ_le(r, x, lt)))
    case Inr{xr}:
      +same = A.le_antisymm(r, x, rx, xr)
      +bx = blw_eq(rest, Nat.add(1n+p, r), Nat.add(1n+p, x), Equal.cong(Nat, Nat, v => Nat.add(1n+p, v), r, x, same), bl)
      %Equal.sym(Nat, r, x, same) :
        {Fast.drop_bits(1n+p, MC.mw(1n+p, _, Con{x, rest}), MC.mw(1n+p, _, Con{x, rest})) == MC.mw(1n+p, _, dec(rest)) : Word(1n+p)}
      dmx(1n+p, x, rest, ascr, bx)

# The next mask: dropping the lowest row x of the mask moves its other rows down one.
def drop_mask(n: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>,
  +rx: {Nat.is_le(r, x) == True{} : Bool}, +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool},
  +bl: {MCl.blw(rest, Nat.add(n, r)) == True{} : Bool}) ->
  {Fast.drop_bits(n, MC.mw(n, r, Con{x, rest}), MC.mw(n, r, Con{x, rest})) == MC.mw(n, r, dec(rest)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      dm_case(p, r, x, rest, rx, ascr, bl,
        e => drop_mask(p, 1n+r, x, rest, e, ascr, blw_eq(rest, 1n+Nat.add(p, r), Nat.add(p, 1n+r), Equal.sym(Nat, Nat.add(p, 1n+r), 1n+Nat.add(p, r), A.add_succ(p, r)), bl)),
        A.cut(r, x))

# ---------------------------------------------------------------------------
# The stop test: a mask word is zero exactly when its row list is empty.

def anyb(n: Nat, w: Word(n)) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p:
      match w:
        case WCon{b, t}: Bool.or(b, anyb(p, t))

def fin_pick(b: Bool, a: Bool) -> {Word.cmp.fin(b, False{}, Bool.pick(Cmp, a, GT{}, EQ{})) == Bool.pick(Cmp, Bool.or(b, a), GT{}, EQ{}) : Cmp}:
  match b a:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def cmp_zero(n: Nat, w: Word(n)) -> {Word.cmp(n, w, Word.zero(n)) == Bool.pick(Cmp, anyb(n, w), GT{}, EQ{}) : Cmp}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+ +p:
      match w:
        case WCon{+b, +t}:
          %Equal.sym(Cmp, Word.cmp(p, t, Word.zero(p)), Bool.pick(Cmp, anyb(p, t), GT{}, EQ{}), cmp_zero(p, t)) :
            {Word.cmp.fin(b, False{}, _) == Bool.pick(Cmp, Bool.or(b, anyb(p, t)), GT{}, EQ{}) : Cmp}
          fin_pick(b, anyb(p, t))

def lt_right(+a: Nat, +b: Nat, +c: Nat, e: {b == c : Nat}, lt: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_lt(a, c) == True{} : Bool}:
  %e : {Nat.is_lt(a, _) == True{} : Bool}
  lt

def any_case(+p: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>, +rx: {Nat.is_le(r, x) == True{} : Bool},
  ih: {Nat.is_le(1n+r, x) == True{} : Bool} -> {anyb(p, MC.mw(p, 1n+r, Con{x, rest})) == True{} : Bool},
  c: A.RowCut(r, x)) ->
  {Bool.or(Bool.or(Nat.is_eq(r, x), M.member(r, rest)), anyb(p, MC.mw(p, 1n+r, Con{x, rest}))) == True{} : Bool}:
  match c:
    case Inl{lt}:
      %Equal.sym(Bool, anyb(p, MC.mw(p, 1n+r, Con{x, rest})), True{}, ih(A.lt_succ_le(r, x, lt))) :
        {Bool.or(Bool.or(Nat.is_eq(r, x), M.member(r, rest)), _) == True{} : Bool}
      or_true(Bool.or(Nat.is_eq(r, x), M.member(r, rest)))
    case Inr{xr}:
      %Equal.sym(Bool, Nat.is_eq(r, x), True{}, le_le_eq(r, x, rx, xr)) :
        {Bool.or(Bool.or(_, M.member(r, rest)), anyb(p, MC.mw(p, 1n+r, Con{x, rest}))) == True{} : Bool}
      {==}

def any_con(n: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>, +rx: {Nat.is_le(r, x) == True{} : Bool},
  +lt: {Nat.is_lt(x, Nat.add(n, r)) == True{} : Bool}) -> {anyb(n, MC.mw(n, r, Con{x, rest})) == True{} : Bool}:
  match n:
    case 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(Equal.trans(Bool, False{}, Nat.is_lt(x, r), True{}, Equal.sym(Bool, Nat.is_lt(x, r), False{}, MC.le_not_lt(r, x, rx)), lt)))
    case 1n+ +p:
      any_case(p, r, x, rest, rx,
        e => any_con(p, 1n+r, x, rest, e, lt_right(x, 1n+Nat.add(p, r), Nat.add(p, 1n+r), Equal.sym(Nat, Nat.add(p, 1n+r), 1n+Nat.add(p, r), A.add_succ(p, r)), lt)),
        A.cut(r, x))

def is_zero_con(+x: Nat, +rest: +List<Nat>, lt: {Nat.is_lt(x, 32n) == True{} : Bool}) ->
  {U32.is_zero(U32{MC.mw(32n, 0n, Con{x, rest})}) == False{} : Bool}:
  %Equal.sym(Cmp, Word.cmp(32n, MC.mw(32n, 0n, Con{x, rest}), Word.zero(32n)), Bool.pick(Cmp, anyb(32n, MC.mw(32n, 0n, Con{x, rest})), GT{}, EQ{}), cmp_zero(32n, MC.mw(32n, 0n, Con{x, rest}))) :
    {Cmp.is_eq(_) == False{} : Bool}
  %Equal.sym(Bool, anyb(32n, MC.mw(32n, 0n, Con{x, rest})), True{}, any_con(32n, 0n, x, rest, A.zero_le(x), lt)) :
    {Cmp.is_eq(Bool.pick(Cmp, _, GT{}, EQ{})) == False{} : Bool}
  {==}

# ---------------------------------------------------------------------------
# The whole clear on one column.

def it(fuel: Nat, L: +List<Nat>, +Q: +List<Nat>, +h: Nat, +holes: +List<Nat>, +lo: Nat,
  +asc_l: {MCl.asc(L, lo) == True{} : Bool}, +bl: {MCl.blw(L, 32n) == True{} : Bool},
  +hb: {Nat.is_le(h, 32n) == True{} : Bool}, +cnt: {Nat.is_le(M.count(L), fuel) == True{} : Bool}) ->
  {cl(fuel, U32{MC.mw(32n, 0n, L)}, U32{dw(32n, 0n, Q, M.Col{h, holes})}, U32.is_zero(U32{MC.mw(32n, 0n, L)})) == U32{dw(32n, 0n, acc(fuel, L, Q), M.Col{h, holes})} : U32}:
  match fuel:
    case 0n: {==}
    case 1n+ +p:
      match L:
        case Nil{}: {==}
        case Con{+x, +rest}:
          +ascr = MC.and_r(Nat.is_le(lo, x), MCl.asc(rest, 1n+x), asc_l)
          +blr = MC.and_r(Nat.is_lt(x, 32n), MCl.blw(rest, 32n), bl)
          %Equal.sym(Bool, U32.is_zero(U32{MC.mw(32n, 0n, Con{x, rest})}), False{}, is_zero_con(x, rest, MC.and_l(Nat.is_lt(x, 32n), MCl.blw(rest, 32n), bl))) :
            {cl(1n+p, U32{MC.mw(32n, 0n, Con{x, rest})}, U32{dw(32n, 0n, Q, M.Col{h, holes})}, _) == U32{dw(32n, 0n, acc(1n+p, Con{x, rest}, Q), M.Col{h, holes})} : U32}
          %Equal.sym(Word(32n), Fast.drop_bits(32n, MC.mw(32n, 0n, Con{x, rest}), MC.mw(32n, 0n, Con{x, rest})), MC.mw(32n, 0n, dec(rest)), drop_mask(32n, 0n, x, rest, A.zero_le(x), ascr, blr)) :
            {cl(p, U32{_}, U32{Fast.drop_bits(32n, MC.mw(32n, 0n, Con{x, rest}), dw(32n, 0n, Q, M.Col{h, holes}))}, U32.is_zero(U32{_})) == U32{dw(32n, 0n, acc(p, dec(rest), Con{x, Q}), M.Col{h, holes})} : U32}
          %Equal.sym(Word(32n), Fast.drop_bits(32n, MC.mw(32n, 0n, Con{x, rest}), dw(32n, 0n, Q, M.Col{h, holes})), dw(32n, 0n, Con{x, Q}, M.Col{h, holes}), drop_word(32n, 0n, x, rest, Q, h, holes, A.zero_le(x), ascr, hb)) :
            {cl(p, U32{MC.mw(32n, 0n, dec(rest))}, U32{_}, U32.is_zero(U32{MC.mw(32n, 0n, dec(rest))})) == U32{dw(32n, 0n, acc(p, dec(rest), Con{x, Q}), M.Col{h, holes})} : U32}
          +cnt2 = A.le_left(M.count(rest), M.count(dec(rest)), p, Equal.sym(Nat, M.count(dec(rest)), M.count(rest), count_dec(rest)), cnt)
          it(p, dec(rest), Con{x, Q}, h, holes, x, asc_dec(rest, x, ascr), blw_dec(rest, 32n, blr), hb, cnt2)

# ---------------------------------------------------------------------------
# The rows read after all drops are the rows `MCl.ups` reads.

def ups_low(L: +List<Nat>, +i: Nat, +lo: Nat, asc_l: {MCl.asc(L, lo) == True{} : Bool}, lt: {Nat.is_lt(i, lo) == True{} : Bool}) ->
  {MCl.ups(L, i) == i : Nat}:
  match L:
    case Nil{}: {==}
    case Con{+y, rest}:
      %Equal.sym(Bool, Nat.is_lt(i, y), True{}, MCl.lt_le_lt(i, lo, y, lt, MC.and_l(Nat.is_le(lo, y), MCl.asc(rest, 1n+y), asc_l))) :
        {Bool.pick(Nat, _, i, MCl.ups(rest, 1n+i)) == i : Nat}
      {==}

def ups_shift(L: +List<Nat>, +i: Nat, +lo: Nat, +asc_l: {MCl.asc(L, 1n+lo) == True{} : Bool}) ->
  {MCl.ups(L, 1n+i) == 1n+MCl.ups(dec(L), i) : Nat}:
  match L:
    case Nil{}: {==}
    case Con{0n, +rest}: Empty.absurd({MCl.ups(Con{0n, rest}, 1n+i) == 1n+MCl.ups(dec(Con{0n, rest}), i) : Nat}, A.false_true(MC.and_l(Nat.is_le(1n+lo, 0n), MCl.asc(rest, 1n), asc_l)))
    case Con{1n+ +y, +rest}:
      %Equal.sym(Nat, MCl.ups(rest, 2n+i), 1n+MCl.ups(dec(rest), 1n+i), ups_shift(rest, 1n+i, 1n+y, MC.and_r(Nat.is_le(lo, y), MCl.asc(rest, 2n+y), asc_l))) :
        {Bool.pick(Nat, Nat.is_lt(i, y), 1n+i, _) == 1n+Bool.pick(Nat, Nat.is_lt(i, y), i, MCl.ups(dec(rest), 1n+i)) : Nat}
      succ_pick(Nat.is_lt(i, y), i, MCl.ups(dec(rest), 1n+i))

def comp_case(+x: Nat, +rest: +List<Nat>, +i: Nat, +ascr: {MCl.asc(rest, 1n+x) == True{} : Bool}, c: A.RowCut(i, x)) ->
  {ups1(x, MCl.ups(dec(rest), i)) == MCl.ups(Con{x, rest}, i) : Nat}:
  match c:
    case Inl{+lt}:
      %Equal.sym(Nat, MCl.ups(dec(rest), i), i, ups_low(dec(rest), i, x, asc_dec(rest, x, ascr), lt)) :
        {ups1(x, _) == MCl.ups(Con{x, rest}, i) : Nat}
      %Equal.sym(Bool, Nat.is_lt(i, x), True{}, lt) :
        {Bool.pick(Nat, _, i, 1n+i) == Bool.pick(Nat, _, i, MCl.ups(rest, 1n+i)) : Nat}
      {==}
    case Inr{+xi}:
      %Equal.sym(Bool, Nat.is_lt(i, x), False{}, MC.le_not_lt(x, i, xi)) :
        {ups1(x, MCl.ups(dec(rest), i)) == Bool.pick(Nat, _, i, MCl.ups(rest, 1n+i)) : Nat}
      %Equal.sym(Nat, MCl.ups(rest, 1n+i), 1n+MCl.ups(dec(rest), i), ups_shift(rest, i, x, ascr)) : {ups1(x, MCl.ups(dec(rest), i)) == _ : Nat}
      +v_ge = A.le_trans(x, i, MCl.ups(dec(rest), i), xi, MCl.ups_ge(dec(rest), i))
      %Equal.sym(Bool, Nat.is_lt(MCl.ups(dec(rest), i), x), False{}, MC.le_not_lt(x, MCl.ups(dec(rest), i), v_ge)) :
        {Bool.pick(Nat, _, MCl.ups(dec(rest), i), 1n+MCl.ups(dec(rest), i)) == 1n+MCl.ups(dec(rest), i) : Nat}
      {==}

law clear_link:
  for fuel: Nat
  for L: +List<Nat>
  for +Q: +List<Nat>
  for +i: Nat
  for +lo: Nat
  for +asc_l: {MCl.asc(L, lo) == True{} : Bool}
  for +cnt: {Nat.is_le(M.count(L), fuel) == True{} : Bool}
  {upsr(acc(fuel, L, Q), i) == upsr(Q, MCl.ups(L, i)) : Nat}

def clear_link(fuel, L, Q, i, lo, asc_l, cnt):
  match fuel L:
    case 0n Nil{}: {==}
    case 0n Con{+x, +rest}: Empty.absurd({upsr(Q, i) == upsr(Q, MCl.ups(Con{x, rest}, i)) : Nat}, A.false_true(cnt))
    case 1n+p Nil{}: {==}
    case 1n+ +p Con{+x, +rest}:
      +ascr = MC.and_r(Nat.is_le(lo, x), MCl.asc(rest, 1n+x), asc_l)
      +cnt2 = A.le_left(M.count(rest), M.count(dec(rest)), p, Equal.sym(Nat, M.count(dec(rest)), M.count(rest), count_dec(rest)), cnt)
      %Equal.sym(Nat, upsr(acc(p, dec(rest), Con{x, Q}), i), upsr(Con{x, Q}, MCl.ups(dec(rest), i)), clear_link(p, dec(rest), Con{x, Q}, i, x, asc_dec(rest, x, ascr), cnt2)) :
        {_ == upsr(Q, MCl.ups(Con{x, rest}, i)) : Nat}
      %Equal.sym(Nat, ups1(x, MCl.ups(dec(rest), i)), MCl.ups(Con{x, rest}, i), comp_case(x, rest, i, ascr, A.cut(i, x))) :
        {upsr(Q, _) == upsr(Q, MCl.ups(Con{x, rest}, i)) : Nat}
      {==}

def dw_nil(n: Nat, +r: Nat, +col: M.Col) -> {dw(n, r, [], col) == MC.cw(n, r, col) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p: MC.cons_eq(p, M.filled(r, col), dw(p, 1n+r, [], col), MC.cw(p, 1n+r, col), dw_nil(p, 1n+r, col))

def cons_heads(-n: Nat, -b1: Bool, -b2: Bool, -x: Word(n), -y: Word(n), eb: {b1 == b2 : Bool}, ex: {x == y : Word(n)}) ->
  {WCon{b1, x} == WCon{b2, y} : Word(1n+n)}:
  %eb : {WCon{b1, x} == WCon{_, y} : Word(1n+n)}
  %ex : {WCon{b1, x} == WCon{b1, _} : Word(1n+n)}
  {==}

def fin_word(n: Nat, +r: Nat, +R: +List<Nat>, +h: Nat, +holes: +List<Nat>,
  +asc_r: {MCl.asc(R, 0n) == True{} : Bool}, +bl: {MCl.blw(R, h) == True{} : Bool},
  +dj: {MCl.disj(holes, R) == True{} : Bool}, +cnt: {Nat.is_le(M.count(R), 4n) == True{} : Bool}) ->
  {dw(n, r, acc(4n, R, []), M.Col{h, holes}) == MC.cw(n, r, M.clear_col(R, M.count(R), M.Col{h, holes})) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      +e1 = Equal.cong(Nat, Bool, v => M.filled(v, M.Col{h, holes}), upsr(acc(4n, R, []), r), MCl.ups(R, r), clear_link(4n, R, [], r, 0n, asc_r, cnt))
      +e2 = MCl.clear_bit(R, h, holes, r, 0n, asc_r, bl, dj)
      cons_heads(p, M.filled(upsr(acc(4n, R, []), r), M.Col{h, holes}), M.filled(r, M.clear_col(R, M.count(R), M.Col{h, holes})),
        dw(p, 1n+r, acc(4n, R, []), M.Col{h, holes}), MC.cw(p, 1n+r, M.clear_col(R, M.count(R), M.Col{h, holes})),
        Equal.trans(Bool, M.filled(upsr(acc(4n, R, []), r), M.Col{h, holes}), M.filled(MCl.ups(R, r), M.Col{h, holes}), M.filled(r, M.clear_col(R, M.count(R), M.Col{h, holes})),
          e1, Equal.sym(Bool, M.filled(r, M.clear_col(R, M.count(R), M.Col{h, holes})), M.filled(MCl.ups(R, r), M.Col{h, holes}), e2)),
        fin_word(p, 1n+r, R, h, holes, asc_r, bl, dj, cnt))

def blw_up(L: +List<Nat>, +b: Nat, +c: Nat, +bl: {MCl.blw(L, b) == True{} : Bool}, +le: {Nat.is_le(b, c) == True{} : Bool}) ->
  {MCl.blw(L, c) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, Nat.is_lt(x, c), True{}, MCl.lt_le_lt(x, b, c, MC.and_l(Nat.is_lt(x, b), MCl.blw(rest, b), bl), le)) :
        {Bool.and(_, MCl.blw(rest, c)) == True{} : Bool}
      blw_up(rest, b, c, MC.and_r(Nat.is_lt(x, b), MCl.blw(rest, b), bl), le)

# ===========================================================================
# 1. The game's clear on one model column (fact 7)
# ===========================================================================

# Guarantees: when the mask holds at most four increasing rows R, each below the column top and none a hole, the game's clear steps (`Fast.clear` on one column, the same fuel, mask steps and stop test) turn the column word into the word of `M.clear_col(R, count(R), col)`.
# Why it matters: fact 7 of the bridge; the model's cleared columns decode to the game's cleared columns.
law model_clear_same:
  for +R: +List<Nat>
  for +h: Nat
  for +holes: +List<Nat>
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  for +bl: {MCl.blw(R, h) == True{} : Bool}
  for +dj: {MCl.disj(holes, R) == True{} : Bool}
  for +cnt: {Nat.is_le(M.count(R), 4n) == True{} : Bool}
  for +hb: {Nat.is_le(h, 32n) == True{} : Bool}
  {cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(M.Col{h, holes}), U32.is_zero(U32{MC.mw(32n, 0n, R)})) == MC.cu(M.clear_col(R, M.count(R), M.Col{h, holes})) : U32}

def model_clear_same(R, h, holes, asc_r, bl, dj, cnt, hb):
  %Equal.sym(Word(32n), MC.cw(32n, 0n, M.Col{h, holes}), dw(32n, 0n, [], M.Col{h, holes}), Equal.sym(Word(32n), dw(32n, 0n, [], M.Col{h, holes}), MC.cw(32n, 0n, M.Col{h, holes}), dw_nil(32n, 0n, M.Col{h, holes}))) :
    {cl(4n, U32{MC.mw(32n, 0n, R)}, U32{_}, U32.is_zero(U32{MC.mw(32n, 0n, R)})) == MC.cu(M.clear_col(R, M.count(R), M.Col{h, holes})) : U32}
  %Equal.sym(U32, cl(4n, U32{MC.mw(32n, 0n, R)}, U32{dw(32n, 0n, [], M.Col{h, holes})}, U32.is_zero(U32{MC.mw(32n, 0n, R)})), U32{dw(32n, 0n, acc(4n, R, []), M.Col{h, holes})},
    it(4n, R, [], h, holes, 0n, asc_r, blw_up(R, h, 32n, bl, hb), hb, cnt)) :
    {_ == MC.cu(M.clear_col(R, M.count(R), M.Col{h, holes})) : U32}
  Equal.cong(Word(32n), U32, w => U32{w}, dw(32n, 0n, acc(4n, R, []), M.Col{h, holes}), MC.cw(32n, 0n, M.clear_col(R, M.count(R), M.Col{h, holes})),
    fin_word(32n, 0n, R, h, holes, asc_r, bl, dj, cnt))

# The line count of `Fast.clear`, step for step.
def ccount(fuel: Nat, +mask: U32, count: Nat, done: Bool) -> Nat:
  match fuel done:
    case 0n _: count
    case 1n+p True{}: count
    case 1n+p False{}:
      +next = Fast.drop_col(mask, mask)
      ccount(p, next, 1n+count, U32.is_zero(next))

# Guarantees: `Fast.clear` on a board is `cl` on each of its ten columns, with the line count `ccount`, for every fuel, mask, count and stop flag.
# Why it matters: the board clear splits into the per-column clear of `model_clear_same`.
law clear_columns:
  for fuel: Nat
  for +mask: U32
  for a: U32
  for b: U32
  for c: U32
  for d: U32
  for e: U32
  for f: U32
  for g: U32
  for h: U32
  for i: U32
  for j: U32
  for count: Nat
  for +done: Bool
  {Fast.clear(fuel, mask, G.Board{a, b, c, d, e, f, g, h, i, j}, count, done)
    == (G.Board{cl(fuel, mask, a, done), cl(fuel, mask, b, done), cl(fuel, mask, c, done), cl(fuel, mask, d, done), cl(fuel, mask, e, done),
         cl(fuel, mask, f, done), cl(fuel, mask, g, done), cl(fuel, mask, h, done), cl(fuel, mask, i, done), cl(fuel, mask, j, done)},
        ccount(fuel, mask, count, done)) : G.Board & Nat}

def clear_columns(fuel, mask, a, b, c, d, e, f, g, h, i, j, count, done):
  match fuel done:
    case 0n _: {==}
    case 1n+p True{}: {==}
    case 1n+p False{}:
      clear_columns(p, Fast.drop_col(mask, mask), Fast.drop_col(mask, a), Fast.drop_col(mask, b), Fast.drop_col(mask, c), Fast.drop_col(mask, d), Fast.drop_col(mask, e),
        Fast.drop_col(mask, f), Fast.drop_col(mask, g), Fast.drop_col(mask, h), Fast.drop_col(mask, i), Fast.drop_col(mask, j), 1n+count, U32.is_zero(Fast.drop_col(mask, mask)))

# Guarantees: with at most `fuel` increasing rows R below row 32 in the mask, `Fast.clear` counts exactly count(R) more lines.
# Why it matters: the line count of `G.play` is the model's count of full rows.
law clear_count:
  for fuel: Nat
  for L: +List<Nat>
  for +c: Nat
  for +lo: Nat
  for +asc_l: {MCl.asc(L, lo) == True{} : Bool}
  for +bl: {MCl.blw(L, 32n) == True{} : Bool}
  for +cnt: {Nat.is_le(M.count(L), fuel) == True{} : Bool}
  {ccount(fuel, U32{MC.mw(32n, 0n, L)}, c, U32.is_zero(U32{MC.mw(32n, 0n, L)})) == Nat.add(M.count(L), c) : Nat}

def clear_count(fuel, L, c, lo, asc_l, bl, cnt):
  match fuel L:
    case 0n Nil{}: {==}
    case 0n Con{+x, +rest}: Empty.absurd({c == Nat.add(M.count(Con{x, rest}), c) : Nat}, A.false_true(cnt))
    case 1n+p Nil{}: {==}
    case 1n+ +p Con{+x, +rest}:
      +ascr = MC.and_r(Nat.is_le(lo, x), MCl.asc(rest, 1n+x), asc_l)
      +blr = MC.and_r(Nat.is_lt(x, 32n), MCl.blw(rest, 32n), bl)
      %Equal.sym(Bool, U32.is_zero(U32{MC.mw(32n, 0n, Con{x, rest})}), False{}, is_zero_con(x, rest, MC.and_l(Nat.is_lt(x, 32n), MCl.blw(rest, 32n), bl))) :
        {ccount(1n+p, U32{MC.mw(32n, 0n, Con{x, rest})}, c, _) == 1n+Nat.add(M.count(rest), c) : Nat}
      %Equal.sym(Word(32n), Fast.drop_bits(32n, MC.mw(32n, 0n, Con{x, rest}), MC.mw(32n, 0n, Con{x, rest})), MC.mw(32n, 0n, dec(rest)), drop_mask(32n, 0n, x, rest, A.zero_le(x), ascr, blr)) :
        {ccount(p, U32{_}, 1n+c, U32.is_zero(U32{_})) == 1n+Nat.add(M.count(rest), c) : Nat}
      +cnt2 = A.le_left(M.count(rest), M.count(dec(rest)), p, Equal.sym(Nat, M.count(dec(rest)), M.count(rest), count_dec(rest)), cnt)
      %Equal.sym(Nat, ccount(p, U32{MC.mw(32n, 0n, dec(rest))}, 1n+c, U32.is_zero(U32{MC.mw(32n, 0n, dec(rest))})), Nat.add(M.count(dec(rest)), 1n+c),
        clear_count(p, dec(rest), 1n+c, x, asc_dec(rest, x, ascr), blw_dec(rest, 32n, blr), cnt2)) :
        {_ == 1n+Nat.add(M.count(rest), c) : Nat}
      %Equal.sym(Nat, M.count(dec(rest)), M.count(rest), count_dec(rest)) : {Nat.add(_, 1n+c) == 1n+Nat.add(M.count(rest), c) : Nat}
      A.add_succ(M.count(rest), c)
