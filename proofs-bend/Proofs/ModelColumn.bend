import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./FastPlay.bend as FP
import ./Arithmetic.bend as A

# Column facts for the model bridge (Proofs/Model.bend, facts 3 and 5).
#
# A model column `Col{h, holes}` stands for the word `M.word(col)`. Here
# that word is read one row at a time: bit r is `M.filled(r, col)`.
#
#   M.word(Col{6n, [2n]})   and(2^6 - 1, not(2^2))   = 0b0011011
#   cw(32n, 0n, col)        filled(0), filled(1), ... = 1 1 0 1 1 0 0 ...
#
# `model_word_bits` proves the two equal for every column (no bound on h
# or the holes). The other facts are then proved bit by bit:
# the bit-scan height `Fast.height` of a normal column is h
# (`model_height_same`).

# Bits r .. r+n-1 of a model column, lowest first.
def cw(n: Nat, +r: Nat, +col: M.Col) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p: WCon{M.filled(r, col), cw(p, 1n+r, col)}

def cu(+col: M.Col) -> U32:
  U32{cw(32n, 0n, col)}

# Bits is_lt(r, h), is_eq(r, x) and member(r, holes) from row r up.
def ltw(n: Nat, +r: Nat, +h: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p: WCon{Nat.is_lt(r, h), ltw(p, 1n+r, h)}

def eqw(n: Nat, +r: Nat, +x: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p: WCon{Nat.is_eq(r, x), eqw(p, 1n+r, x)}

def mw(n: Nat, +r: Nat, +holes: +List<Nat>) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p: WCon{M.member(r, holes), mw(p, 1n+r, holes)}

# The same words by structural recursion: one bit at x, and the bits below h.
def sb(n: Nat, x: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p:
      match x:
        case 0n: WCon{True{}, Word.zero(p)}
        case 1n+ +y: WCon{False{}, sb(p, y)}

def ones(n: Nat, h: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+ +p:
      match h:
        case 0n: Word.zero(1n+p)
        case 1n+g: WCon{True{}, ones(p, g)}

# ---------------------------------------------------------------------------
# Shifts and the borrow chain on one-bit words.

def shl_put_zero(n: Nat) -> {Word.shl.put(n, False{}, Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %shl_put_zero(p) : {WCon{False{}, Word.shl.put(p, False{}, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
      {==}

def shl_put_one(n: Nat) -> {Word.shl.put(n, True{}, Word.zero(n)) == sb(n, 0n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %shl_put_zero(p) : {WCon{True{}, Word.shl.put(p, False{}, Word.zero(p))} == WCon{True{}, _} : Word(1n+p)}
      {==}

def shl_put_sb(n: Nat, y: Nat) -> {Word.shl.put(n, False{}, sb(n, y)) == sb(n, 1n+y) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      match y:
        case 0n:
          %shl_put_one(p) : {WCon{False{}, Word.shl.put(p, True{}, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case 1n+ +z:
          %shl_put_sb(p, z) : {WCon{False{}, Word.shl.put(p, False{}, sb(p, z))} == WCon{False{}, _} : Word(1n+p)}
          {==}

def shl_sb(n: Nat, x: Nat) -> {Word.shl(n, sb(n, x)) == sb(n, 1n+x) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      match x:
        case 0n:
          %shl_put_one(p) : {WCon{False{}, Word.shl.put(p, True{}, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case 1n+ +y:
          %shl_put_sb(p, y) : {WCon{False{}, Word.shl.put(p, False{}, sb(p, y))} == WCon{False{}, _} : Word(1n+p)}
          {==}

def shln_one(x: Nat) -> {U32.shln(1, x) == U32{sb(32n, x)} : U32}:
  match x:
    case 0n: {==}
    case 1n+ +y:
      %Equal.sym(U32, U32.shln(1, y), U32{sb(32n, y)}, shln_one(y)) : {U32.shl(_) == U32{sb(32n, 1n+y)} : U32}
      %Equal.sym(Word(32n), Word.shl(32n, sb(32n, y)), sb(32n, 1n+y), shl_sb(32n, y)) : {U32{_} == U32{sb(32n, 1n+y)} : U32}
      {==}

def sub_zeros(n: Nat) -> {Word.adc(n, Word.zero(n), Word.zero(n), True{}, True{}) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %sub_zeros(p) : {WCon{False{}, Word.adc(p, Word.zero(p), Word.zero(p), True{}, True{})} == WCon{False{}, _} : Word(1n+p)}
      {==}

def borrow_sb(n: Nat, y: Nat) -> {Word.adc(n, sb(n, y), Word.zero(n), True{}, False{}) == ones(n, y) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      match y:
        case 0n:
          %sub_zeros(p) : {WCon{False{}, Word.adc(p, Word.zero(p), Word.zero(p), True{}, True{})} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case 1n+ +z:
          %borrow_sb(p, z) : {WCon{True{}, Word.adc(p, sb(p, z), Word.zero(p), True{}, False{})} == WCon{True{}, _} : Word(1n+p)}
          {==}

def sub_one(x: Nat) -> {U32.sub(U32{sb(32n, x)}, 1) == U32{ones(32n, x)} : U32}:
  match x:
    case 0n: {==}
    case 1n+ +y:
      %borrow_sb(31n, y) : {U32{WCon{True{}, Word.adc(31n, sb(31n, y), Word.zero(31n), True{}, False{})}} == U32{WCon{True{}, _}} : U32}
      {==}

# ---------------------------------------------------------------------------
# Comparison words.

def cons_eq(-n: Nat, -b: Bool, -x: Word(n), -y: Word(n), e: {x == y : Word(n)}) ->
  {WCon{b, x} == WCon{b, y} : Word(1n+n)}:
  Equal.cong(Word(n), Word(1n+n), w => WCon{b, w}, x, y, e)

def lt_zero(r: Nat) -> {Nat.is_lt(r, 0n) == False{} : Bool}:
  match r:
    case 0n: {==}
    case 1n+k: {==}

def ltw_zero(n: Nat, +r: Nat) -> {ltw(n, r, 0n) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %Equal.sym(Bool, Nat.is_lt(r, 0n), False{}, lt_zero(r)) : {WCon{_, ltw(p, 1n+r, 0n)} == Word.zero(1n+p) : Word(1n+p)}
      cons_eq(p, False{}, ltw(p, 1n+r, 0n), Word.zero(p), ltw_zero(p, 1n+r))

def ltw_succ(n: Nat, +r: Nat, +h: Nat) -> {ltw(n, 1n+r, 1n+h) == ltw(n, r, h) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      cons_eq(p, Nat.is_lt(r, h), ltw(p, 2n+r, 1n+h), ltw(p, 1n+r, h), ltw_succ(p, 1n+r, h))

def ones_ltw(n: Nat, h: Nat) -> {ones(n, h) == ltw(n, 0n, h) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      match h:
        case 0n:
          cons_eq(p, False{}, Word.zero(p), ltw(p, 1n, 0n), Equal.sym(Word(p), ltw(p, 1n, 0n), Word.zero(p), ltw_zero(p, 1n)))
        case 1n+ +g:
          cons_eq(p, True{}, ones(p, g), ltw(p, 1n, 1n+g),
            Equal.trans(Word(p), ones(p, g), ltw(p, 0n, g), ltw(p, 1n, 1n+g), ones_ltw(p, g),
              Equal.sym(Word(p), ltw(p, 1n, 1n+g), ltw(p, 0n, g), ltw_succ(p, 0n, g))))

def eqw_zero(n: Nat, +r: Nat) -> {eqw(n, 1n+r, 0n) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      cons_eq(p, False{}, eqw(p, 2n+r, 0n), Word.zero(p), eqw_zero(p, 1n+r))

def eqw_succ(n: Nat, +r: Nat, +x: Nat) -> {eqw(n, 1n+r, 1n+x) == eqw(n, r, x) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      cons_eq(p, Nat.is_eq(r, x), eqw(p, 2n+r, 1n+x), eqw(p, 1n+r, x), eqw_succ(p, 1n+r, x))

def sb_eqw(n: Nat, x: Nat) -> {sb(n, x) == eqw(n, 0n, x) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      match x:
        case 0n:
          cons_eq(p, True{}, Word.zero(p), eqw(p, 1n, 0n), Equal.sym(Word(p), eqw(p, 1n, 0n), Word.zero(p), eqw_zero(p, 0n)))
        case 1n+ +y:
          cons_eq(p, False{}, sb(p, y), eqw(p, 1n, 1n+y),
            Equal.trans(Word(p), sb(p, y), eqw(p, 0n, y), eqw(p, 1n, 1n+y), sb_eqw(p, y),
              Equal.sym(Word(p), eqw(p, 1n, 1n+y), eqw(p, 0n, y), eqw_succ(p, 0n, y))))

def or_mw(n: Nat, +r: Nat, +x: Nat, +rest: +List<Nat>) ->
  {Word.or(n, eqw(n, r, x), mw(n, r, rest)) == mw(n, r, Con{x, rest}) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      cons_eq(p, M.member(r, Con{x, rest}), Word.or(p, eqw(p, 1n+r, x), mw(p, 1n+r, rest)), mw(p, 1n+r, Con{x, rest}), or_mw(p, 1n+r, x, rest))

def holes_mw(holes: +List<Nat>) -> {M.holes_word(holes) == U32{mw(32n, 0n, holes)} : U32}:
  match holes:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(U32, U32.shln(1, x), U32{sb(32n, x)}, shln_one(x)) :
        {U32.or(_, M.holes_word(rest)) == U32{mw(32n, 0n, Con{x, rest})} : U32}
      %Equal.sym(U32, M.holes_word(rest), U32{mw(32n, 0n, rest)}, holes_mw(rest)) :
        {U32.or(U32{sb(32n, x)}, _) == U32{mw(32n, 0n, Con{x, rest})} : U32}
      %Equal.sym(Word(32n), sb(32n, x), eqw(32n, 0n, x), sb_eqw(32n, x)) :
        {U32{Word.or(32n, _, mw(32n, 0n, rest))} == U32{mw(32n, 0n, Con{x, rest})} : U32}
      Equal.cong(Word(32n), U32, w => U32{w}, Word.or(32n, eqw(32n, 0n, x), mw(32n, 0n, rest)), mw(32n, 0n, Con{x, rest}), or_mw(32n, 0n, x, rest))

def and_word(n: Nat, +r: Nat, +h: Nat, +holes: +List<Nat>) ->
  {Word.and(n, ltw(n, r, h), Word.not(n, mw(n, r, holes))) == cw(n, r, M.Col{h, holes}) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      cons_eq(p, M.filled(r, M.Col{h, holes}), Word.and(p, ltw(p, 1n+r, h), Word.not(p, mw(p, 1n+r, holes))), cw(p, 1n+r, M.Col{h, holes}), and_word(p, 1n+r, h, holes))

# ===========================================================================
# 1. Column words
# ===========================================================================

# Guarantees: `M.word(col)` is the word whose bit r is `M.filled(r, col)`, for every column (no bound on its height or holes).
# Why it matters: the remaining column facts of the bridge are proved one row at a time on this form.
law model_word_bits:
  for col: M.Col
  {M.word(col) == cu(col) : U32}

def model_word_bits(col):
  match col:
    case M.Col{+h, +holes}:
      %Equal.sym(U32, U32.shln(1, h), U32{sb(32n, h)}, shln_one(h)) :
        {U32.and(U32.sub(_, 1), U32.not(M.holes_word(holes))) == cu(M.Col{h, holes}) : U32}
      %Equal.sym(U32, U32.sub(U32{sb(32n, h)}, 1), U32{ones(32n, h)}, sub_one(h)) :
        {U32.and(_, U32.not(M.holes_word(holes))) == cu(M.Col{h, holes}) : U32}
      %Equal.sym(U32, M.holes_word(holes), U32{mw(32n, 0n, holes)}, holes_mw(holes)) :
        {U32.and(U32{ones(32n, h)}, U32.not(_)) == cu(M.Col{h, holes}) : U32}
      %Equal.sym(Word(32n), ones(32n, h), ltw(32n, 0n, h), ones_ltw(32n, h)) :
        {U32{Word.and(32n, _, Word.not(32n, mw(32n, 0n, holes)))} == cu(M.Col{h, holes}) : U32}
      Equal.cong(Word(32n), U32, w => U32{w}, Word.and(32n, ltw(32n, 0n, h), Word.not(32n, mw(32n, 0n, holes))), cw(32n, 0n, M.Col{h, holes}), and_word(32n, 0n, h, holes))

# ---------------------------------------------------------------------------
# Order facts.

def and_l(+a: Bool, b: Bool, e: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: e

def and_r(a: Bool, +b: Bool, e: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}: e
    case False{}: Empty.absurd({b == True{} : Bool}, A.false_true(e))

def nat_eq(+a: Nat, +b: Nat, e: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(e))
    case 1n+j 0n: Empty.absurd({1n+j == 0n : Nat}, A.false_true(e))
    case 1n+ +j 1n+ +k: Equal.cong(Nat, Nat, v => 1n+v, j, k, nat_eq(j, k, e))

def lt_ne(+x: Nat, +r: Nat, lt: {Nat.is_lt(x, r) == True{} : Bool}) -> {Nat.is_eq(r, x) == False{} : Bool}:
  match x r:
    case 0n 0n: Empty.absurd({Nat.is_eq(0n, 0n) == False{} : Bool}, A.false_true(lt))
    case 0n 1n+k: {==}
    case 1n+j 0n: {==}
    case 1n+j 1n+k: lt_ne(j, k, lt)

def lt_le(+a: Nat, +b: Nat, lt: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_le(a, b) == True{} : Bool}:
  match a b:
    case 0n k: A.zero_le(k)
    case 1n+j 0n: Empty.absurd({Nat.is_le(1n+j, 0n) == True{} : Bool}, A.false_true(lt))
    case 1n+j 1n+k: lt_le(j, k, lt)

def le_not_lt(+h: Nat, +r: Nat, le: {Nat.is_le(h, r) == True{} : Bool}) -> {Nat.is_lt(r, h) == False{} : Bool}:
  match h r:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+j 0n: Empty.absurd({Nat.is_lt(0n, 1n+j) == False{} : Bool}, A.false_true(le))
    case 1n+j 1n+k: le_not_lt(j, k, le)

def le_sub_zero(+h: Nat, +r: Nat, le: {Nat.is_le(h, r) == True{} : Bool}) -> {Nat.sub(h, r) == 0n : Nat}:
  match h r:
    case 0n _: {==}
    case 1n+j 0n: Empty.absurd({Nat.sub(1n+j, 0n) == 0n : Nat}, A.false_true(le))
    case 1n+j 1n+k: le_sub_zero(j, k, le)

def lt_self(r: Nat) -> {Nat.is_lt(r, 1n+r) == True{} : Bool}:
  match r:
    case 0n: {==}
    case 1n+k: lt_self(k)

# Every hole of a list accepted by `holes_ok(holes, top)` is below top.
def mem_above(holes: +List<Nat>, +top: Nat, +r: Nat, +ok: {M.holes_ok(holes, top) == True{} : Bool},
  le: {Nat.is_le(top, r) == True{} : Bool}) -> {M.member(r, holes) == False{} : Bool}:
  match holes:
    case Nil{}: {==}
    case Con{+x, +rest}:
      +xt = and_l(Nat.is_lt(x, top), M.holes_ok(rest, x), ok)
      +xr = A.succ_le_lt(x, r, A.le_trans(1n+x, top, r, A.lt_succ_le(x, top, xt), le))
      %Equal.sym(Bool, Nat.is_eq(r, x), False{}, lt_ne(x, r, xr)) : {Bool.or(_, M.member(r, rest)) == False{} : Bool}
      mem_above(rest, x, r, and_r(Nat.is_lt(x, top), M.holes_ok(rest, x), ok), lt_le(x, r, xr))

def sub0_ok(+g: Nat, holes: +List<Nat>, ok: {M.holes_ok(holes, Nat.sub(g, 0n)) == True{} : Bool}) ->
  {M.holes_ok(holes, g) == True{} : Bool}:
  match g:
    case 0n: ok
    case 1n+q: ok

# The top cell of a nonempty column is filled.
def top_ok(h: Nat, holes: +List<Nat>) -> Bool:
  match h:
    case 0n: True{}
    case 1n+g: Bool.not(M.member(g, holes))

def top_from_ok(+h: Nat, +holes: +List<Nat>, ok: {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}) ->
  {top_ok(h, holes) == True{} : Bool}:
  match h:
    case 0n: {==}
    case 1n+ +g:
      %Equal.sym(Bool, M.member(g, holes), False{}, mem_above(holes, g, g, sub0_ok(g, holes, ok), A.le_refl(g))) :
        {Bool.not(_) == True{} : Bool}
      {==}

# ---------------------------------------------------------------------------
# Column height by the bit scan.

# One scan step: the bit at row r is the top when h = r + 1 and empty when h <= r.
def step_gen(+h: Nat, +r: Nat, +b: Bool,
  beq: {Nat.is_eq(h, 1n+r) == True{} : Bool} -> {b == True{} : Bool},
  bge: {Nat.is_le(h, r) == True{} : Bool} -> {b == False{} : Bool}) ->
  {Fast.hstep(Nat.sub(h, 1n+r), b) == Nat.sub(h, r) : Nat}:
  match h r:
    case 0n _:
      %Equal.sym(Bool, b, False{}, bge(A.zero_le(r))) : {Fast.hstep(0n, _) == 0n : Nat}
      {==}
    case 1n 0n:
      %Equal.sym(Bool, b, True{}, beq({==})) : {Fast.hstep(0n, _) == 1n : Nat}
      {==}
    case 2n+q 0n: {==}
    case 1n+g 1n+k: step_gen(g, k, b, beq, bge)

def filled_top(+h: Nat, +r: Nat, +holes: +List<Nat>, top: {top_ok(h, holes) == True{} : Bool},
  e: {Nat.is_eq(h, 1n+r) == True{} : Bool}) -> {M.filled(r, M.Col{h, holes}) == True{} : Bool}:
  +same = nat_eq(h, 1n+r, e)
  %Equal.sym(Nat, h, 1n+r, same) : {M.filled(r, M.Col{_, holes}) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(r, 1n+r), True{}, lt_self(r)) : {Bool.and(_, Bool.not(M.member(r, holes))) == True{} : Bool}
  %same : {top_ok(_, holes) == True{} : Bool}
  top

def filled_low(+h: Nat, +r: Nat, holes: +List<Nat>, le: {Nat.is_le(h, r) == True{} : Bool}) ->
  {M.filled(r, M.Col{h, holes}) == False{} : Bool}:
  %Equal.sym(Bool, Nat.is_lt(r, h), False{}, le_not_lt(h, r, le)) : {Bool.and(_, Bool.not(M.member(r, holes))) == False{} : Bool}
  {==}

def hf(n: Nat, +r: Nat, +h: Nat, +holes: +List<Nat>, bound: {Nat.is_le(h, Nat.add(n, r)) == True{} : Bool},
  +top: {top_ok(h, holes) == True{} : Bool}) ->
  {Fast.hfold(n, cw(n, r, M.Col{h, holes})) == Nat.sub(h, r) : Nat}:
  match n:
    case 0n: Equal.sym(Nat, Nat.sub(h, r), 0n, le_sub_zero(h, r, bound))
    case 1n+ +p:
      +bound2 = A.le_right(h, 1n+Nat.add(p, r), Nat.add(p, 1n+r), Equal.sym(Nat, Nat.add(p, 1n+r), 1n+Nat.add(p, r), A.add_succ(p, r)), bound)
      %Equal.sym(Nat, Fast.hfold(p, cw(p, 1n+r, M.Col{h, holes})), Nat.sub(h, 1n+r), hf(p, 1n+r, h, holes, bound2, top)) :
        {Fast.hstep(_, M.filled(r, M.Col{h, holes})) == Nat.sub(h, r) : Nat}
      step_gen(h, r, M.filled(r, M.Col{h, holes}), e => filled_top(h, r, holes, top, e), e => filled_low(h, r, holes, e))

# ===========================================================================
# 2. Column height (fact 3)
# ===========================================================================

# Guarantees: the bit-scan height of a column accepted by `M.col_ok` is its model height h.
# Why it matters: the drop distance of `Fast.play` reads only these heights.
law model_height_fast:
  for +h: Nat
  for +holes: +List<Nat>
  for +ok: {M.col_ok(M.Col{h, holes}) == True{} : Bool}
  {Fast.height(cu(M.Col{h, holes})) == h : Nat}

def model_height_fast(h, holes, ok):
  +le20 = and_l(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok)
  +top = top_from_ok(h, holes, and_r(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok))
  %Equal.sym(Nat, h, Nat.sub(h, 0n), Equal.sym(Nat, Nat.sub(h, 0n), h, A.sub_zero(h))) : {Fast.height(cu(M.Col{h, holes})) == _ : Nat}
  hf(32n, 0n, h, holes, A.le_trans(h, 20n, 32n, le20, {==}), top)

# Guarantees: `G.height` of the word of a column accepted by `M.col_ok` is its model height h.
# Why it matters: fact 3 of the bridge, the column height `G.play` measures.
law model_height_same:
  for +h: Nat
  for +holes: +List<Nat>
  for ok: {M.col_ok(M.Col{h, holes}) == True{} : Bool}
  {G.height(M.word(M.Col{h, holes})) == h : Nat}

def model_height_same(h, holes, ok):
  %Equal.sym(U32, M.word(M.Col{h, holes}), cu(M.Col{h, holes}), model_word_bits(M.Col{h, holes})) : {G.height(_) == h : Nat}
  %FP.height_same(cu(M.Col{h, holes})) : {_ == h : Nat}
  model_height_fast(h, holes, ok)
