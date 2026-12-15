import Base
import ../Tetris/Game.bend as G
import ../Tetris/Solid.bend as S
import ../Tetris/Cells.bend as C
import ../Tetris/Equality.bend as E
import ../Tetris/Invariant.bend as Inv
import ../Tetris/FamilyStream.bend as R
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./WordEquality.bend as Words
import ./FullClear.bend as Clear
import ./FilterIndex.bend as Index
import ./Solid.bend as Solid
import ./BoardUniverse.bend as Universe

# 08. Online policies and entry
#
# Coverage must include every board accepted by the landing bitset,
# regardless of the arithmetic that selected a word and a bit. The key
# guard reduces this obligation to seven possible values per column.

def split(+x: Bool, +y: Bool, good: {Bool.or(Bool.not(x), Bool.not(y)) == False{} : Bool}) ->
  {x == True{} : Bool} & {y == True{} : Bool}:
  match x y:
    case True{} True{}: ({==}, {==})
    case False{} +b:
      Empty.absurd({False{} == True{} : Bool} & {b == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, good)))
    case True{} False{}:
      Empty.absurd({True{} == True{} : Bool} & {False{} == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, good)))

def clear(+x: U32, +y: U32, good: {U32.is_zero(U32.or(x, y)) == True{} : Bool}) ->
  {U32.is_zero(x) == True{} : Bool} & {U32.is_zero(y) == True{} : Bool}:
  split(U32.is_zero(x), U32.is_zero(y),
    Equal.trans(Bool, Bool.or(U32.is_ne(x, 0), U32.is_ne(y, 0)), U32.is_ne(U32.or(x, y), 0), False{},
      Equal.sym(Bool, U32.is_ne(U32.or(x, y), 0), Bool.or(U32.is_ne(x, 0), U32.is_ne(y, 0)),
        Bits.u32_nonzero_or(x, y)),
      Equal.cong(Bool, Bool, Bool.not, U32.is_zero(U32.or(x, y)), True{}, good)))

def no_bits(+value: Bool, no: {Bool.not(value) == True{} : Bool}) -> {value == False{} : Bool}:
  match value:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(no))

def blank(+n: Nat, +w: Word(n), zero: {S.zero_bits(n, w) == True{} : Bool}) ->
  {w == Word.zero(n) : Word(n)}:
  Clear.nonzero_false(n, w, no_bits(Bits.nonzero(n, w),
    Equal.trans(Bool, Bool.not(Bits.nonzero(n, w)), S.zero_bits(n, w), True{}, Solid.zeros_spec(n, w), zero)))

def runs(n: Nat, limit: Nat) -> +List<Word(n)>:
  match n limit:
    case 0n _: [WNil{}]
    case 1n+ +p 0n: [Word.zero(1n+p)]
    case 1n+ +p 1n+k: Con{Word.zero(1n+p), Inv.prefix(p, runs(p,k), True{}, [])}

def listed(+n: Nat, +limit: Nat, +w: Word(n), solid: {S.prefix_bits(n, w) == True{} : Bool},
  stop: {C.bit(n, w, limit) == False{} : Bool}) -> E.Member(Word(n), w, runs(n, limit)):
  match n limit w:
    case 0n _ WNil{}: Inl{{==}}
    case 1n+ +p 0n WCon{False{},+tail}:
      Inl{Words.cons(p, False{}, tail, Word.zero(p), blank(p, tail, solid))}
    case 1n+ +p 0n WCon{True{},+tail}:
      Empty.absurd(E.Member(Word(1n+p), WCon{True{},tail}, runs(1n+p, 0n)),
        A.false_true(Equal.sym(Bool, True{}, False{}, stop)))
    case 1n+ +p 1n+ +k WCon{False{},+tail}:
      Inl{Words.cons(p, False{}, tail, Word.zero(p), blank(p, tail, solid))}
    case 1n+ +p 1n+ +k WCon{True{},+tail}:
      Inr{Universe.prefix_hit(p, runs(p,k), True{}, [], tail, listed(p, k, tail, solid, stop))}

def columns() -> +List<U32>:
  Inv.wrap(runs(32n, 6n))

def include_run(+value: U32, solid: {S.column_prefix(value) == True{} : Bool}, stop: {C.cell(value, 6n) == False{} : Bool}) ->
  E.Member(U32, value, columns()):
  match value:
    case U32{+w}: Universe.wrap_hit(runs(32n, 6n), w, listed(32n, 6n, w, solid, stop))

def admitted(+value: U32, checks: {U32.is_zero(U32.shrn(value, 6n)) == True{} : Bool} & {S.column(value) == True{} : Bool}) ->
  E.Member(U32, value, columns()):
  (top, prefix) = checks
  +solid = Equal.trans(Bool, S.column_prefix(value), S.column(value), True{},
    Equal.sym(Bool, S.column(value), S.column_prefix(value), Solid.column(value)), prefix)
  +stop = Equal.trans(Bool, C.cell(value, 6n), C.cell(U32.shrn(value, 6n), 0n), False{},
    Equal.sym(Bool, C.cell(U32.shrn(value, 6n), 0n), C.cell(value, 6n), Index.shrn_cell_index(value, 6n, 0n)),
    Equal.cong(U32, Bool, x => C.cell(x, 0n), U32.shrn(value, 6n), 0, Clear.zero_true(U32.shrn(value, 6n), top)))
  include_run(value, solid, stop)

# Guarantees: the key guard admits only 0, 1, 3, 7, 15, 31 and 63, for any input word.
# Why it matters: a seventh row or a buried hole cannot borrow a solid column's landing bit.
law family_column_listed:
  for +value: U32
  for good: {U32.is_zero(R.invalid(value)) == True{} : Bool}
  E.Member(U32, value, columns())
def family_column_listed(value, good):
  admitted(value, clear(U32.shrn(value, 6n), U32.and(value, U32.inc(value)), good))

def left(+x: U32, +y: U32, good: {U32.is_zero(U32.or(x, y)) == True{} : Bool}) ->
  {U32.is_zero(x) == True{} : Bool}:
  Pair.fst({U32.is_zero(x) == True{} : Bool}, {U32.is_zero(y) == True{} : Bool}, clear(x, y, good))

def right(+x: U32, +y: U32, good: {U32.is_zero(U32.or(x, y)) == True{} : Bool}) ->
  {U32.is_zero(y) == True{} : Bool}:
  Pair.snd({U32.is_zero(x) == True{} : Bool}, {U32.is_zero(y) == True{} : Bool}, clear(x, y, good))

def group(+a: U32, +b: U32, +c: U32, +d: U32, +e: U32) -> U32:
  U32.or(U32.or(R.invalid(a), R.invalid(b)), U32.or(R.invalid(c), U32.or(R.invalid(d), R.invalid(e))))

def five(+a: U32, +b: U32, +c: U32, +d: U32, +e: U32, +k: Nat, +rest: +List<U32>,
  +good: {U32.is_zero(group(a,b,c,d,e)) == True{} : Bool}, later: Universe.Fits(k, rest, columns())) ->
  Universe.Fits(5n+k, Con{a,Con{b,Con{c,Con{d,Con{e,rest}}}}}, columns()):
  +ab = U32.or(R.invalid(a), R.invalid(b))
  +de = U32.or(R.invalid(d), R.invalid(e))
  +cde = U32.or(R.invalid(c), de)
  +ab_ok = left(ab, cde, good)
  +cde_ok = right(ab, cde, good)
  +de_ok = right(R.invalid(c), de, cde_ok)
  (family_column_listed(a, left(R.invalid(a), R.invalid(b), ab_ok)),
    family_column_listed(b, right(R.invalid(a), R.invalid(b), ab_ok)),
    family_column_listed(c, left(R.invalid(c), de, cde_ok)),
    family_column_listed(d, left(R.invalid(d), R.invalid(e), de_ok)),
    family_column_listed(e, right(R.invalid(d), R.invalid(e), de_ok)), later)

def has_key(rank: Maybe<&2, U32>) -> Bool:
  match rank:
    case None{}: False{}
    case Some{r}: True{}

def guard(+ok: Bool, r: U32,
  present: {has_key(Bool.pick(Maybe<&2, U32>, ok, Some{r}, None{})) == True{} : Bool}) ->
  {ok == True{} : Bool}:
  match ok:
    case False{}: present
    case True{}: {==}

# Guarantees: the ten columns of every board with a key lie in the seven-value product.
# Why it matters: checking this product covers every possible bitset hit, even if the index were to collide.
law family_key_domain:
  for +board: G.Board
  for present: {has_key(R.key(board)) == True{} : Bool}
  Universe.Fits(10n, C.columns(board), columns())
def family_key_domain(board, present):
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      +low = group(a,b,c,d,e)
      +high = group(f,g,h,i,j)
      +prefix = R.digit(R.digit(R.digit(R.digit(R.digit(0,a),b),c),d),e)
      +rank = R.digit(R.digit(R.digit(R.digit(R.digit(prefix,f),g),h),i),j)
      +good = guard(U32.is_zero(U32.or(low, high)), rank, present)
      five(a,b,c,d,e,5n,[f,g,h,i,j], left(low, high, good),
        five(f,g,h,i,j,0n,[], right(low, high, good), Unit{}))
