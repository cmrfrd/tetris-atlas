import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelPlace.bend as MP
import ./ModelClear.bend as MCl
import ./ModelClearWord.bend as MCW
import ./ModelLoss.bend as MLo
import ./ModelRows.bend as MR
import ./ModelFill.bend as MF
import ./ModelTopOut.bend as MT

# The clearing move of the model bridge, column by column (Proofs/Model.bend,
# facts 6-8 when rows clear).
#
# The rows R that the walk `M.fill` reports are increasing from row 0
# (`asc_fill`), at most as many as the piece has rows (`cnt_fill`), and,
# being full, filled in every column (`allfil`). A placed column is `good`:
# height at most 32 and holes strictly decreasing below the height. Then
#
#   every r in R:  r < h  and  r is no hole       (blw_fil, disj_gen)
#   cleared column word = game's cleared word      (col_word, by MCW.model_clear_same)
#   cleared holes stay decreasing below the top    (lower_ok, unc_ok)
#
# A hole z moves to z - below(R, z); comparing two moved rows is comparing
# the old rows (`MCl.clear_cmp`), so the order survives the clear:
#
#   holes [5, 2], R = [3]     lowered [4, 2]     h 7 -> 6
#
# and `uncover` drops a top that rests on a hole without breaking the
# order, so the cleared column has a filled top (`col_wok`). The
# ten-column extractions are written out by the ignored generator
# artifacts/w1/bridge3/gen/gen_wetcol.py in the worker-1 worktree.

# A column the clear handles: height at most 32, holes strictly decreasing below the height.
def good(col: M.Col) -> Bool:
  match col:
    case M.Col{+h, holes}: Bool.and(Nat.is_le(h, 32n), M.holes_ok(holes, h))

def good10(board: M.Board) -> Bool:
  match board:
    case M.Board{a, b, c, d, e, f, g, h, i, j, rows}:
      Bool.and(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))))

# Every element of L is a member of K.
def allmem(L: +List<Nat>, +K: +List<Nat>) -> Bool:
  match L:
    case Nil{}: True{}
    case Con{x, rest}: Bool.and(M.member(x, K), allmem(rest, K))

# Every row of L is a filled cell of the column.
def allfil(L: +List<Nat>, +col: M.Col) -> Bool:
  match L:
    case Nil{}: True{}
    case Con{x, rest}: Bool.and(M.filled(x, col), allfil(rest, col))

# Every row of L is full on the board.
def allfull(L: +List<Nat>, +board: M.Board) -> Bool:
  match L:
    case Nil{}: True{}
    case Con{x, rest}: Bool.and(M.full(x, board), allfull(rest, board))

# Column k of a board (column a past the ninth).
def colat(k: Nat, board: M.Board) -> M.Col:
  match k board:
    case 0n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: a
    case 1n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: b
    case 2n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: c
    case 3n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: d
    case 4n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: e
    case 5n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: f
    case 6n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: g
    case 7n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: h
    case 8n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: i
    case 9n M.Board{a, b, c, d, e, f, g, h, i, j, rows}: j
    case _ M.Board{a, b, c, d, e, f, g, h, i, j, rows}: a

# The holes of a column lie strictly below its top cell.
def ctop(col: M.Col) -> Bool:
  match col:
    case M.Col{+h, holes}: M.holes_ok(holes, Nat.sub(h, 1n))

def chgt(col: M.Col) -> Nat:
  match col:
    case M.Col{h, holes}: h

# ---------------------------------------------------------------------------
# List facts.

def ft_absurd(+b: Bool, e1: {b == False{} : Bool}, e2: {b == True{} : Bool}) -> Empty:
  match b:
    case True{}: A.false_true(Equal.sym(Bool, True{}, False{}, e1))
    case False{}: A.false_true(e2)

def allmem_cons(L: +List<Nat>, +x: Nat, +K: +List<Nat>, +e: {allmem(L, K) == True{} : Bool}) -> {allmem(L, Con{x, K}) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+z, +rest}:
      %Equal.sym(Bool, M.member(z, K), True{}, MC.and_l(M.member(z, K), allmem(rest, K), e)) :
        {Bool.and(Bool.or(Nat.is_eq(z, x), _), allmem(rest, Con{x, K})) == True{} : Bool}
      %Equal.sym(Bool, Bool.or(Nat.is_eq(z, x), True{}), True{}, MCW.or_true(Nat.is_eq(z, x))) :
        {Bool.and(_, allmem(rest, Con{x, K})) == True{} : Bool}
      allmem_cons(rest, x, K, MC.and_r(M.member(z, K), allmem(rest, K), e))

def allmem_refl(L: +List<Nat>) -> {allmem(L, L) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, Nat.is_eq(x, x), True{}, MCW.eq_refl(x)) :
        {Bool.and(Bool.or(_, M.member(x, rest)), allmem(rest, Con{x, rest})) == True{} : Bool}
      allmem_cons(rest, x, rest, allmem_refl(rest))

def mem_tr(+z: Nat, +r: Nat, +holes: +List<Nat>, zr: {z == r : Nat}, mz: {M.member(z, holes) == True{} : Bool}) -> {M.member(r, holes) == True{} : Bool}:
  %zr : {M.member(_, holes) == True{} : Bool}
  mz

def mem_hole_case(+z: Nat, +r: Nat, rest: +List<Nat>, +h: Nat, +holes: +List<Nat>, mz: {M.member(z, holes) == True{} : Bool},
  fr: {M.filled(r, M.Col{h, holes}) == True{} : Bool}, ih: {M.member(z, rest) == False{} : Bool},
  c: Either<&2, &2, {Nat.is_eq(z, r) == True{} : Bool}, {Nat.is_eq(z, r) == False{} : Bool}>) ->
  {Bool.or(Nat.is_eq(z, r), M.member(z, rest)) == False{} : Bool}:
  match c:
    case Inl{e}:
      +nr = MCl.not_true(M.member(r, holes), MC.and_r(Nat.is_lt(r, h), Bool.not(M.member(r, holes)), fr))
      Empty.absurd({Bool.or(Nat.is_eq(z, r), M.member(z, rest)) == False{} : Bool},
        ft_absurd(M.member(r, holes), nr, mem_tr(z, r, holes, MC.nat_eq(z, r, e), mz)))
    case Inr{e}:
      %Equal.sym(Bool, Nat.is_eq(z, r), False{}, e) : {Bool.or(_, M.member(z, rest)) == False{} : Bool}
      ih

# A hole of a column is no row that is filled in it.
def mem_hole(+z: Nat, L: +List<Nat>, +h: Nat, +holes: +List<Nat>, +mz: {M.member(z, holes) == True{} : Bool},
  +af: {allfil(L, M.Col{h, holes}) == True{} : Bool}) -> {M.member(z, L) == False{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+r, +rest}:
      mem_hole_case(z, r, rest, h, holes, mz,
        MC.and_l(M.filled(r, M.Col{h, holes}), allfil(rest, M.Col{h, holes}), af),
        mem_hole(z, rest, h, holes, mz, MC.and_r(M.filled(r, M.Col{h, holes}), allfil(rest, M.Col{h, holes}), af)),
        MCl.bcut(Nat.is_eq(z, r)))

def disj_gen(H: +List<Nat>, +L: +List<Nat>, +h: Nat, +holes: +List<Nat>, +sub: {allmem(H, holes) == True{} : Bool},
  +af: {allfil(L, M.Col{h, holes}) == True{} : Bool}) -> {MCl.disj(H, L) == True{} : Bool}:
  match H:
    case Nil{}: {==}
    case Con{+z, +rest}:
      %Equal.sym(Bool, M.member(z, L), False{}, mem_hole(z, L, h, holes, MC.and_l(M.member(z, holes), allmem(rest, holes), sub), af)) :
        {Bool.and(Bool.not(_), MCl.disj(rest, L)) == True{} : Bool}
      disj_gen(rest, L, h, holes, MC.and_r(M.member(z, holes), allmem(rest, holes), sub), af)

def blw_fil(L: +List<Nat>, +h: Nat, +holes: +List<Nat>, +af: {allfil(L, M.Col{h, holes}) == True{} : Bool}) -> {MCl.blw(L, h) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      +fx = MC.and_l(M.filled(x, M.Col{h, holes}), allfil(rest, M.Col{h, holes}), af)
      %Equal.sym(Bool, Nat.is_lt(x, h), True{}, MC.and_l(Nat.is_lt(x, h), Bool.not(M.member(x, holes)), fx)) :
        {Bool.and(_, MCl.blw(rest, h)) == True{} : Bool}
      blw_fil(rest, h, holes, MC.and_r(M.filled(x, M.Col{h, holes}), allfil(rest, M.Col{h, holes}), af))

# ---------------------------------------------------------------------------
# Good columns.

def hok_weak(holes: +List<Nat>, +a: Nat, +b: Nat, +ok: {M.holes_ok(holes, a) == True{} : Bool}, +le: {Nat.is_le(a, b) == True{} : Bool}) ->
  {M.holes_ok(holes, b) == True{} : Bool}:
  match holes:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, Nat.is_lt(x, b), True{}, MCl.lt_le_lt(x, a, b, MC.and_l(Nat.is_lt(x, a), M.holes_ok(rest, x), ok), le)) :
        {Bool.and(_, M.holes_ok(rest, x)) == True{} : Bool}
      MC.and_r(Nat.is_lt(x, a), M.holes_ok(rest, x), ok)

def good_ok(col: M.Col, +ok: {M.col_ok(col) == True{} : Bool}) -> {good(col) == True{} : Bool}:
  match col:
    case M.Col{+h, +holes}:
      +le20 = MC.and_l(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok)
      %Equal.sym(Bool, Nat.is_le(h, 32n), True{}, A.le_trans(h, 20n, 32n, le20, {==})) : {Bool.and(_, M.holes_ok(holes, h)) == True{} : Bool}
      hok_weak(holes, Nat.sub(h, 1n), h, MC.and_r(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok), A.sub_le(h, 1n))

def hok_push(+h: Nat, holes: +List<Nat>, ok: {M.holes_ok(holes, h) == True{} : Bool}) -> {M.holes_ok(Con{h, holes}, 1n+h) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_lt(h, 1n+h), True{}, MC.lt_self(h)) : {Bool.and(_, M.holes_ok(holes, h)) == True{} : Bool}
  ok

def le_shift(+p: Nat, +h: Nat, +T: Nat, le: {Nat.is_le(1n+Nat.add(p, h), T) == True{} : Bool}) -> {Nat.is_le(Nat.add(p, 1n+h), T) == True{} : Bool}:
  %Equal.sym(Nat, Nat.add(p, 1n+h), 1n+Nat.add(p, h), A.add_succ(p, h)) : {Nat.is_le(_, T) == True{} : Bool}
  le

def gap_ok(k: Nat, +h: Nat, +holes: +List<Nat>, +T: Nat, ok: {M.holes_ok(holes, h) == True{} : Bool},
  le: {Nat.is_le(Nat.add(k, h), T) == True{} : Bool}) -> {M.holes_ok(M.gap(k, h, holes), T) == True{} : Bool}:
  match k:
    case 0n: hok_weak(holes, h, T, ok, le)
    case 1n+ +p: gap_ok(p, 1n+h, Con{h, holes}, T, hok_push(h, holes, ok), le_shift(p, h, T, le))

def low_le(+low: Nat, +h: Nat, +n: Nat, hl: {Nat.is_le(h, low) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(Nat.sub(low, h), h), Nat.add(n, low)) == True{} : Bool}:
  %Equal.sym(Nat, Nat.add(Nat.sub(low, h), h), low, MP.low_sum(low, h, hl)) : {Nat.is_le(_, Nat.add(n, low)) == True{} : Bool}
  MP.le_add(n, low)

# Guarantees: a column of a normal board stays good after a piece column lands on it at a row y <= 20 at least its need.
# Why it matters: every column of a placed board can be cleared (`col_word`, `col_wok`).
law good_put:
  for pc: M.PC
  for +y: Nat
  for col: M.Col
  for +ok: {M.col_ok(col) == True{} : Bool}
  for +ny: {Nat.is_le(M.need(pc, col), y) == True{} : Bool}
  for +y20: {Nat.is_le(y, 20n) == True{} : Bool}
  for +pk: {MT.pcok(pc) == True{} : Bool}
  {good(M.put(pc, y, col)) == True{} : Bool}

def good_put(pc, y, col, ok, ny, y20, pk):
  match pc col:
    case M.Blank{} c: good_ok(c, ok)
    case M.Cells{+b, +n} M.Col{+h, +holes}:
      +w = MT.wok_put(M.Cells{b, n}, y, M.Col{h, holes}, ok, ny, y20, pk)
      %Equal.sym(Bool, Nat.is_le(Nat.add(n, Nat.add(b, y)), 32n), True{},
        MC.and_l(Nat.is_le(Nat.add(n, Nat.add(b, y)), 32n), MC.top_ok(Nat.add(n, Nat.add(b, y)), M.gap(Nat.sub(Nat.add(b, y), h), h, holes)), w)) :
        {Bool.and(_, M.holes_ok(M.gap(Nat.sub(Nat.add(b, y), h), h, holes), Nat.add(n, Nat.add(b, y)))) == True{} : Bool}
      gap_ok(Nat.sub(Nat.add(b, y), h), h, holes, Nat.add(n, Nat.add(b, y)),
        hok_weak(holes, Nat.sub(h, 1n), h, MC.and_r(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok), A.sub_le(h, 1n)),
        low_le(Nat.add(b, y), h, n, MR.need_low(b, h, y, ny)))

# ---------------------------------------------------------------------------
# Order of the cleared holes.

def cmp_refl(+n: Nat) -> {Nat.cmp(n, n) == EQ{} : Cmp}:
  match n:
    case 0n: {==}
    case 1n+p: cmp_refl(p)

def cmp_eq(+a: Nat, +b: Nat, e: {Nat.cmp(a, b) == EQ{} : Cmp}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(Equal.cong(Cmp, Bool, c => Cmp.is_eq(c), LT{}, EQ{}, e)))
    case 1n+j 0n: Empty.absurd({1n+j == 0n : Nat}, A.false_true(Equal.cong(Cmp, Bool, c => Cmp.is_eq(c), GT{}, EQ{}, e)))
    case 1n+j 1n+k: Equal.cong(Nat, Nat, v => 1n+v, j, k, cmp_eq(j, k, e))

# A kept row z moves to z - below(R, z), whose old row is z again.
def ups_back(+R: +List<Nat>, +z: Nat, +lo: Nat, +asc_r: {MCl.asc(R, lo) == True{} : Bool}, +mz: {M.member(z, R) == False{} : Bool}) ->
  {MCl.ups(R, Nat.sub(z, M.below(R, z))) == z : Nat}:
  cmp_eq(MCl.ups(R, Nat.sub(z, M.below(R, z))), z,
    Equal.trans(Cmp, Nat.cmp(MCl.ups(R, Nat.sub(z, M.below(R, z))), z), Nat.cmp(Nat.sub(z, M.below(R, z)), Nat.sub(z, M.below(R, z))), EQ{},
      Equal.sym(Cmp, Nat.cmp(Nat.sub(z, M.below(R, z)), Nat.sub(z, M.below(R, z))), Nat.cmp(MCl.ups(R, Nat.sub(z, M.below(R, z))), z),
        MCl.clear_cmp(R, Nat.sub(z, M.below(R, z)), z, lo, asc_r, mz)),
      cmp_refl(Nat.sub(z, M.below(R, z)))))

# Guarantees: holes strictly decreasing below a row T stay strictly decreasing below T's new row after the clear of increasing rows R, when neither T nor any hole is in R.
# Why it matters: a cleared column keeps the hole order `M.col_ok` and the loss test need.
law lower_ok:
  for holes: +List<Nat>
  for +R: +List<Nat>
  for +T: Nat
  for +lo: Nat
  for +asc_r: {MCl.asc(R, lo) == True{} : Bool}
  for +dj: {MCl.disj(holes, R) == True{} : Bool}
  for +mt: {M.member(T, R) == False{} : Bool}
  for +ok: {M.holes_ok(holes, T) == True{} : Bool}
  {M.holes_ok(M.lower(R, holes), Nat.sub(T, M.below(R, T))) == True{} : Bool}

def lower_ok(holes, R, T, lo, asc_r, dj, mt, ok):
  match holes:
    case Nil{}: {==}
    case Con{+z, +rest}:
      +mz = MCl.not_true(M.member(z, R), MC.and_l(Bool.not(M.member(z, R)), MCl.disj(rest, R), dj))
      +e_lt = Equal.cong(Cmp, Bool, c => Cmp.is_lt(c), Nat.cmp(Nat.sub(z, M.below(R, z)), Nat.sub(T, M.below(R, T))), Nat.cmp(MCl.ups(R, Nat.sub(z, M.below(R, z))), T),
        MCl.clear_cmp(R, Nat.sub(z, M.below(R, z)), T, lo, asc_r, mt))
      %Equal.sym(Bool, Nat.is_lt(Nat.sub(z, M.below(R, z)), Nat.sub(T, M.below(R, T))), Nat.is_lt(MCl.ups(R, Nat.sub(z, M.below(R, z))), T), e_lt) :
        {Bool.and(_, M.holes_ok(M.lower(R, rest), Nat.sub(z, M.below(R, z)))) == True{} : Bool}
      %Equal.sym(Nat, MCl.ups(R, Nat.sub(z, M.below(R, z))), z, ups_back(R, z, lo, asc_r, mz)) :
        {Bool.and(Nat.is_lt(_, T), M.holes_ok(M.lower(R, rest), Nat.sub(z, M.below(R, z)))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_lt(z, T), True{}, MC.and_l(Nat.is_lt(z, T), M.holes_ok(rest, z), ok)) :
        {Bool.and(_, M.holes_ok(M.lower(R, rest), Nat.sub(z, M.below(R, z)))) == True{} : Bool}
      lower_ok(rest, R, z, lo, asc_r, MC.and_r(Bool.not(M.member(z, R)), MCl.disj(rest, R), dj), mz, MC.and_r(Nat.is_lt(z, T), M.holes_ok(rest, z), ok))

def lt_pred(+x: Nat, +H: Nat, lt: {Nat.is_lt(x, H) == True{} : Bool}, ne: {Nat.is_eq(1n+x, H) == False{} : Bool}) ->
  {Nat.is_lt(x, Nat.sub(H, 1n)) == True{} : Bool}:
  match H:
    case 0n:
      Empty.absurd({Nat.is_lt(x, Nat.sub(0n, 1n)) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, Nat.is_lt(x, 0n), True{}, Equal.sym(Bool, Nat.is_lt(x, 0n), False{}, MC.lt_zero(x)), lt)))
    case 1n+ +g:
      %MCl.sub0(g) : {Nat.is_lt(x, _) == True{} : Bool}
      MCl.le_ne_lt(x, g, A.lt_succ_le(x, 1n+g, lt), ne)

def unc_case(+x: Nat, +rest: +List<Nat>, +H: Nat, +lt: {Nat.is_lt(x, H) == True{} : Bool}, +okr: {M.holes_ok(rest, x) == True{} : Bool},
  ih: {ctop(M.uncover(rest, x)) == True{} : Bool},
  c: Either<&2, &2, {Nat.is_eq(1n+x, H) == True{} : Bool}, {Nat.is_eq(1n+x, H) == False{} : Bool}>) ->
  {ctop(Bool.pick(M.Col, Nat.is_eq(1n+x, H), M.uncover(rest, x), M.Col{H, Con{x, rest}})) == True{} : Bool}:
  match c:
    case Inl{e}:
      %Equal.sym(Bool, Nat.is_eq(1n+x, H), True{}, e) : {ctop(Bool.pick(M.Col, _, M.uncover(rest, x), M.Col{H, Con{x, rest}})) == True{} : Bool}
      ih
    case Inr{+e}:
      %Equal.sym(Bool, Nat.is_eq(1n+x, H), False{}, e) : {ctop(Bool.pick(M.Col, _, M.uncover(rest, x), M.Col{H, Con{x, rest}})) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_lt(x, Nat.sub(H, 1n)), True{}, lt_pred(x, H, lt, e)) : {Bool.and(_, M.holes_ok(rest, x)) == True{} : Bool}
      okr

# Guarantees: dropping the tops that rest on holes leaves every hole strictly below the new top, when the holes were strictly decreasing below the old height.
# Why it matters: the cleared column's top cell is filled, which the game's loss test reads (`MLo.wok`).
law unc_ok:
  for L: +List<Nat>
  for +H: Nat
  for +ok: {M.holes_ok(L, H) == True{} : Bool}
  {ctop(M.uncover(L, H)) == True{} : Bool}

def unc_ok(L, H, ok):
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      +okr = MC.and_r(Nat.is_lt(x, H), M.holes_ok(rest, x), ok)
      unc_case(x, rest, H, MC.and_l(Nat.is_lt(x, H), M.holes_ok(rest, x), ok), okr, unc_ok(rest, x, okr), MCl.bcut(Nat.is_eq(1n+x, H)))

def unc_le_case(+x: Nat, +rest: +List<Nat>, +H: Nat, +lt: {Nat.is_lt(x, H) == True{} : Bool},
  ih: {Nat.is_le(chgt(M.uncover(rest, x)), x) == True{} : Bool},
  c: Either<&2, &2, {Nat.is_eq(1n+x, H) == True{} : Bool}, {Nat.is_eq(1n+x, H) == False{} : Bool}>) ->
  {Nat.is_le(chgt(Bool.pick(M.Col, Nat.is_eq(1n+x, H), M.uncover(rest, x), M.Col{H, Con{x, rest}})), H) == True{} : Bool}:
  match c:
    case Inl{e}:
      %Equal.sym(Bool, Nat.is_eq(1n+x, H), True{}, e) : {Nat.is_le(chgt(Bool.pick(M.Col, _, M.uncover(rest, x), M.Col{H, Con{x, rest}})), H) == True{} : Bool}
      A.le_trans(chgt(M.uncover(rest, x)), x, H, ih, MC.lt_le(x, H, lt))
    case Inr{e}:
      %Equal.sym(Bool, Nat.is_eq(1n+x, H), False{}, e) : {Nat.is_le(chgt(Bool.pick(M.Col, _, M.uncover(rest, x), M.Col{H, Con{x, rest}})), H) == True{} : Bool}
      A.le_refl(H)

def unc_le(L: +List<Nat>, +H: Nat, +ok: {M.holes_ok(L, H) == True{} : Bool}) -> {Nat.is_le(chgt(M.uncover(L, H)), H) == True{} : Bool}:
  match L:
    case Nil{}: A.le_refl(H)
    case Con{+x, +rest}:
      +okr = MC.and_r(Nat.is_lt(x, H), M.holes_ok(rest, x), ok)
      unc_le_case(x, rest, H, MC.and_l(Nat.is_lt(x, H), M.holes_ok(rest, x), ok), unc_le(rest, x, okr), MCl.bcut(Nat.is_eq(1n+x, H)))

def wok_of(col: M.Col, ct: {ctop(col) == True{} : Bool}, hb: {Nat.is_le(chgt(col), 32n) == True{} : Bool}) -> {MLo.wok(col) == True{} : Bool}:
  match col:
    case M.Col{+h, +holes}:
      %Equal.sym(Bool, Nat.is_le(h, 32n), True{}, hb) : {Bool.and(_, MC.top_ok(h, holes)) == True{} : Bool}
      MC.top_from_ok(h, holes, ct)

# ===========================================================================
# 1. One cleared column
# ===========================================================================

# Guarantees: clearing increasing rows R (from row 0), all filled in a good column, leaves its holes strictly below its top.
# Why it matters: the cleared column is again a column the model and the loss test read correctly.
law clr_ctop:
  for +R: +List<Nat>
  for +h: Nat
  for +holes: +List<Nat>
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  for +gd: {good(M.Col{h, holes}) == True{} : Bool}
  for +af: {allfil(R, M.Col{h, holes}) == True{} : Bool}
  {ctop(M.clear_col(R, M.count(R), M.Col{h, holes})) == True{} : Bool}

def clr_ctop(R, h, holes, asc_r, gd, af):
  +bl = blw_fil(R, h, holes, af)
  %Equal.sym(Nat, M.count(R), M.below(R, h), MCl.count_below(R, h, bl)) : {ctop(M.uncover(M.lower(R, holes), Nat.sub(h, _))) == True{} : Bool}
  unc_ok(M.lower(R, holes), Nat.sub(h, M.below(R, h)),
    lower_ok(holes, R, h, 0n, asc_r, disj_gen(holes, R, h, holes, allmem_refl(holes), af), MCl.mem_blw(R, h, h, bl, A.le_refl(h)),
      MC.and_r(Nat.is_le(h, 32n), M.holes_ok(holes, h), gd)))

# Guarantees: clearing increasing rows R, all filled in a good column, does not raise its height.
# Why it matters: cleared columns stay within the 32 rows the column words hold.
law clr_height:
  for +R: +List<Nat>
  for +h: Nat
  for +holes: +List<Nat>
  for +gd: {good(M.Col{h, holes}) == True{} : Bool}
  for +af: {allfil(R, M.Col{h, holes}) == True{} : Bool}
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  {Nat.is_le(chgt(M.clear_col(R, M.count(R), M.Col{h, holes})), h) == True{} : Bool}

def clr_height(R, h, holes, gd, af, asc_r):
  +bl = blw_fil(R, h, holes, af)
  %Equal.sym(Nat, M.count(R), M.below(R, h), MCl.count_below(R, h, bl)) : {Nat.is_le(chgt(M.uncover(M.lower(R, holes), Nat.sub(h, _))), h) == True{} : Bool}
  A.le_trans(chgt(M.uncover(M.lower(R, holes), Nat.sub(h, M.below(R, h)))), Nat.sub(h, M.below(R, h)), h,
    unc_le(M.lower(R, holes), Nat.sub(h, M.below(R, h)),
      lower_ok(holes, R, h, 0n, asc_r, disj_gen(holes, R, h, holes, allmem_refl(holes), af), MCl.mem_blw(R, h, h, bl, A.le_refl(h)),
        MC.and_r(Nat.is_le(h, 32n), M.holes_ok(holes, h), gd))),
    A.sub_le(h, M.below(R, h)))

# Guarantees: the game's clear steps on a good column's word, with at most four increasing full rows R filled in it, give the word of the model's cleared column.
# Why it matters: fact 7 of the bridge on the columns a placement actually produces.
law col_word:
  for +R: +List<Nat>
  for col: M.Col
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  for +cnt: {Nat.is_le(M.count(R), 4n) == True{} : Bool}
  for +gd: {good(col) == True{} : Bool}
  for +af: {allfil(R, col) == True{} : Bool}
  {MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(col), U32.is_zero(U32{MC.mw(32n, 0n, R)})) == MC.cu(M.clear_col(R, M.count(R), col)) : U32}

def col_word(R, col, asc_r, cnt, gd, af):
  match col:
    case M.Col{+h, +holes}:
      MCW.model_clear_same(R, h, holes, asc_r, blw_fil(R, h, holes, af), disj_gen(holes, R, h, holes, allmem_refl(holes), af), cnt,
        MC.and_l(Nat.is_le(h, 32n), M.holes_ok(holes, h), gd))

# Guarantees: a good column cleared of increasing rows R filled in it has height at most 32 and a filled top.
# Why it matters: the game's loss test after a clear is the model's (`MLo.model_lost_same`).
law col_wok:
  for +R: +List<Nat>
  for col: M.Col
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  for +gd: {good(col) == True{} : Bool}
  for +af: {allfil(R, col) == True{} : Bool}
  {MLo.wok(M.clear_col(R, M.count(R), col)) == True{} : Bool}

def col_wok(R, col, asc_r, gd, af):
  match col:
    case M.Col{+h, +holes}:
      wok_of(M.clear_col(R, M.count(R), M.Col{h, holes}), clr_ctop(R, h, holes, asc_r, gd, af),
        A.le_trans(chgt(M.clear_col(R, M.count(R), M.Col{h, holes})), h, 32n, clr_height(R, h, holes, gd, af, asc_r),
          MC.and_l(Nat.is_le(h, 32n), M.holes_ok(holes, h), gd)))

def col_blw32(+R: +List<Nat>, col: M.Col, +gd: {good(col) == True{} : Bool}, +af: {allfil(R, col) == True{} : Bool}) -> {MCl.blw(R, 32n) == True{} : Bool}:
  match col:
    case M.Col{+h, +holes}:
      MCW.blw_up(R, h, 32n, blw_fil(R, h, holes, af), MC.and_l(Nat.is_le(h, 32n), M.holes_ok(holes, h), gd))

# ===========================================================================
# 2. The rows the walk reports
# ===========================================================================

def asc_weak(L: +List<Nat>, +lo: Nat, +e: {MCl.asc(L, 1n+lo) == True{} : Bool}) -> {MCl.asc(L, lo) == True{} : Bool}:
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, Nat.is_le(lo, x), True{}, A.le_trans(lo, 1n+lo, x, MCl.le_succ(lo), MC.and_l(Nat.is_le(1n+lo, x), MCl.asc(rest, 1n+x), e))) :
        {Bool.and(_, MCl.asc(rest, 1n+x)) == True{} : Bool}
      MC.and_r(Nat.is_le(1n+lo, x), MCl.asc(rest, 1n+x), e)

def asc_stepf(m: Nat, +r: Nat, +xs: +List<Nat>, +e: {MCl.asc(xs, 1n+r) == True{} : Bool}) -> {MCl.asc(MF.stepf(m, r, xs), r) == True{} : Bool}:
  match m:
    case 0n:
      %Equal.sym(Bool, Nat.is_le(r, r), True{}, A.le_refl(r)) : {Bool.and(_, MCl.asc(xs, 1n+r)) == True{} : Bool}
      e
    case 1n+q: asc_weak(xs, r, e)

# Guarantees: the full rows the walk `M.fill` reports from row r are strictly increasing and at least r, for every cell list, landing row and row list.
# Why it matters: the game clears rows lowest first, and `MCW.model_clear_same` needs them increasing.
law asc_fill:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +r: Nat
  {MCl.asc(MF.fullof(M.fill(cells, y, rows, r)), r) == True{} : Bool}

def asc_fill(cells, y, rows, r):
  match cells y rows:
    case +cs 1n+ +p Nil{}:
      %MF.front_full(10n, M.fill(cs, p, [], 1n+r)) : {MCl.asc(_, r) == True{} : Bool}
      asc_weak(MF.fullof(M.fill(cs, p, [], 1n+r)), r, asc_fill(cs, p, [], 1n+r))
    case +cs 1n+ +p Con{+x, +rest}:
      %MF.front_full(x, M.fill(cs, p, rest, 1n+r)) : {MCl.asc(_, r) == True{} : Bool}
      asc_weak(MF.fullof(M.fill(cs, p, rest, 1n+r)), r, asc_fill(cs, p, rest, 1n+r))
    case Nil{} 0n rest: {==}
    case Con{+c, +more} 0n Nil{}:
      %MF.step_full(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r)) : {MCl.asc(_, r) == True{} : Bool}
      asc_stepf(Nat.sub(10n, c), r, MF.fullof(M.fill(more, 0n, [], 1n+r)), asc_fill(more, 0n, [], 1n+r))
    case Con{+c, +more} 0n Con{+x, +rest}:
      %MF.step_full(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r)) : {MCl.asc(_, r) == True{} : Bool}
      asc_stepf(Nat.sub(x, c), r, MF.fullof(M.fill(more, 0n, rest, 1n+r)), asc_fill(more, 0n, rest, 1n+r))

def cnt_stepf(m: Nat, r: Nat, +xs: +List<Nat>, +k: Nat, e: {Nat.is_le(M.count(xs), k) == True{} : Bool}) ->
  {Nat.is_le(M.count(MF.stepf(m, r, xs)), 1n+k) == True{} : Bool}:
  match m:
    case 0n: e
    case 1n+q: A.le_step(M.count(xs), k, e)

# Guarantees: the walk `M.fill` reports at most as many full rows as the cell list has rows.
# Why it matters: a piece fills at most four rows, the fuel of the game's clear.
law cnt_fill:
  for cells: +List<Nat>
  for y: Nat
  for rows: +List<Nat>
  for +r: Nat
  {Nat.is_le(M.count(MF.fullof(M.fill(cells, y, rows, r))), M.count(cells)) == True{} : Bool}

def cnt_fill(cells, y, rows, r):
  match cells y rows:
    case +cs 1n+ +p Nil{}:
      %MF.front_full(10n, M.fill(cs, p, [], 1n+r)) : {Nat.is_le(M.count(_), M.count(cs)) == True{} : Bool}
      cnt_fill(cs, p, [], 1n+r)
    case +cs 1n+ +p Con{+x, +rest}:
      %MF.front_full(x, M.fill(cs, p, rest, 1n+r)) : {Nat.is_le(M.count(_), M.count(cs)) == True{} : Bool}
      cnt_fill(cs, p, rest, 1n+r)
    case Nil{} 0n rest: {==}
    case Con{+c, +more} 0n Nil{}:
      %MF.step_full(Nat.sub(10n, c), r, M.fill(more, 0n, [], 1n+r)) : {Nat.is_le(M.count(_), 1n+M.count(more)) == True{} : Bool}
      cnt_stepf(Nat.sub(10n, c), r, MF.fullof(M.fill(more, 0n, [], 1n+r)), M.count(more), cnt_fill(more, 0n, [], 1n+r))
    case Con{+c, +more} 0n Con{+x, +rest}:
      %MF.step_full(Nat.sub(x, c), r, M.fill(more, 0n, rest, 1n+r)) : {Nat.is_le(M.count(_), 1n+M.count(more)) == True{} : Bool}
      cnt_stepf(Nat.sub(x, c), r, MF.fullof(M.fill(more, 0n, rest, 1n+r)), M.count(more), cnt_fill(more, 0n, rest, 1n+r))

# ===========================================================================
# 3. From the board to its columns
# ===========================================================================

def full_col(k: Nat, +r: Nat, board: M.Board, fe: {M.full(r, board) == True{} : Bool}) -> {M.filled(r, colat(k, board)) == True{} : Bool}:
  match k board:
    case 0n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)
    case 1n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe))
    case 2n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)))
    case 3n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe))))
    case 4n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))), MC.and_r(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)))))
    case 5n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))), MC.and_r(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))), MC.and_r(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe))))))
    case 6n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))), MC.and_r(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))), MC.and_r(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))), MC.and_r(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)))))))
    case 7n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)), MC.and_r(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))), MC.and_r(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))), MC.and_r(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))), MC.and_r(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe))))))))
    case 8n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, i), M.filled(r, j), MC.and_r(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)), MC.and_r(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))), MC.and_r(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))), MC.and_r(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))), MC.and_r(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)))))))))
    case 9n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_r(M.filled(r, i), M.filled(r, j), MC.and_r(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)), MC.and_r(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))), MC.and_r(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))), MC.and_r(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))), MC.and_r(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))), MC.and_r(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))), MC.and_r(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j)))))))), MC.and_r(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)))))))))
    case 10n+u M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(M.filled(r, a), Bool.and(M.filled(r, b), Bool.and(M.filled(r, c), Bool.and(M.filled(r, d), Bool.and(M.filled(r, e), Bool.and(M.filled(r, f), Bool.and(M.filled(r, g), Bool.and(M.filled(r, h), Bool.and(M.filled(r, i), M.filled(r, j))))))))), fe)

# Guarantees: rows full on a board are filled in each of its columns.
# Why it matters: the full rows of a placement satisfy the per-column clear facts.
law allfil_k:
  for +k: Nat
  for L: +List<Nat>
  for +board: M.Board
  for +af: {allfull(L, board) == True{} : Bool}
  {allfil(L, colat(k, board)) == True{} : Bool}

def allfil_k(k, L, board, af):
  match L:
    case Nil{}: {==}
    case Con{+x, +rest}:
      %Equal.sym(Bool, M.filled(x, colat(k, board)), True{}, full_col(k, x, board, MC.and_l(M.full(x, board), allfull(rest, board), af))) :
        {Bool.and(_, allfil(rest, colat(k, board))) == True{} : Bool}
      allfil_k(k, rest, board, MC.and_r(M.full(x, board), allfull(rest, board), af))

def goodk(k: Nat, board: M.Board, fe: {good10(board) == True{} : Bool}) -> {good(colat(k, board)) == True{} : Bool}:
  match k board:
    case 0n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)
    case 1n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe))
    case 2n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)))
    case 3n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe))))
    case 4n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))), MC.and_r(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)))))
    case 5n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))), MC.and_r(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))), MC.and_r(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe))))))
    case 6n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(g), Bool.and(good(h), Bool.and(good(i), good(j))), MC.and_r(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))), MC.and_r(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))), MC.and_r(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)))))))
    case 7n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(h), Bool.and(good(i), good(j)), MC.and_r(good(g), Bool.and(good(h), Bool.and(good(i), good(j))), MC.and_r(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))), MC.and_r(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))), MC.and_r(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe))))))))
    case 8n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(i), good(j), MC.and_r(good(h), Bool.and(good(i), good(j)), MC.and_r(good(g), Bool.and(good(h), Bool.and(good(i), good(j))), MC.and_r(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))), MC.and_r(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))), MC.and_r(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)))))))))
    case 9n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_r(good(i), good(j), MC.and_r(good(h), Bool.and(good(i), good(j)), MC.and_r(good(g), Bool.and(good(h), Bool.and(good(i), good(j))), MC.and_r(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))), MC.and_r(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))), MC.and_r(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))), MC.and_r(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))), MC.and_r(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j)))))))), MC.and_r(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)))))))))
    case 10n+u M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(good(a), Bool.and(good(b), Bool.and(good(c), Bool.and(good(d), Bool.and(good(e), Bool.and(good(f), Bool.and(good(g), Bool.and(good(h), Bool.and(good(i), good(j))))))))), fe)
