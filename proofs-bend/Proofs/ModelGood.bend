import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelClear.bend as MCl
import ./ModelWindow.bend as MW
import ./ModelRows.bend as MR
import ./ModelFill.bend as MF
import ./ModelFull.bend as MFu
import ./ModelLoss.bend as MLo
import ./ModelTopOut.bend as MT
import ./ModelShapes.bend as MS
import ./ModelBridge.bend as MB
import ./ModelWetCol.bend as MWC
import ./ModelWet.bend as MWt
import ./ModelGoodRows.bend as MGR
import ./ModelGoodPlace.bend as MGP

# The invariant a model replay keeps (B: Proofs/ModelReplay.bend).
#
# `M.normal` alone is not kept by `M.play`: a stray row-list entry above
# row 23 is never checked and can surface after a clear
# (Examples/ModelNormalGap.bend). `good` adds that the row list has at
# most 24 entries, and then every move keeps it (`model_play_good`):
#
#   good(board)  =  M.normal(board)  and  count(rows) <= 24
#
#   row list      the walk lists the kept rows, each the old entry less the
#                 piece's cells (MGR.fill_rows); the placed board has those
#                 empties (MGP.emp_placed); the clear moves row ups(R, i)
#                 to row i (MCl.clear_bit), so the list matches the board
#   no full row   every list entry stays positive (MGR.nzl_fill)
#   length        entries + full rows = max(old length, piece top) <= 24
#                 (MGR.fill_count)
#   columns       holes stay below a filled top (MWC.clr_ctop, MGP.wok_placed)
#                 and the loss test bounds every height by 20
#
# Every fact about the old board holds at every row, not only the 24 that
# `M.normal` reads, because its heights are at most 20 (`exact_b0`,
# `full_b0`). The column chains and the per-shape cases are written out by
# the ignored generator artifacts/w1/replay/gen/gen_good.py in the worker-1
# worktree.

# A board the replay may stand on: normal, with at most 24 listed rows.
def good(+board: M.Board) -> Bool:
  Bool.and(M.normal(board), Nat.is_le(M.count(M.rows_of(board)), 24n))

# A move outcome keeps the invariant: True unless it is a played board that is not good.
def kept(out: M.Out) -> Bool:
  match out:
    case M.MOk{board, lines}: good(board)
    case _: True{}

# ---------------------------------------------------------------------------
# The board before the move, at every row.

def nrm_of(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}:
  MC.and_l(M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.is_le(M.count(rows), 24n), gd)

def cnt_of(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {Nat.is_le(M.count(rows), 24n) == True{} : Bool}:
  MC.and_r(M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.is_le(M.count(rows), 24n), gd)

def low_col(+col: M.Col, ok: {M.col_ok(col) == True{} : Bool}, +t: Nat, ge: {Nat.is_le(20n, t) == True{} : Bool}) ->
  {M.filled(t, col) == False{} : Bool}:
  match col:
    case M.Col{+h, +holes}:
      MC.filled_low(h, t, holes, A.le_trans(h, 20n, t, MC.and_l(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), ok), ge))

def full_hi(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +t: Nat, +ge: {Nat.is_le(20n, t) == True{} : Bool}) -> {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}:
  %Equal.sym(Bool, M.filled(t, a), False{}, low_col(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Bool.and(_, Bool.and(M.filled(t, b), Bool.and(M.filled(t, c), Bool.and(M.filled(t, d), Bool.and(M.filled(t, e), Bool.and(M.filled(t, f), Bool.and(M.filled(t, g), Bool.and(M.filled(t, h), Bool.and(M.filled(t, i), M.filled(t, j)))))))))) == False{} : Bool}
  {==}

def full_case(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +t: Nat, cut: Either<&2, &2, {Nat.is_lt(t, 20n) == True{} : Bool}, {Nat.is_lt(t, 20n) == False{} : Bool}>) ->
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}:
  match cut:
    case Inl{lt}: MF.no_full_lt(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, t, MFu.norm_nf(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), lt)
    case Inr{ge}: full_hi(a, b, c, d, e, f, g, h, i, j, rows, gd, t, MFu.not_lt_le(t, 20n, ge))

# Guarantees: a good board has no full row at any row.
# Why it matters: `M.normal` checks rows 0..19; above them every column is empty.
law full_b0:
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
  for +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  for +t: Nat
  {M.full(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}

def full_b0(a, b, c, d, e, f, g, h, i, j, rows, gd, t):
  full_case(a, b, c, d, e, f, g, h, i, j, rows, gd, t, MCl.bcut(Nat.is_lt(t, 20n)))

def emp_hi(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +t: Nat, +ge: {Nat.is_le(20n, t) == True{} : Bool}) -> {M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == 10n : Nat}:
  %Equal.sym(Bool, M.filled(t, a), False{}, low_col(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, b), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, c), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, d), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, e), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, f), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, g), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, b), False{}, low_col(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, c), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, d), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, e), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, f), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, g), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, c), False{}, low_col(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, d), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, e), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, f), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, g), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, d), False{}, low_col(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, e), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, f), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, g), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, e), False{}, low_col(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, f), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, g), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, f), False{}, low_col(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, g), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, g), False{}, low_col(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, h), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, h), False{}, low_col(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, i), 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, i), False{}, low_col(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Bool.pick(Nat, M.filled(t, j), 0n, 1n)))))))))) == 10n : Nat}
  %Equal.sym(Bool, M.filled(t, j), False{}, low_col(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), t, ge)) : {Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Nat.add(Bool.pick(Nat, False{}, 0n, 1n), Bool.pick(Nat, _, 0n, 1n)))))))))) == 10n : Nat}
  {==}

def rowat_past(rows: +List<Nat>, +t: Nat, le: {Nat.is_le(M.count(rows), t) == True{} : Bool}) -> {MF.rowat(rows, t) == 10n : Nat}:
  match rows t:
    case Nil{} _: {==}
    case Con{x, rest} 0n: Empty.absurd({MF.rowat(Con{x, rest}, 0n) == 10n : Nat}, A.false_true(le))
    case Con{x, rest} 1n+ +u: rowat_past(rest, u, le)

def exact_case(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +t: Nat, cut: Either<&2, &2, {Nat.is_lt(t, 24n) == True{} : Bool}, {Nat.is_lt(t, 24n) == False{} : Bool}>) ->
  {MF.rowat(rows, t) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}:
  match cut:
    case Inl{lt}:
      %A.add_zero(t) : {MF.rowat(rows, t) == M.empties(_, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}
      MF.rows_at(24n, rows, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n, t, MFu.norm_rows(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), lt)
    case Inr{ge}:
      +le = MFu.not_lt_le(t, 24n, ge)
      Equal.trans(Nat, MF.rowat(rows, t), 10n, M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}),
        rowat_past(rows, t, A.le_trans(M.count(rows), 24n, t, cnt_of(a, b, c, d, e, f, g, h, i, j, rows, gd), le)),
        Equal.sym(Nat, M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), 10n, emp_hi(a, b, c, d, e, f, g, h, i, j, rows, gd, t, A.le_trans(20n, 24n, t, {==}, le))))

# Guarantees: the row list of a good board lists the empties of every row, 10 past its end.
# Why it matters: the row walk of a move may read rows up to 27, which `M.normal` does not check.
law exact_b0:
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
  for +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  for +t: Nat
  {MF.rowat(rows, t) == M.empties(t, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Nat}

def exact_b0(a, b, c, d, e, f, g, h, i, j, rows, gd, t):
  exact_case(a, b, c, d, e, f, g, h, i, j, rows, gd, t, MCl.bcut(Nat.is_lt(t, 24n)))

def pos_of(+x: Nat, e: {Nat.is_le(x, 0n) == False{} : Bool}) -> {MGR.pos(x) == True{} : Bool}:
  match x:
    case 0n: Empty.absurd({MGR.pos(0n) == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, e)))
    case 1n+p: {==}

def le0_b0(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +r: Nat, +x: Nat, ex: {M.empties(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == x : Nat}) -> {Nat.is_le(x, 0n) == False{} : Bool}:
  %ex : {Nat.is_le(_, 0n) == False{} : Bool}
  Equal.trans(Bool, Nat.is_le(M.empties(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), 0n), M.full(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), False{},
    Equal.sym(Bool, M.full(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Nat.is_le(M.empties(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), 0n), MR.full_empties(a, b, c, d, e, f, g, h, i, j, rows, r)), full_b0(a, b, c, d, e, f, g, h, i, j, rows, gd, r))

def nz_go(n: Nat, Lr: +List<Nat>, +r: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool},
  +ok: {M.rows_ok(n, Lr, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, r) == True{} : Bool}, cnt: {Nat.is_le(M.count(Lr), n) == True{} : Bool}) -> {MGR.nzl(Lr) == True{} : Bool}:
  match n Lr:
    case _ Nil{}: {==}
    case 0n Con{x, rest}: Empty.absurd({MGR.nzl(Con{x, rest}) == True{} : Bool}, A.false_true(cnt))
    case 1n+ +p Con{+x, +rest}:
      +ex = MC.nat_eq(M.empties(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), x, MC.and_l(Nat.is_eq(M.empties(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), x), M.rows_ok(p, rest, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 1n+r), ok))
      MGR.and_tt(MGR.pos(x), MGR.nzl(rest), pos_of(x, le0_b0(a, b, c, d, e, f, g, h, i, j, rows, gd, r, x, ex)),
        nz_go(p, rest, 1n+r, a, b, c, d, e, f, g, h, i, j, rows, gd, MC.and_r(Nat.is_eq(M.empties(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), x), M.rows_ok(p, rest, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, 1n+r), ok), cnt))

def nzl_b0(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {MGR.nzl(rows) == True{} : Bool}:
  nz_go(24n, rows, 0n, a, b, c, d, e, f, g, h, i, j, rows, gd, MFu.norm_rows(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), cnt_of(a, b, c, d, e, f, g, h, i, j, rows, gd))

# ---------------------------------------------------------------------------
# The placed board and the walk.

def ok_of(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}) -> {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}:
  MB.read_wok(col, a, b, c, d, e, f, g, h, i, j, rows, MFu.norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)))

def ny_of(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}) -> {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == True{} : Bool}:
  MB.need_all(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, width, tall, cells)

def y20_of(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}) -> {Nat.is_le(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), 20n) == True{} : Bool}:
  MB.base_le20(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, width, tall, cells, ok_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft))

def pcw_cells(+piece: G.Piece, +rotation: G.Rotation, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>,
  es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +y: Nat, +u: Nat) ->
  {MR.pcw(P, Q, R, S, y, u) == MF.pcf(cells, y, u) : Nat}:
  %es : {MR.pcw(MS.sP(_), MS.sQ(_), MS.sR(_), MS.sS(_), y, u) == MF.pcf(MS.scells(_), y, u) : Nat}
  MS.cells_same(piece, rotation, y, u)

def sub_of_add(+a0: Nat, +c0: Nat, -e0: Nat, h: {Nat.add(a0, c0) == e0 : Nat}) -> {Nat.sub(e0, c0) == a0 : Nat}:
  %h : {Nat.sub(_, c0) == a0 : Nat}
  A.subtract_added(a0, c0)

# Guarantees: every row of the placed board, at any height, has the old listed empties less the piece's cells there.
# Why it matters: the walk's list entries are exactly the placed board's rows.
law vp:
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
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}
  for +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  for +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}
  for +u: Nat
  {MGR.vrow(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, u) == M.empties(u, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) : Nat}

def vp(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, u):
  %Equal.sym(Nat, MF.rowat(rows, u), M.empties(u, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), exact_b0(a, b, c, d, e, f, g, h, i, j, rows, gd, u)) : {Nat.sub(_, MF.pcf(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), u)) == M.empties(u, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) : Nat}
  %pcw_cells(piece, rotation, P, Q, R, S, width, tall, cells, es, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), u) : {Nat.sub(M.empties(u, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _) == M.empties(u, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) : Nat}
  sub_of_add(M.empties(u, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MR.pcw(P, Q, R, S, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), u), M.empties(u, M.Board{a, b, c, d, e, f, g, h, i, j, rows}),
    MGP.emp_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), u, ok_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), ny_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), ft))

def fr_at(+cells: +List<Nat>, +y: Nat, +rows: +List<Nat>, +found: M.Fill, eqf: {M.fill(cells, y, rows, 0n) == found : M.Fill}, +t: Nat) ->
  {MF.rowat(MGR.rowsof(found), t) == MGR.vrow(cells, y, rows, MCl.ups(MF.fullof(found), t)) : Nat}:
  %eqf : {MF.rowat(MGR.rowsof(_), t) == MGR.vrow(cells, y, rows, MCl.ups(MF.fullof(_), t)) : Nat}
  MGR.fill_rows(cells, y, rows, 0n, t)

def asc_at(+cells: +List<Nat>, +y: Nat, +rows: +List<Nat>, +found: M.Fill, eqf: {M.fill(cells, y, rows, 0n) == found : M.Fill}) ->
  {MCl.asc(MF.fullof(found), 0n) == True{} : Bool}:
  %eqf : {MCl.asc(MF.fullof(_), 0n) == True{} : Bool}
  MWC.asc_fill(cells, y, rows, 0n)

def nz_at2(+cells: +List<Nat>, +y: Nat, +rows: +List<Nat>, +found: M.Fill, eqf: {M.fill(cells, y, rows, 0n) == found : M.Fill},
  nz: {MGR.nzl(rows) == True{} : Bool}) -> {MGR.nzl(MGR.rowsof(found)) == True{} : Bool}:
  %eqf : {MGR.nzl(MGR.rowsof(_)) == True{} : Bool}
  MGR.nzl_fill(cells, y, rows, 0n, nz)

def cnt_at(+cells: +List<Nat>, +y: Nat, +rows: +List<Nat>, +found: M.Fill, eqf: {M.fill(cells, y, rows, 0n) == found : M.Fill}) ->
  {Nat.add(M.count(MGR.rowsof(found)), M.count(MF.fullof(found))) == Nat.max(M.count(rows), Nat.add(y, M.count(cells))) : Nat}:
  %eqf : {Nat.add(M.count(MGR.rowsof(_)), M.count(MF.fullof(_))) == Nat.max(M.count(rows), Nat.add(y, M.count(cells))) : Nat}
  MGR.fill_count(cells, y, rows, 0n)

def le_eq(-x: Nat, -m: Nat, +k: Nat, e: {x == m : Nat}, l: {Nat.is_le(m, k) == True{} : Bool}) -> {Nat.is_le(x, k) == True{} : Bool}:
  %Equal.sym(Nat, x, m, e) : {Nat.is_le(_, k) == True{} : Bool}
  l

def vp_at(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +placed: M.Board, eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == placed : M.Board}, +u: Nat) ->
  {MGR.vrow(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, u) == M.empties(u, placed) : Nat}:
  %eqp : {MGR.vrow(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, u) == M.empties(u, _) : Nat}
  vp(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, u)

def af_at(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +found: M.Fill, +placed: M.Board, eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == found : M.Fill}, eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == placed : M.Board}) ->
  {MWC.allfull(MF.fullof(found), placed) == True{} : Bool}:
  %eqf : {MWC.allfull(MF.fullof(_), placed) == True{} : Bool}
  %eqp : {MWC.allfull(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n)), _) == True{} : Bool}
  MWt.full_mem(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n)), col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), piece, rotation, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd), ok_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), ny_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), ft, es, y20_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), MWC.allmem_refl(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n))))

def gd10_at(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +placed: M.Board, eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == placed : M.Board}) -> {MWC.good10(placed) == True{} : Bool}:
  %eqp : {MWC.good10(_) == True{} : Bool}
  MWt.good_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd), ny_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), y20_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), MT.pk_from(piece, rotation, P, Q, R, S, width, tall, cells, es))

def wk10_at(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +placed: M.Board, eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == placed : M.Board}) -> {MGP.wok10(placed) == True{} : Bool}:
  %eqp : {MGP.wok10(_) == True{} : Bool}
  MGP.wok_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd), ny_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), y20_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), MT.pk_from(piece, rotation, P, Q, R, S, width, tall, cells, es))

def lost_at(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +placed: M.Board, eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == placed : M.Board}) ->
  {Fast.is_lost(MW.cub(placed)) == Nat.is_lt(20n, Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) : Bool}:
  %eqp : {Fast.is_lost(MW.cub(_)) == Nat.is_lt(20n, Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) : Bool}
  MT.lost_placed(piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), ok_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), ny_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), MFu.norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nrm_of(a, b, c, d, e, f, g, h, i, j, rows, gd)), y20_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), ft, es)

def cnt2(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +found: M.Fill, eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == found : M.Fill}) -> {Nat.is_le(M.count(MGR.rowsof(found)), 24n) == True{} : Bool}:
  A.le_trans(M.count(MGR.rowsof(found)), Nat.add(M.count(MGR.rowsof(found)), M.count(MF.fullof(found))), 24n,
    MGR.le_add_r(M.count(MGR.rowsof(found)), M.count(MF.fullof(found))),
    le_eq(Nat.add(M.count(MGR.rowsof(found)), M.count(MF.fullof(found))), Nat.max(M.count(rows), Nat.add(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.count(cells))), 24n,
      cnt_at(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, found, eqf),
      MW.max_le(M.count(rows), Nat.add(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.count(cells)), 24n, cnt_of(a, b, c, d, e, f, g, h, i, j, rows, gd),
        A.add_bounds(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), 20n, M.count(cells), 4n, y20_of(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft), MFu.c4_from(piece, rotation, P, Q, R, S, width, tall, cells, es)))))

# ---------------------------------------------------------------------------
# Columns and rows of the board after the move.

def lt_of(+x: Nat, +g: Nat, lt1: {Nat.is_lt(x, 1n+g) == True{} : Bool}, ne: {Nat.is_eq(g, x) == False{} : Bool}) -> {Nat.is_lt(x, g) == True{} : Bool}:
  match x g:
    case 0n 0n: Empty.absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))
    case 0n 1n+k: {==}
    case 1n+ +p 0n:
      Empty.absurd({Nat.is_lt(1n+p, 0n) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, Nat.is_lt(p, 0n), True{}, Equal.sym(Bool, Nat.is_lt(p, 0n), False{}, MGR.lt_zero(p)), lt1)))
    case 1n+ +p 1n+ +k: lt_of(p, k, lt1, ne)

def hok_top(holes: +List<Nat>, +g: Nat, +ok: {M.holes_ok(holes, 1n+g) == True{} : Bool}, +nm: {M.member(g, holes) == False{} : Bool}) ->
  {M.holes_ok(holes, g) == True{} : Bool}:
  match holes:
    case Nil{}: {==}
    case Con{+x, +rest}:
      MGR.and_tt(Nat.is_lt(x, g), M.holes_ok(rest, x),
        lt_of(x, g, MC.and_l(Nat.is_lt(x, 1n+g), M.holes_ok(rest, x), ok), MCl.or_l(Nat.is_eq(g, x), M.member(g, rest), nm)),
        MC.and_r(Nat.is_lt(x, 1n+g), M.holes_ok(rest, x), ok))

def top_case(+h: Nat, +holes: +List<Nat>, ok: {M.holes_ok(holes, h) == True{} : Bool}, tp: {MC.top_ok(h, holes) == True{} : Bool}) ->
  {M.holes_ok(holes, Nat.sub(h, 1n)) == True{} : Bool}:
  match h:
    case 0n: ok
    case 1n+ +g:
      %Equal.sym(Nat, Nat.sub(g, 0n), g, A.sub_zero(g)) : {M.holes_ok(holes, _) == True{} : Bool}
      hok_top(holes, g, ok, MCl.not_true(M.member(g, holes), tp))

# A good column whose top cell is filled has its holes below its top.
def ctop_of(+col: M.Col, gd: {MWC.good(col) == True{} : Bool}, wk: {MLo.wok(col) == True{} : Bool}) -> {MWC.ctop(col) == True{} : Bool}:
  match col:
    case M.Col{+h, +holes}:
      top_case(h, holes, MC.and_r(Nat.is_le(h, 32n), M.holes_ok(holes, h), gd), MC.and_r(Nat.is_le(h, 32n), MC.top_ok(h, holes), wk))

def ctop_clr(+R: +List<Nat>, +col: M.Col, +asc_r: {MCl.asc(R, 0n) == True{} : Bool}, +gd: {MWC.good(col) == True{} : Bool},
  +af: {MWC.allfil(R, col) == True{} : Bool}) -> {MWC.ctop(M.clear_col(R, M.count(R), col)) == True{} : Bool}:
  match col:
    case M.Col{+h, +holes}: MWC.clr_ctop(R, h, holes, asc_r, gd, af)

def col_ok_of(+col: M.Col, ct: {MWC.ctop(col) == True{} : Bool}, hi: {M.high(col) == False{} : Bool}) -> {M.col_ok(col) == True{} : Bool}:
  match col:
    case M.Col{+h, +holes}: MGR.and_tt(Nat.is_le(h, 20n), M.holes_ok(holes, Nat.sub(h, 1n)), MFu.not_lt_le(20n, h, hi), ct)

def cbit(+R: +List<Nat>, +col: M.Col, +t: Nat, +asc_r: {MCl.asc(R, 0n) == True{} : Bool}, +af: {MWC.allfil(R, col) == True{} : Bool}) ->
  {M.filled(t, M.clear_col(R, M.count(R), col)) == M.filled(MCl.ups(R, t), col) : Bool}:
  match col:
    case M.Col{+h, +holes}:
      MCl.clear_bit(R, h, holes, t, 0n, asc_r, MWC.blw_fil(R, h, holes, af), MWC.disj_gen(holes, R, h, holes, MWC.allmem_refl(holes), af))

def fin_kept(lost: Bool, +board: M.Board, k: Nat, h: {lost == False{} : Bool} -> {good(board) == True{} : Bool}) ->
  {kept(M.finish(lost, board, k)) == True{} : Bool}:
  match lost:
    case True{}: {==}
    case False{}: h({==})

def rowat_dropn0(+r: Nat, +rows2: +List<Nat>) -> {MF.rowat(MGR.dropn(r, rows2), 0n) == MF.rowat(rows2, r) : Nat}:
  %A.add_zero(r) : {MF.rowat(MGR.dropn(r, rows2), 0n) == MF.rowat(rows2, _) : Nat}
  MGR.rowat_dropn(r, rows2, 0n)

def cols_ok10(+C0: M.Col, +C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +rows2: +List<Nat>,
  ct0: {MWC.ctop(C0) == True{} : Bool}, ct1: {MWC.ctop(C1) == True{} : Bool}, ct2: {MWC.ctop(C2) == True{} : Bool}, ct3: {MWC.ctop(C3) == True{} : Bool}, ct4: {MWC.ctop(C4) == True{} : Bool}, ct5: {MWC.ctop(C5) == True{} : Bool}, ct6: {MWC.ctop(C6) == True{} : Bool}, ct7: {MWC.ctop(C7) == True{} : Bool}, ct8: {MWC.ctop(C8) == True{} : Bool}, ct9: {MWC.ctop(C9) == True{} : Bool},
  +nl: {M.is_lost(M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}) == False{} : Bool}) -> {Bool.and(M.col_ok(C0), Bool.and(M.col_ok(C1), Bool.and(M.col_ok(C2), Bool.and(M.col_ok(C3), Bool.and(M.col_ok(C4), Bool.and(M.col_ok(C5), Bool.and(M.col_ok(C6), Bool.and(M.col_ok(C7), Bool.and(M.col_ok(C8), M.col_ok(C9)))))))))) == True{} : Bool}:
  +hi0 = MCl.or_l(M.high(C0), Bool.or(M.high(C1), Bool.or(M.high(C2), Bool.or(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))))))))), nl)
  +n1 = MCl.or_r(M.high(C0), Bool.or(M.high(C1), Bool.or(M.high(C2), Bool.or(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))))))))), nl)
  +hi1 = MCl.or_l(M.high(C1), Bool.or(M.high(C2), Bool.or(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9)))))))), n1)
  +n2 = MCl.or_r(M.high(C1), Bool.or(M.high(C2), Bool.or(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9)))))))), n1)
  +hi2 = MCl.or_l(M.high(C2), Bool.or(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))))))), n2)
  +n3 = MCl.or_r(M.high(C2), Bool.or(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))))))), n2)
  +hi3 = MCl.or_l(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9)))))), n3)
  +n4 = MCl.or_r(M.high(C3), Bool.or(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9)))))), n3)
  +hi4 = MCl.or_l(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))))), n4)
  +n5 = MCl.or_r(M.high(C4), Bool.or(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))))), n4)
  +hi5 = MCl.or_l(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9)))), n5)
  +n6 = MCl.or_r(M.high(C5), Bool.or(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9)))), n5)
  +hi6 = MCl.or_l(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))), n6)
  +n7 = MCl.or_r(M.high(C6), Bool.or(M.high(C7), Bool.or(M.high(C8), M.high(C9))), n6)
  +hi7 = MCl.or_l(M.high(C7), Bool.or(M.high(C8), M.high(C9)), n7)
  +n8 = MCl.or_r(M.high(C7), Bool.or(M.high(C8), M.high(C9)), n7)
  +hi8 = MCl.or_l(M.high(C8), M.high(C9), n8)
  +n9 = MCl.or_r(M.high(C8), M.high(C9), n8)
  +hi9 = n9
  MWt.tt10(M.col_ok(C0), M.col_ok(C1), M.col_ok(C2), M.col_ok(C3), M.col_ok(C4), M.col_ok(C5), M.col_ok(C6), M.col_ok(C7), M.col_ok(C8), M.col_ok(C9),
    col_ok_of(C0, ct0, hi0), col_ok_of(C1, ct1, hi1), col_ok_of(C2, ct2, hi2), col_ok_of(C3, ct3, hi3), col_ok_of(C4, ct4, hi4), col_ok_of(C5, ct5, hi5), col_ok_of(C6, ct6, hi6), col_ok_of(C7, ct7, hi7), col_ok_of(C8, ct8, hi8), col_ok_of(C9, ct9, hi9))

def good_parts(+C0: M.Col, +C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +rows2: +List<Nat>, co: {Bool.and(M.col_ok(C0), Bool.and(M.col_ok(C1), Bool.and(M.col_ok(C2), Bool.and(M.col_ok(C3), Bool.and(M.col_ok(C4), Bool.and(M.col_ok(C5), Bool.and(M.col_ok(C6), Bool.and(M.col_ok(C7), Bool.and(M.col_ok(C8), M.col_ok(C9)))))))))) == True{} : Bool},
  nf: {M.no_full(M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}, 20n) == True{} : Bool}, ro: {M.rows_ok(24n, rows2, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}, 0n) == True{} : Bool},
  cn: {Nat.is_le(M.count(rows2), 24n) == True{} : Bool}) -> {good(M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}) == True{} : Bool}:
  MGR.and_tt(M.normal(M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}), Nat.is_le(M.count(rows2), 24n),
    MGR.and_tt(Bool.and(M.col_ok(C0), Bool.and(M.col_ok(C1), Bool.and(M.col_ok(C2), Bool.and(M.col_ok(C3), Bool.and(M.col_ok(C4), Bool.and(M.col_ok(C5), Bool.and(M.col_ok(C6), Bool.and(M.col_ok(C7), Bool.and(M.col_ok(C8), M.col_ok(C9)))))))))), Bool.and(M.no_full(M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}, 20n), M.rows_ok(24n, rows2, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}, 0n)), co,
      MGR.and_tt(M.no_full(M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}, 20n), M.rows_ok(24n, rows2, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}, 0n), nf, ro)), cn)

def le0_from(+C0: M.Col, +C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +rows2: +List<Nat>, +p: Nat, ex: {MF.rowat(rows2, p) == M.empties(p, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}) : Nat}, nz: {MGR.nzl(rows2) == True{} : Bool}) ->
  {Nat.is_le(M.empties(p, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}), 0n) == False{} : Bool}:
  %ex : {Nat.is_le(_, 0n) == False{} : Bool}
  MGR.nz_at(rows2, p, nz)

def full_false_of(+C0: M.Col, +C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +rows2: +List<Nat>, +p: Nat, ex: {MF.rowat(rows2, p) == M.empties(p, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}) : Nat}, nz: {MGR.nzl(rows2) == True{} : Bool}) ->
  {M.full(p, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}) == False{} : Bool}:
  Equal.trans(Bool, M.full(p, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}), Nat.is_le(M.empties(p, M.Board{C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2}), 0n), False{}, MR.full_empties(C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2, p), le0_from(C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, rows2, p, ex, nz))

# Guarantees: on a board whose columns all hold the increasing rows R, row t after the clear has the empties of old row ups(R, t).
# Why it matters: the cleared board's rows are the kept rows of the placed board, in order.
law emp_clear:
  for +R: +List<Nat>
  for +A: M.Col
  for +B: M.Col
  for +C: M.Col
  for +D: M.Col
  for +E: M.Col
  for +F: M.Col
  for +G: M.Col
  for +H: M.Col
  for +I: M.Col
  for +J: M.Col
  for +prow: +List<Nat>
  for +rows2: +List<Nat>
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  for +af: {MWC.allfull(R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == True{} : Bool}
  for +t: Nat
  {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == M.empties(t, M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}) : Nat}

def emp_clear(R, A, B, C, D, E, F, G, H, I, J, prow, rows2, asc_r, af, t):
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), A)), M.filled(MCl.ups(R, t), A), cbit(R, A, t, asc_r, MWC.allfil_k(0n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), B)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), C)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), D)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), E)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), F)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), G)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), B)), M.filled(MCl.ups(R, t), B), cbit(R, B, t, asc_r, MWC.allfil_k(1n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), C)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), D)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), E)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), F)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), G)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), C)), M.filled(MCl.ups(R, t), C), cbit(R, C, t, asc_r, MWC.allfil_k(2n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), D)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), E)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), F)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), G)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), D)), M.filled(MCl.ups(R, t), D), cbit(R, D, t, asc_r, MWC.allfil_k(3n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), E)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), F)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), G)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), E)), M.filled(MCl.ups(R, t), E), cbit(R, E, t, asc_r, MWC.allfil_k(4n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), D), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), F)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), G)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), F)), M.filled(MCl.ups(R, t), F), cbit(R, F, t, asc_r, MWC.allfil_k(5n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), D), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), E), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), G)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), G)), M.filled(MCl.ups(R, t), G), cbit(R, G, t, asc_r, MWC.allfil_k(6n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), D), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), E), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), F), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), H)), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), H)), M.filled(MCl.ups(R, t), H), cbit(R, H, t, asc_r, MWC.allfil_k(7n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), D), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), E), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), F), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), G), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), I)), 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), I)), M.filled(MCl.ups(R, t), I), cbit(R, I, t, asc_r, MWC.allfil_k(8n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), D), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), E), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), F), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), G), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), H), 0n, 1n), Nat.add(Bool.pick(Nat, _, 0n, 1n), Bool.pick(Nat, M.filled(t, M.clear_col(R, M.count(R), J)), 0n, 1n)))))))))) : Nat}
  %Equal.sym(Bool, M.filled(t, M.clear_col(R, M.count(R), J)), M.filled(MCl.ups(R, t), J), cbit(R, J, t, asc_r, MWC.allfil_k(9n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af))) :
    {M.empties(MCl.ups(R, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), A), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), B), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), C), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), D), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), E), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), F), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), G), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), H), 0n, 1n), Nat.add(Bool.pick(Nat, M.filled(MCl.ups(R, t), I), 0n, 1n), Bool.pick(Nat, _, 0n, 1n)))))))))) : Nat}
  {==}

def wokk(k: Nat, board: M.Board, fe: {MGP.wok10(board) == True{} : Bool}) -> {MLo.wok(MWC.colat(k, board)) == True{} : Bool}:
  match k board:
    case 0n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)
    case 1n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe))
    case 2n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)))
    case 3n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe))))
    case 4n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))), MC.and_r(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)))))
    case 5n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))), MC.and_r(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))), MC.and_r(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe))))))
    case 6n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))), MC.and_r(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))), MC.and_r(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))), MC.and_r(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)))))))
    case 7n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)), MC.and_r(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))), MC.and_r(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))), MC.and_r(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))), MC.and_r(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe))))))))
    case 8n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(i), MLo.wok(j), MC.and_r(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)), MC.and_r(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))), MC.and_r(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))), MC.and_r(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))), MC.and_r(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)))))))))
    case 9n M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_r(MLo.wok(i), MLo.wok(j), MC.and_r(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)), MC.and_r(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))), MC.and_r(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))), MC.and_r(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))), MC.and_r(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))), MC.and_r(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))), MC.and_r(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j)))))))), MC.and_r(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)))))))))
    case 10n+u M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}: MC.and_l(MLo.wok(a), Bool.and(MLo.wok(b), Bool.and(MLo.wok(c), Bool.and(MLo.wok(d), Bool.and(MLo.wok(e), Bool.and(MLo.wok(f), Bool.and(MLo.wok(g), Bool.and(MLo.wok(h), Bool.and(MLo.wok(i), MLo.wok(j))))))))), fe)

def ex_nc(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, []} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board}, +t: Nat) ->
  {MF.rowat(rows2, t) == M.empties(t, M.Board{A, B, C, D, E, F, G, H, I, J, rows2}) : Nat}:
  Equal.trans(Nat, MF.rowat(rows2, t), MGR.vrow(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, t), M.empties(t, M.Board{A, B, C, D, E, F, G, H, I, J, rows2}),
    fr_at(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, M.Fill{rows2, []}, eqf, t), vp_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqp, t))

def ro_nc(n: Nat, +r: Nat, +col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, []} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board}) ->
  {M.rows_ok(n, MGR.dropn(r, rows2), M.Board{A, B, C, D, E, F, G, H, I, J, rows2}, r) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      MGR.rows_ok_step(p, MGR.dropn(r, rows2), M.Board{A, B, C, D, E, F, G, H, I, J, rows2}, r,
        Equal.trans(Nat, MF.rowat(MGR.dropn(r, rows2), 0n), MF.rowat(rows2, r), M.empties(r, M.Board{A, B, C, D, E, F, G, H, I, J, rows2}), rowat_dropn0(r, rows2),
          ex_nc(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, r)),
        ro_nc(p, 1n+r, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp))

def nf_nc(n: Nat, +col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, []} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board}, +nz: {MGR.nzl(rows2) == True{} : Bool}) ->
  {M.no_full(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      MGR.no_full_step(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}, p, full_false_of(A, B, C, D, E, F, G, H, I, J, rows2, p, ex_nc(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, p), nz),
        nf_nc(p, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, nz))

def ex_c(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +x: Nat, +rest: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, Con{x, rest}} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board}, +t: Nat) ->
  {MF.rowat(rows2, t) == M.empties(t, M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}) : Nat}:
  Equal.trans(Nat, MF.rowat(rows2, t), MGR.vrow(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, MCl.ups(Con{x, rest}, t)), M.empties(t, M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}),
    fr_at(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, M.Fill{rows2, Con{x, rest}}, eqf, t),
    Equal.trans(Nat, MGR.vrow(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, MCl.ups(Con{x, rest}, t)), M.empties(MCl.ups(Con{x, rest}, t), M.Board{A, B, C, D, E, F, G, H, I, J, prow}), M.empties(t, M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}),
      vp_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqp, MCl.ups(Con{x, rest}, t)),
      emp_clear(Con{x, rest}, A, B, C, D, E, F, G, H, I, J, prow, rows2, asc_at(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, M.Fill{rows2, Con{x, rest}}, eqf), af_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Fill{rows2, Con{x, rest}}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqf, eqp), t)))

def ro_c(n: Nat, +r: Nat, +col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +x: Nat, +rest: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, Con{x, rest}} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board}) ->
  {M.rows_ok(n, MGR.dropn(r, rows2), M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}, r) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      MGR.rows_ok_step(p, MGR.dropn(r, rows2), M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}, r,
        Equal.trans(Nat, MF.rowat(MGR.dropn(r, rows2), 0n), MF.rowat(rows2, r), M.empties(r, M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}), rowat_dropn0(r, rows2),
          ex_c(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, r)),
        ro_c(p, 1n+r, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp))

def nf_c(n: Nat, +col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +x: Nat, +rest: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, Con{x, rest}} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board}, +nz: {MGR.nzl(rows2) == True{} : Bool}) ->
  {M.no_full(M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      MGR.no_full_step(M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}, p, full_false_of(M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2, p, ex_c(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, p), nz),
        nf_c(p, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, nz))

def good_nc(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, []} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board},
  lost: {Nat.is_lt(20n, Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == False{} : Bool}) -> {good(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}) == True{} : Bool}:
  +gd10 = gd10_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqp)
  +wk10 = wk10_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqp)
  +w0 = wokk(0n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w1 = wokk(1n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w2 = wokk(2n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w3 = wokk(3n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w4 = wokk(4n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w5 = wokk(5n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w6 = wokk(6n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w7 = wokk(7n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w8 = wokk(8n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +w9 = wokk(9n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, wk10)
  +nl = Equal.trans(Bool, M.is_lost(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}), Fast.is_lost(G.Board{MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J)}), False{},
    Equal.sym(Bool, Fast.is_lost(G.Board{MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J)}), M.is_lost(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}), MLo.model_lost_same(A, B, C, D, E, F, G, H, I, J, rows2, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9)),
    Equal.trans(Bool, Fast.is_lost(G.Board{MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J)}), Nat.is_lt(20n, Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), False{}, lost_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqp), lost))
  +nz2 = nz_at2(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, M.Fill{rows2, []}, eqf, nzl_b0(a, b, c, d, e, f, g, h, i, j, rows, gd))
  good_parts(A, B, C, D, E, F, G, H, I, J, rows2,
    cols_ok10(A, B, C, D, E, F, G, H, I, J, rows2, ctop_of(A, MWC.goodk(0n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w0), ctop_of(B, MWC.goodk(1n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w1), ctop_of(C, MWC.goodk(2n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w2), ctop_of(D, MWC.goodk(3n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w3), ctop_of(E, MWC.goodk(4n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w4), ctop_of(F, MWC.goodk(5n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w5), ctop_of(G, MWC.goodk(6n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w6), ctop_of(H, MWC.goodk(7n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w7), ctop_of(I, MWC.goodk(8n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w8), ctop_of(J, MWC.goodk(9n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), w9), nl),
    nf_nc(20n, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, nz2),
    ro_nc(24n, 0n, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp),
    cnt2(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Fill{rows2, []}, eqf))

def good_c(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, +rows2: +List<Nat>, +x: Nat, +rest: +List<Nat>, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +prow: +List<Nat>,
  +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == M.Fill{rows2, Con{x, rest}} : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == M.Board{A, B, C, D, E, F, G, H, I, J, prow} : M.Board},
  +lost: {M.is_lost(M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}) == False{} : Bool}) -> {good(M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}) == True{} : Bool}:
  +gd10 = gd10_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqp)
  +asc_r = asc_at(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, M.Fill{rows2, Con{x, rest}}, eqf)
  +af = af_at(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Fill{rows2, Con{x, rest}}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, eqf, eqp)
  +nz2 = nz_at2(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, M.Fill{rows2, Con{x, rest}}, eqf, nzl_b0(a, b, c, d, e, f, g, h, i, j, rows, gd))
  good_parts(M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2,
    cols_ok10(M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2, ctop_clr(Con{x, rest}, A, asc_r, MWC.goodk(0n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(0n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, B, asc_r, MWC.goodk(1n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(1n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, C, asc_r, MWC.goodk(2n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(2n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, D, asc_r, MWC.goodk(3n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(3n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, E, asc_r, MWC.goodk(4n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(4n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, F, asc_r, MWC.goodk(5n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(5n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, G, asc_r, MWC.goodk(6n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(6n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, H, asc_r, MWC.goodk(7n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(7n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, I, asc_r, MWC.goodk(8n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(8n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), ctop_clr(Con{x, rest}, J, asc_r, MWC.goodk(9n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd10), MWC.allfil_k(9n, Con{x, rest}, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)), lost),
    nf_c(20n, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, nz2),
    ro_c(24n, 0n, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp),
    cnt2(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.Fill{rows2, Con{x, rest}}, eqf))

def s_kept(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}, found: M.Fill, placed: M.Board, +eqf: {M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n) == found : M.Fill}, +eqp: {M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})) == placed : M.Board}) ->
  {kept(M.settle(found, Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})), placed)) == True{} : Bool}:
  match found placed:
    case M.Fill{+rows2, Nil{}} M.Board{+A, +B, +C, +D, +E, +F, +G, +H, +I, +J, +prow}:
      fin_kept(Nat.is_lt(20n, Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), M.Board{A, B, C, D, E, F, G, H, I, J, rows2}, 0n, lost => good_nc(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, lost))
    case M.Fill{+rows2, Con{+x, +rest}} M.Board{+A, +B, +C, +D, +E, +F, +G, +H, +I, +J, +prow}:
      fin_kept(M.is_lost(M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}), M.Board{M.clear_col(Con{x, rest}, 1n+M.count(rest), A), M.clear_col(Con{x, rest}, 1n+M.count(rest), B), M.clear_col(Con{x, rest}, 1n+M.count(rest), C), M.clear_col(Con{x, rest}, 1n+M.count(rest), D), M.clear_col(Con{x, rest}, 1n+M.count(rest), E), M.clear_col(Con{x, rest}, 1n+M.count(rest), F), M.clear_col(Con{x, rest}, 1n+M.count(rest), G), M.clear_col(Con{x, rest}, 1n+M.count(rest), H), M.clear_col(Con{x, rest}, 1n+M.count(rest), I), M.clear_col(Con{x, rest}, 1n+M.count(rest), J), rows2}, 1n+M.count(rest), lost => good_c(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, rows2, x, rest, A, B, C, D, E, F, G, H, I, J, prow, eqf, eqp, lost))

def good_drop(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}) -> {kept(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col)) == True{} : Bool}:
  s_kept(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, ft, M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n), M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})), {==}, {==})

def core_good(valid: Bool, +board: M.Board, +col: Nat, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>,
  +piece: G.Piece, +rotation: G.Rotation, +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +gd: {good(board) == True{} : Bool},
  fv: {valid == True{} : Bool} -> {MR.fits(col, P, Q, R, S) == True{} : Bool}) ->
  {kept(M.play_if(valid, board, M.Shape{P, Q, R, S, width, tall, cells}, col)) == True{} : Bool}:
  match valid:
    case False{}: {==}
    case True{}:
      match board:
        case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}:
          good_drop(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, piece, rotation, es, gd, fv({==}))

def play_good(piece: G.Piece, rotation: G.Rotation, +board: M.Board, +column: Nat, +gd: {good(board) == True{} : Bool}) ->
  {kept(M.play(board, piece, rotation, column)) == True{} : Bool}:
  match piece rotation:
    case G.O{} rr:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 2n, [2n, 2n], G.O{}, rr, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 2n}, M.Cells{0n, 2n}, e))
    case G.I{} G.R0{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 4n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, 4n, 1n, [4n], G.I{}, G.R0{}, {==}, gd, e => MB.fits_w4(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.I{} G.R90{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 1n)), board, column, M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, 1n, 4n, [1n, 1n, 1n, 1n], G.I{}, G.R90{}, {==}, gd, e => MB.fits_w1(column, M.Cells{0n, 4n}, e))
    case G.I{} G.R180{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 4n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, 4n, 1n, [4n], G.I{}, G.R180{}, {==}, gd, e => MB.fits_w4(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.I{} G.R270{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 1n)), board, column, M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, 1n, 4n, [1n, 1n, 1n, 1n], G.I{}, G.R270{}, {==}, gd, e => MB.fits_w1(column, M.Cells{0n, 4n}, e))
    case G.S{} G.R0{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.S{}, G.R0{}, {==}, gd, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.S{} G.R90{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.S{}, G.R90{}, {==}, gd, e => MB.fits_w2(column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, e))
    case G.S{} G.R180{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.S{}, G.R180{}, {==}, gd, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.S{} G.R270{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.S{}, G.R270{}, {==}, gd, e => MB.fits_w2(column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, e))
    case G.Z{} G.R0{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.Z{}, G.R0{}, {==}, gd, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.Z{} G.R90{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.Z{}, G.R90{}, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, e))
    case G.Z{} G.R180{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.Z{}, G.R180{}, {==}, gd, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.Z{} G.R270{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.Z{}, G.R270{}, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, e))
    case G.T{} G.R0{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [1n, 3n], G.T{}, G.R0{}, {==}, gd, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.T{} G.R90{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{1n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.T{}, G.R90{}, {==}, gd, e => MB.fits_w2(column, M.Cells{1n, 1n}, M.Cells{0n, 3n}, e))
    case G.T{} G.R180{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [3n, 1n], G.T{}, G.R180{}, {==}, gd, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.T{} G.R270{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 3n}, M.Cells{1n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.T{}, G.R270{}, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 3n}, M.Cells{1n, 1n}, e))
    case G.L{} G.R0{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Blank{}, 3n, 2n, [3n, 1n], G.L{}, G.R0{}, {==}, gd, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, e))
    case G.L{} G.R90{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 3n}, M.Cells{0n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [2n, 1n, 1n], G.L{}, G.R90{}, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 3n}, M.Cells{0n, 1n}, e))
    case G.L{} G.R180{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [1n, 3n], G.L{}, G.R180{}, {==}, gd, e => MB.fits_w3(column, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, e))
    case G.L{} G.R270{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{2n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 1n, 2n], G.L{}, G.R270{}, {==}, gd, e => MB.fits_w2(column, M.Cells{2n, 1n}, M.Cells{0n, 3n}, e))
    case G.J{} G.R0{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [3n, 1n], G.J{}, G.R0{}, {==}, gd, e => MB.fits_w3(column, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.J{} G.R90{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [2n, 1n, 1n], G.J{}, G.R90{}, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 1n}, M.Cells{0n, 3n}, e))
    case G.J{} G.R180{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 3n)), board, column, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Blank{}, 3n, 2n, [1n, 3n], G.J{}, G.R180{}, {==}, gd, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, e))
    case G.J{} G.R270{}:
      core_good(Nat.is_le(column, Nat.sub(10n, 2n)), board, column, M.Cells{0n, 3n}, M.Cells{2n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 1n, 2n], G.J{}, G.R270{}, {==}, gd, e => MB.fits_w2(column, M.Cells{0n, 3n}, M.Cells{2n, 1n}, e))

# ===========================================================================
# 1. The invariant play keeps
# ===========================================================================

# Guarantees: from a good board (normal, at most 24 listed rows), every move the model plays to `M.MOk{board2, lines}` gives a good board2; `kept` is True on `M.MBad` and `M.MLost`.
# Why it matters: a model replay that starts on a good board stays on boards where `model_play_same` applies, so every replayed move is a move of the game.
law model_play_good:
  for +board: M.Board
  for piece: G.Piece
  for rotation: G.Rotation
  for +column: Nat
  for +gd: {good(board) == True{} : Bool}
  {kept(M.play(board, piece, rotation, column)) == True{} : Bool}

def model_play_good(board, piece, rotation, column, gd):
  play_good(piece, rotation, board, column, gd)

# Guarantees: a good board is normal.
# Why it matters: `model_play_same` applies on every good board.
law good_normal:
  for +board: M.Board
  for gd: {good(board) == True{} : Bool}
  {M.normal(board) == True{} : Bool}

def good_normal(board, gd):
  MC.and_l(M.normal(board), Nat.is_le(M.count(M.rows_of(board)), 24n), gd)
