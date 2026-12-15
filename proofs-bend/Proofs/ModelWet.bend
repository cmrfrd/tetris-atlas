import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./ModelColumn.bend as MC
import ./ModelWindow.bend as MW
import ./ModelRows.bend as MR
import ./ModelFill.bend as MF
import ./ModelFull.bend as MFu
import ./ModelTopOut.bend as MT
import ./ModelClear.bend as MCl
import ./ModelClearWord.bend as MCW
import ./ModelLoss.bend as MLo
import ./ModelBridge.bend as MB
import ./ModelWetCol.bend as MWC

# The settle step of the model bridge, rows cleared or not (Proofs/Model.bend,
# facts 6-8).
#
#   placed board        every column good          (good_placed)
#   walk's full rows    full on the placed board   (full_mem, by MFu.bit_same)
#   clear               column by column           (MWC.col_word, MCW.clear_columns)
#   lines               count of the full rows     (MCW.clear_count)
#   loss                on the cleared columns     (MWC.col_wok, MLo.model_lost_same)
#
# `any_settle` joins them: the model's `M.settle` decodes to the game's
# clear and loss test on the placed board for every row walk whose rows are
# increasing, at most four and full. The column cases of `good_placed` and
# the ten-column chains are written out by the ignored generator
# artifacts/w1/bridge3/gen/gen_wet.py in the worker-1 worktree.

def tt10(-x0: Bool, -x1: Bool, -x2: Bool, -x3: Bool, -x4: Bool, -x5: Bool, -x6: Bool, -x7: Bool, -x8: Bool, -x9: Bool,
  e0: {x0 == True{} : Bool}, e1: {x1 == True{} : Bool}, e2: {x2 == True{} : Bool}, e3: {x3 == True{} : Bool}, e4: {x4 == True{} : Bool},
  e5: {x5 == True{} : Bool}, e6: {x6 == True{} : Bool}, e7: {x7 == True{} : Bool}, e8: {x8 == True{} : Bool}, e9: {x9 == True{} : Bool}) ->
  {Bool.and(x0, Bool.and(x1, Bool.and(x2, Bool.and(x3, Bool.and(x4, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}:
  %Equal.sym(Bool, x0, True{}, e0) : {Bool.and(_, Bool.and(x1, Bool.and(x2, Bool.and(x3, Bool.and(x4, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x1, True{}, e1) : {Bool.and(True{}, Bool.and(_, Bool.and(x2, Bool.and(x3, Bool.and(x4, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x2, True{}, e2) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(x3, Bool.and(x4, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x3, True{}, e3) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(x4, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x4, True{}, e4) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(x5, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x5, True{}, e5) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(x6, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x6, True{}, e6) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(x7, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x7, True{}, e7) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, Bool.and(x8, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x8, True{}, e8) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(_, x9))))))))) == True{} : Bool}
  %Equal.sym(Bool, x9, True{}, e9) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))))))))) == True{} : Bool}
  {==}

# Guarantees: on a normal board, every column of the board after a piece lands at a row y <= 20 at least each window column's need is good (height at most 32, holes decreasing below it).
# Why it matters: every column of the placed board can be cleared and read by the loss test.
law good_placed:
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
  {MWC.good10(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == True{} : Bool}

def good_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, nrm, ny, y20, pk):
  match col:
    case 0n:
      tt10(MWC.good(M.put(P, y, a)), MWC.good(M.put(Q, y, b)), MWC.good(M.put(R, y, c)), MWC.good(M.put(S, y, d)), MWC.good(e), MWC.good(f), MWC.good(g), MWC.good(h), MWC.good(i), MWC.good(j),
        MWC.good_put(P, y, a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(a, b, c, d, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 1n:
      tt10(MWC.good(a), MWC.good(M.put(P, y, b)), MWC.good(M.put(Q, y, c)), MWC.good(M.put(R, y, d)), MWC.good(M.put(S, y, e)), MWC.good(f), MWC.good(g), MWC.good(h), MWC.good(i), MWC.good(j),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(b, c, d, e, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 2n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(M.put(P, y, c)), MWC.good(M.put(Q, y, d)), MWC.good(M.put(R, y, e)), MWC.good(M.put(S, y, f)), MWC.good(g), MWC.good(h), MWC.good(i), MWC.good(j),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(c, d, e, f, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 3n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(M.put(P, y, d)), MWC.good(M.put(Q, y, e)), MWC.good(M.put(R, y, f)), MWC.good(M.put(S, y, g)), MWC.good(h), MWC.good(i), MWC.good(j),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(d, e, f, g, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 4n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(M.put(P, y, e)), MWC.good(M.put(Q, y, f)), MWC.good(M.put(R, y, g)), MWC.good(M.put(S, y, h)), MWC.good(i), MWC.good(j),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(e, f, g, h, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 5n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(e), MWC.good(M.put(P, y, f)), MWC.good(M.put(Q, y, g)), MWC.good(M.put(R, y, h)), MWC.good(M.put(S, y, i)), MWC.good(j),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(f, g, h, i, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))
    case 6n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(e), MWC.good(f), MWC.good(M.put(P, y, g)), MWC.good(M.put(Q, y, h)), MWC.good(M.put(R, y, i)), MWC.good(M.put(S, y, j)),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)), MWC.good_put(S, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_d(g, h, i, j, P, Q, R, S, y, ny), y20, MT.pk_s(P, Q, R, S, pk)))
    case 7n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(e), MWC.good(f), MWC.good(g), MWC.good(M.put(P, y, h)), MWC.good(M.put(Q, y, i)), MWC.good(M.put(R, y, j)),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(h, i, j, M.floor(), P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(h, i, j, M.floor(), P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)), MWC.good_put(R, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_c(h, i, j, M.floor(), P, Q, R, S, y, ny), y20, MT.pk_r(P, Q, R, S, pk)))
    case 8n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(e), MWC.good(f), MWC.good(g), MWC.good(h), MWC.good(M.put(P, y, i)), MWC.good(M.put(Q, y, j)),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)), MWC.good_put(Q, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_b(i, j, M.floor(), M.floor(), P, Q, R, S, y, ny), y20, MT.pk_q(P, Q, R, S, pk)))
    case 9n:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(e), MWC.good(f), MWC.good(g), MWC.good(h), MWC.good(i), MWC.good(M.put(P, y, j)),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_put(P, y, j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm), MR.nd_a(j, M.floor(), M.floor(), M.floor(), P, Q, R, S, y, ny), y20, MT.pk_p(P, Q, R, S, pk)))
    case 10n+u:
      tt10(MWC.good(a), MWC.good(b), MWC.good(c), MWC.good(d), MWC.good(e), MWC.good(f), MWC.good(g), MWC.good(h), MWC.good(i), MWC.good(j),
        MWC.good_ok(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MWC.good_ok(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm)))

# Guarantees: every row the walk reports for a move on a normal board is full on the placed board.
# Why it matters: the reported rows are filled in every placed column, which the per-column clear facts need.
law full_mem:
  for L: +List<Nat>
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
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}
  for +ok: {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}
  for +ny: {MR.okneed(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, y) == True{} : Bool}
  for +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}
  for +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}
  for +y20: {Nat.is_le(y, 20n) == True{} : Bool}
  for +sub: {MWC.allmem(L, MF.fullof(M.fill(cells, y, rows, 0n))) == True{} : Bool}
  {MWC.allfull(L, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) == True{} : Bool}

def full_mem(L, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, piece, rotation, nrm, ok, ny, ft, es, y20, sub):
  match L:
    case Nil{}: {==}
    case Con{+t, +rest}:
      %Equal.sym(Bool, M.full(t, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))),
        MFu.bit_same(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, t, nrm, ok, ny, ft, MFu.pe_from(piece, rotation, P, Q, R, S, width, tall, cells, es, y, t), y20, MFu.c4_from(piece, rotation, P, Q, R, S, width, tall, cells, es))) :
        {Bool.and(_, MWC.allfull(rest, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))) == True{} : Bool}
      %Equal.sym(Bool, M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))), True{}, MC.and_l(M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))), MWC.allmem(rest, MF.fullof(M.fill(cells, y, rows, 0n))), sub)) :
        {Bool.and(_, MWC.allfull(rest, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(y, M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))) == True{} : Bool}
      full_mem(rest, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, y, piece, rotation, nrm, ok, ny, ft, es, y20, MC.and_r(M.member(t, MF.fullof(M.fill(cells, y, rows, 0n))), MWC.allmem(rest, MF.fullof(M.fill(cells, y, rows, 0n))), sub))

def pair_eq(-a1: G.Board, -a2: G.Board, -b1: Nat, -b2: Nat, ea: {a1 == a2 : G.Board}, eb: {b1 == b2 : Nat}) -> {(a1, b1) == (a2, b2) : G.Board & Nat}:
  %ea : {(a1, b1) == (_, b2) : G.Board & Nat}
  %eb : {(a1, b1) == (a1, _) : G.Board & Nat}
  {==}

def fin_wet(+lost: Bool, +A: M.Col, +B: M.Col, +C: M.Col, +D: M.Col, +E: M.Col, +F: M.Col, +G: M.Col, +H: M.Col, +I: M.Col, +J: M.Col, +rows2: +List<Nat>, +remaining: U32, +k: Nat) ->
  {M.decode_out(M.finish(lost, M.Board{A, B, C, D, E, F, G, H, I, J, rows2}, k), remaining) == G.finish_if(G.Board{MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J)}, remaining, k, lost) : G.Outcome}:
  match lost:
    case True{}: {==}
    case False{}:
      %Equal.sym(G.Board, M.decode(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}), MW.cub(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}), MW.decode_cu(M.Board{A, B, C, D, E, F, G, H, I, J, rows2})) :
        {G.Played{G.State{_, remaining}, k} == G.Played{G.State{MW.cub(M.Board{A, B, C, D, E, F, G, H, I, J, rows2}), remaining}, k} : G.Outcome}
      {==}

# Guarantees: clearing increasing full rows R (at most four, from row 0) of a placed board whose columns are all good decodes to the game's clear, line count and loss test on its words.
# Why it matters: the clearing case of fact 7 and fact 8, for the whole board.
law wet_board:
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
  for +remaining: U32
  for +asc_r: {MCl.asc(R, 0n) == True{} : Bool}
  for +cnt: {Nat.is_le(M.count(R), 4n) == True{} : Bool}
  for +gd: {MWC.good10(M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == True{} : Bool}
  for +af: {MWC.allfull(R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}) == True{} : Bool}
  {M.decode_out(M.finish(M.is_lost(M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}), M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}, M.count(R)), remaining) == Fast.finish(remaining, Fast.clear(4n, U32{MC.mw(32n, 0n, R)}, G.Board{MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J)}, 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)}))) : G.Outcome}

def wet_board(R, A, B, C, D, E, F, G, H, I, J, prow, rows2, remaining, asc_r, cnt, gd, af):
  +g0 = MWC.goodk(0n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f0 = MWC.allfil_k(0n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g1 = MWC.goodk(1n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f1 = MWC.allfil_k(1n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g2 = MWC.goodk(2n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f2 = MWC.allfil_k(2n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g3 = MWC.goodk(3n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f3 = MWC.allfil_k(3n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g4 = MWC.goodk(4n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f4 = MWC.allfil_k(4n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g5 = MWC.goodk(5n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f5 = MWC.allfil_k(5n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g6 = MWC.goodk(6n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f6 = MWC.allfil_k(6n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g7 = MWC.goodk(7n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f7 = MWC.allfil_k(7n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g8 = MWC.goodk(8n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f8 = MWC.allfil_k(8n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +g9 = MWC.goodk(9n, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, gd)
  +f9 = MWC.allfil_k(9n, R, M.Board{A, B, C, D, E, F, G, H, I, J, prow}, af)
  +eb = MW.board_eq(MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(A), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(B), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(C), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(D), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(E), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(F), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(G), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(H), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(I), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(J), U32.is_zero(U32{MC.mw(32n, 0n, R)})),
    MC.cu(M.clear_col(R, M.count(R), A)), MC.cu(M.clear_col(R, M.count(R), B)), MC.cu(M.clear_col(R, M.count(R), C)), MC.cu(M.clear_col(R, M.count(R), D)), MC.cu(M.clear_col(R, M.count(R), E)), MC.cu(M.clear_col(R, M.count(R), F)), MC.cu(M.clear_col(R, M.count(R), G)), MC.cu(M.clear_col(R, M.count(R), H)), MC.cu(M.clear_col(R, M.count(R), I)), MC.cu(M.clear_col(R, M.count(R), J)),
    MWC.col_word(R, A, asc_r, cnt, g0, f0), MWC.col_word(R, B, asc_r, cnt, g1, f1), MWC.col_word(R, C, asc_r, cnt, g2, f2), MWC.col_word(R, D, asc_r, cnt, g3, f3), MWC.col_word(R, E, asc_r, cnt, g4, f4), MWC.col_word(R, F, asc_r, cnt, g5, f5), MWC.col_word(R, G, asc_r, cnt, g6, f6), MWC.col_word(R, H, asc_r, cnt, g7, f7), MWC.col_word(R, I, asc_r, cnt, g8, f8), MWC.col_word(R, J, asc_r, cnt, g9, f9))
  +ec = Equal.trans(Nat, MCW.ccount(4n, U32{MC.mw(32n, 0n, R)}, 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)})), Nat.add(M.count(R), 0n), M.count(R),
    MCW.clear_count(4n, R, 0n, 0n, asc_r, MWC.col_blw32(R, A, g0, f0), cnt), A.add_zero(M.count(R)))
  %Equal.sym(G.Board & Nat, Fast.clear(4n, U32{MC.mw(32n, 0n, R)}, G.Board{MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J)}, 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)})), (G.Board{MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(A), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(B), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(C), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(D), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(E), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(F), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(G), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(H), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(I), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(J), U32.is_zero(U32{MC.mw(32n, 0n, R)}))}, MCW.ccount(4n, U32{MC.mw(32n, 0n, R)}, 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)}))),
    MCW.clear_columns(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(A), MC.cu(B), MC.cu(C), MC.cu(D), MC.cu(E), MC.cu(F), MC.cu(G), MC.cu(H), MC.cu(I), MC.cu(J), 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)}))) :
    {M.decode_out(M.finish(M.is_lost(M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}), M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}, M.count(R)), remaining) == Fast.finish(remaining, _) : G.Outcome}
  %Equal.sym(G.Board & Nat, (G.Board{MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(A), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(B), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(C), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(D), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(E), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(F), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(G), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(H), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(I), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(J), U32.is_zero(U32{MC.mw(32n, 0n, R)}))}, MCW.ccount(4n, U32{MC.mw(32n, 0n, R)}, 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)}))), (G.Board{MC.cu(M.clear_col(R, M.count(R), A)), MC.cu(M.clear_col(R, M.count(R), B)), MC.cu(M.clear_col(R, M.count(R), C)), MC.cu(M.clear_col(R, M.count(R), D)), MC.cu(M.clear_col(R, M.count(R), E)), MC.cu(M.clear_col(R, M.count(R), F)), MC.cu(M.clear_col(R, M.count(R), G)), MC.cu(M.clear_col(R, M.count(R), H)), MC.cu(M.clear_col(R, M.count(R), I)), MC.cu(M.clear_col(R, M.count(R), J))}, M.count(R)), pair_eq(G.Board{MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(A), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(B), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(C), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(D), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(E), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(F), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(G), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(H), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(I), U32.is_zero(U32{MC.mw(32n, 0n, R)})), MCW.cl(4n, U32{MC.mw(32n, 0n, R)}, MC.cu(J), U32.is_zero(U32{MC.mw(32n, 0n, R)}))}, G.Board{MC.cu(M.clear_col(R, M.count(R), A)), MC.cu(M.clear_col(R, M.count(R), B)), MC.cu(M.clear_col(R, M.count(R), C)), MC.cu(M.clear_col(R, M.count(R), D)), MC.cu(M.clear_col(R, M.count(R), E)), MC.cu(M.clear_col(R, M.count(R), F)), MC.cu(M.clear_col(R, M.count(R), G)), MC.cu(M.clear_col(R, M.count(R), H)), MC.cu(M.clear_col(R, M.count(R), I)), MC.cu(M.clear_col(R, M.count(R), J))}, MCW.ccount(4n, U32{MC.mw(32n, 0n, R)}, 0n, U32.is_zero(U32{MC.mw(32n, 0n, R)})), M.count(R), eb, ec)) :
    {M.decode_out(M.finish(M.is_lost(M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}), M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}, M.count(R)), remaining) == Fast.finish(remaining, _) : G.Outcome}
  %Equal.sym(Bool, Fast.is_lost(G.Board{MC.cu(M.clear_col(R, M.count(R), A)), MC.cu(M.clear_col(R, M.count(R), B)), MC.cu(M.clear_col(R, M.count(R), C)), MC.cu(M.clear_col(R, M.count(R), D)), MC.cu(M.clear_col(R, M.count(R), E)), MC.cu(M.clear_col(R, M.count(R), F)), MC.cu(M.clear_col(R, M.count(R), G)), MC.cu(M.clear_col(R, M.count(R), H)), MC.cu(M.clear_col(R, M.count(R), I)), MC.cu(M.clear_col(R, M.count(R), J))}), M.is_lost(M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}), MLo.model_lost_same(M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2, MWC.col_wok(R, A, asc_r, g0, f0), MWC.col_wok(R, B, asc_r, g1, f1), MWC.col_wok(R, C, asc_r, g2, f2), MWC.col_wok(R, D, asc_r, g3, f3), MWC.col_wok(R, E, asc_r, g4, f4), MWC.col_wok(R, F, asc_r, g5, f5), MWC.col_wok(R, G, asc_r, g6, f6), MWC.col_wok(R, H, asc_r, g7, f7), MWC.col_wok(R, I, asc_r, g8, f8), MWC.col_wok(R, J, asc_r, g9, f9))) :
    {M.decode_out(M.finish(M.is_lost(M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}), M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}, M.count(R)), remaining) == G.finish_if(G.Board{MC.cu(M.clear_col(R, M.count(R), A)), MC.cu(M.clear_col(R, M.count(R), B)), MC.cu(M.clear_col(R, M.count(R), C)), MC.cu(M.clear_col(R, M.count(R), D)), MC.cu(M.clear_col(R, M.count(R), E)), MC.cu(M.clear_col(R, M.count(R), F)), MC.cu(M.clear_col(R, M.count(R), G)), MC.cu(M.clear_col(R, M.count(R), H)), MC.cu(M.clear_col(R, M.count(R), I)), MC.cu(M.clear_col(R, M.count(R), J))}, remaining, M.count(R), _) : G.Outcome}
  fin_wet(M.is_lost(M.Board{M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2}), M.clear_col(R, M.count(R), A), M.clear_col(R, M.count(R), B), M.clear_col(R, M.count(R), C), M.clear_col(R, M.count(R), D), M.clear_col(R, M.count(R), E), M.clear_col(R, M.count(R), F), M.clear_col(R, M.count(R), G), M.clear_col(R, M.count(R), H), M.clear_col(R, M.count(R), I), M.clear_col(R, M.count(R), J), rows2, remaining, M.count(R))

# Guarantees: for a row walk whose full rows are increasing, at most four and full on the placed board, whose columns are all good, the model's settle step decodes to the game's clear, line count and loss test; with no full row the loss test is the shortcut `20 < top` the caller proves.
# Why it matters: the settle step of `M.play` is the game's for every move, clearing or not.
law any_settle:
  for found: M.Fill
  for +remaining: U32
  for +placed: M.Board
  for +top: Nat
  for lost: {Fast.is_lost(MW.cub(placed)) == Nat.is_lt(20n, top) : Bool}
  for asc_r: {MCl.asc(MF.fullof(found), 0n) == True{} : Bool}
  for cnt: {Nat.is_le(M.count(MF.fullof(found)), 4n) == True{} : Bool}
  for gd: {MWC.good10(placed) == True{} : Bool}
  for af: {MWC.allfull(MF.fullof(found), placed) == True{} : Bool}
  {M.decode_out(M.settle(found, top, placed), remaining)
    == Fast.finish(remaining, Fast.clear(4n, U32{MC.mw(32n, 0n, MF.fullof(found))}, MW.cub(placed), 0n, U32.is_zero(U32{MC.mw(32n, 0n, MF.fullof(found))}))) : G.Outcome}

def any_settle(found, remaining, placed, top, lost, asc_r, cnt, gd, af):
  match found:
    case M.Fill{rows2, Nil{}}:
      %Equal.sym(Bool, Fast.is_lost(MW.cub(placed)), Nat.is_lt(20n, top), lost) :
        {M.decode_out(M.finish(Nat.is_lt(20n, top), M.with_rows(placed, rows2), 0n), remaining) == G.finish_if(MW.cub(placed), remaining, 0n, _) : G.Outcome}
      MB.fin(Nat.is_lt(20n, top), placed, rows2, remaining)
    case M.Fill{+rows2, Con{+x, +rest}}:
      match placed:
        case M.Board{+A, +B, +C, +D, +E, +F, +G, +H, +I, +J, +prow}:
          wet_board(Con{x, rest}, A, B, C, D, E, F, G, H, I, J, prow, rows2, remaining, asc_r, cnt, gd, af)
