import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./FastPlay.bend as FP
import ./ModelColumn.bend as MC
import ./ModelLanding.bend as ML
import ./ModelWindow.bend as MW
import ./ModelRows.bend as MR
import ./ModelFill.bend as MF
import ./ModelShapes.bend as MS
import ./ModelFull.bend as MFu
import ./ModelTopOut.bend as MT

# The bridge from the board model to the game for moves that clear no row
# (Proofs/Model.bend, facts 1-8 joined).
#
#   M.play(board, piece, rotation, column)       G.play(Turn{decode(board), ..}, rotation, column)
#     column test   same width                      Fast.play (FP.fast_play_same)
#     window        M.read / M.write                G.read_window / G.put_window   (MW.read_cu, MW.write_cu)
#     drop          M.base, M.put                   Fast.place                     (MW.window_place)
#     full rows     M.fill                          G.full_rows                    (MFu.mask_same)
#     loss          20 < tall + y                   Fast.is_lost                   (MT.lost_placed)
#
# `model_play_dry` states the bridge on a normal board for every move whose
# row walk reports no full row (`dry_move`); moves that clear rows are not
# covered here. The column and shape cases are written out by the ignored
# generator artifacts/w1/bridge2/gen/gen_bridge.py in the worker-1 worktree.

def isnil(xs: +List<Nat>) -> Bool:
  match xs:
    case Nil{}: True{}
    case Con{x, rest}: False{}

# The move's row walk reports no full row.
def dry_move(+board: M.Board, piece: G.Piece, rotation: G.Rotation, +column: Nat) -> Bool:
  +s = M.shape(piece, rotation)
  isnil(MF.fullof(M.fill(MS.scells(s), M.base(M.read(column, board), s), M.rows_of(board), 0n)))

def cub_with(board: M.Board, +rows2: +List<Nat>) -> {M.decode(M.with_rows(board, rows2)) == MW.cub(board) : G.Board}:
  match board:
    case M.Board{a, b, c, d, e, f, g, h, i, j, rows}: MW.decode_cu(M.Board{a, b, c, d, e, f, g, h, i, j, rows2})

def fin(+lost: Bool, +placed: M.Board, +rows2: +List<Nat>, +remaining: U32) ->
  {M.decode_out(M.finish(lost, M.with_rows(placed, rows2), 0n), remaining) == G.finish_if(MW.cub(placed), remaining, 0n, lost) : G.Outcome}:
  match lost:
    case True{}: {==}
    case False{}:
      %cub_with(placed, rows2) : {G.Played{G.State{M.decode(M.with_rows(placed, rows2)), remaining}, 0n} == G.Played{G.State{_, remaining}, 0n} : G.Outcome}
      {==}

def read_wok(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +oc: {Bool.and(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))))) == True{} : Bool}) -> {MR.wok(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == True{} : Bool}:
  match col:
    case 0n:
      %Equal.sym(Bool, M.col_ok(a), True{}, MC.and_l(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)) : {Bool.and(_, Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), M.col_ok(d)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(b), True{}, MC.and_l(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(c), M.col_ok(d)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(c), True{}, MC.and_l(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(d)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(d), True{}, MC.and_l(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 1n:
      %Equal.sym(Bool, M.col_ok(b), True{}, MC.and_l(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))) : {Bool.and(_, Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), M.col_ok(e)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(c), True{}, MC.and_l(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(d), M.col_ok(e)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(d), True{}, MC.and_l(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(e)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(e), True{}, MC.and_l(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 2n:
      %Equal.sym(Bool, M.col_ok(c), True{}, MC.and_l(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))) : {Bool.and(_, Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), M.col_ok(f)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(d), True{}, MC.and_l(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(e), M.col_ok(f)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(e), True{}, MC.and_l(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(f)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(f), True{}, MC.and_l(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 3n:
      %Equal.sym(Bool, M.col_ok(d), True{}, MC.and_l(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))) : {Bool.and(_, Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), M.col_ok(g)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(e), True{}, MC.and_l(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(f), M.col_ok(g)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(f), True{}, MC.and_l(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(g)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(g), True{}, MC.and_l(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 4n:
      %Equal.sym(Bool, M.col_ok(e), True{}, MC.and_l(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))) : {Bool.and(_, Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), M.col_ok(h)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(f), True{}, MC.and_l(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(g), M.col_ok(h)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(g), True{}, MC.and_l(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(h)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(h), True{}, MC.and_l(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 5n:
      %Equal.sym(Bool, M.col_ok(f), True{}, MC.and_l(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))) : {Bool.and(_, Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), M.col_ok(i)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(g), True{}, MC.and_l(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(h), M.col_ok(i)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(h), True{}, MC.and_l(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(i)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(i), True{}, MC.and_l(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 6n:
      %Equal.sym(Bool, M.col_ok(g), True{}, MC.and_l(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))) : {Bool.and(_, Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(h), True{}, MC.and_l(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(i), M.col_ok(j)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(i), True{}, MC.and_l(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, M.col_ok(j)))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(j), True{}, MC.and_r(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}
    case 7n:
      %Equal.sym(Bool, M.col_ok(h), True{}, MC.and_l(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc))))))))) : {Bool.and(_, Bool.and(M.col_ok(i), Bool.and(M.col_ok(j), True{}))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(i), True{}, MC.and_l(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(True{}, Bool.and(_, Bool.and(M.col_ok(j), True{}))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(j), True{}, MC.and_r(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, True{}))) == True{} : Bool}
      {==}
    case 8n:
      %Equal.sym(Bool, M.col_ok(i), True{}, MC.and_l(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(_, Bool.and(M.col_ok(j), Bool.and(True{}, True{}))) == True{} : Bool}
      %Equal.sym(Bool, M.col_ok(j), True{}, MC.and_r(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(True{}, Bool.and(_, Bool.and(True{}, True{}))) == True{} : Bool}
      {==}
    case 9n:
      %Equal.sym(Bool, M.col_ok(j), True{}, MC.and_r(M.col_ok(i), M.col_ok(j), MC.and_r(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)), MC.and_r(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))), MC.and_r(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))), MC.and_r(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))), MC.and_r(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))), MC.and_r(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))), MC.and_r(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j)))))))), MC.and_r(M.col_ok(a), Bool.and(M.col_ok(b), Bool.and(M.col_ok(c), Bool.and(M.col_ok(d), Bool.and(M.col_ok(e), Bool.and(M.col_ok(f), Bool.and(M.col_ok(g), Bool.and(M.col_ok(h), Bool.and(M.col_ok(i), M.col_ok(j))))))))), oc)))))))))) : {Bool.and(_, Bool.and(True{}, Bool.and(True{}, True{}))) == True{} : Bool}
      {==}
    case 10n+u: {==}

def need_all(+w: M.W4, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>) ->
  {MR.okneed(w, P, Q, R, S, M.base(w, M.Shape{P, Q, R, S, width, tall, cells})) == True{} : Bool}:
  match w:
    case M.W4{+a, +b, +c, +d}:
      +na = M.need(P, a)
      +nb = M.need(Q, b)
      +nc = M.need(R, c)
      +nd = M.need(S, d)
      +y = Nat.max(Nat.max(na, nb), Nat.max(nc, nd))
      +ya = A.le_trans(na, Nat.max(na, nb), y, MW.le_max_l(na, nb), MW.le_max_l(Nat.max(na, nb), Nat.max(nc, nd)))
      +yb = A.le_trans(nb, Nat.max(na, nb), y, MW.le_max_r(na, nb), MW.le_max_l(Nat.max(na, nb), Nat.max(nc, nd)))
      +yc = A.le_trans(nc, Nat.max(nc, nd), y, MW.le_max_l(nc, nd), MW.le_max_r(Nat.max(na, nb), Nat.max(nc, nd)))
      +yd = A.le_trans(nd, Nat.max(nc, nd), y, MW.le_max_r(nc, nd), MW.le_max_r(Nat.max(na, nb), Nat.max(nc, nd)))
      %Equal.sym(Bool, Nat.is_le(na, y), True{}, ya) : {Bool.and(_, Bool.and(Nat.is_le(nb, y), Bool.and(Nat.is_le(nc, y), Nat.is_le(nd, y)))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(nb, y), True{}, yb) : {Bool.and(True{}, Bool.and(_, Bool.and(Nat.is_le(nc, y), Nat.is_le(nd, y)))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(nc, y), True{}, yc) : {Bool.and(True{}, Bool.and(True{}, Bool.and(_, Nat.is_le(nd, y)))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(nd, y), True{}, yd) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _))) == True{} : Bool}
      {==}

def base_le20(+w: M.W4, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +ok: {MR.wok(w) == True{} : Bool}) ->
  {Nat.is_le(M.base(w, M.Shape{P, Q, R, S, width, tall, cells}), 20n) == True{} : Bool}:
  match w:
    case M.W4{+a, +b, +c, +d}:
      MW.max_le(Nat.max(M.need(P, a), M.need(Q, b)), Nat.max(M.need(R, c), M.need(S, d)), 20n,
        MW.max_le(M.need(P, a), M.need(Q, b), 20n, MW.need_le20(P, a, MR.okw_a(a, b, c, d, ok)), MW.need_le20(Q, b, MR.okw_b(a, b, c, d, ok))),
        MW.max_le(M.need(R, c), M.need(S, d), 20n, MW.need_le20(R, c, MR.okw_c(a, b, c, d, ok)), MW.need_le20(S, d, MR.okw_d(a, b, c, d, ok))))

def place_any(+w: M.W4, +K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>,
  +kle: {Nat.is_le(K, 32n) == True{} : Bool}, +k20: {Nat.is_le(20n, K) == True{} : Bool},
  +rp: {ML.rel(K, p, P) == True{} : Bool}, +rq: {ML.rel(K, q, Q) == True{} : Bool}, +rr: {ML.rel(K, r, R) == True{} : Bool}, +rs: {ML.rel(K, s, S) == True{} : Bool},
  +any: {ML.anchor(P, Q, R) == True{} : Bool}, +ok: {MR.wok(w) == True{} : Bool}) ->
  {Fast.place(MW.cuw(w), p, q, r, s) == MW.cuw(M.place(M.base(w, M.Shape{P, Q, R, S, width, tall, cells}), w, M.Shape{P, Q, R, S, width, tall, cells})) : G.Window4}:
  match w:
    case M.W4{+a, +b, +c, +d}:
      MW.window_place(K, p, q, r, s, P, Q, R, S, a, b, c, d, width, tall, cells, kle, k20, rp, rq, rr, rs,
        MR.okw_a(a, b, c, d, ok), MR.okw_b(a, b, c, d, ok), MR.okw_c(a, b, c, d, ok), MR.okw_d(a, b, c, d, ok), any)

# Piece columns at and past the shape's width are blank.
def wblank(width: Nat, P: M.PC, Q: M.PC, R: M.PC, S: M.PC) -> Bool:
  match width:
    case 1n: Bool.and(MR.blankpc(Q), Bool.and(MR.blankpc(R), MR.blankpc(S)))
    case 2n: Bool.and(MR.blankpc(R), MR.blankpc(S))
    case 3n: MR.blankpc(S)
    case 4n: True{}
    case _: False{}

def fits_w4(+col: Nat, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, v: {Nat.is_le(col, 6n) == True{} : Bool}) -> {MR.fits(col, P, Q, R, S) == True{} : Bool}:
  match col:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n+u: Empty.absurd({MR.fits((7n+u), P, Q, R, S) == True{} : Bool}, A.false_true(v))

def fits_w3(+col: Nat, +P: M.PC, +Q: M.PC, +R: M.PC, v: {Nat.is_le(col, 7n) == True{} : Bool}) -> {MR.fits(col, P, Q, R, M.Blank{}) == True{} : Bool}:
  match col:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n+u: Empty.absurd({MR.fits((8n+u), P, Q, R, M.Blank{}) == True{} : Bool}, A.false_true(v))

def fits_w2(+col: Nat, +P: M.PC, +Q: M.PC, v: {Nat.is_le(col, 8n) == True{} : Bool}) -> {MR.fits(col, P, Q, M.Blank{}, M.Blank{}) == True{} : Bool}:
  match col:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n+u: Empty.absurd({MR.fits((9n+u), P, Q, M.Blank{}, M.Blank{}) == True{} : Bool}, A.false_true(v))

def fits_w1(+col: Nat, +P: M.PC, v: {Nat.is_le(col, 9n) == True{} : Bool}) -> {MR.fits(col, P, M.Blank{}, M.Blank{}, M.Blank{}) == True{} : Bool}:
  match col:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n+u: Empty.absurd({MR.fits((10n+u), P, M.Blank{}, M.Blank{}, M.Blank{}) == True{} : Bool}, A.false_true(v))

def dry_settle(found: M.Fill, +remaining: U32, +placed: M.Board, +top: Nat,
  lost: {Fast.is_lost(MW.cub(placed)) == Nat.is_lt(20n, top) : Bool}, dry: {isnil(MF.fullof(found)) == True{} : Bool}) ->
  {M.decode_out(M.settle(found, top, placed), remaining)
    == Fast.finish(remaining, Fast.clear(4n, U32{MC.mw(32n, 0n, MF.fullof(found))}, MW.cub(placed), 0n, U32.is_zero(U32{MC.mw(32n, 0n, MF.fullof(found))}))) : G.Outcome}:
  match found:
    case M.Fill{rows2, Nil{}}:
      %Equal.sym(Bool, Fast.is_lost(MW.cub(placed)), Nat.is_lt(20n, top), lost) :
        {M.decode_out(M.finish(Nat.is_lt(20n, top), M.with_rows(placed, rows2), 0n), remaining) == G.finish_if(MW.cub(placed), remaining, 0n, _) : G.Outcome}
      fin(Nat.is_lt(20n, top), placed, rows2, remaining)
    case M.Fill{rows2, Con{x, rest}}:
      Empty.absurd({M.decode_out(M.settle(M.Fill{rows2, Con{x, rest}}, top, placed), remaining)
        == Fast.finish(remaining, Fast.clear(4n, U32{MC.mw(32n, 0n, Con{x, rest})}, MW.cub(placed), 0n, U32.is_zero(U32{MC.mw(32n, 0n, Con{x, rest})}))) : G.Outcome}, A.false_true(dry))

def core_drop(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +remaining: U32, +K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation,
  +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +kle: {Nat.is_le(K, 32n) == True{} : Bool}, +k20: {Nat.is_le(20n, K) == True{} : Bool},
  +rp: {ML.rel(K, p, P) == True{} : Bool}, +rq: {ML.rel(K, q, Q) == True{} : Bool}, +rr: {ML.rel(K, r, R) == True{} : Bool}, +rs: {ML.rel(K, s, S) == True{} : Bool},
  +any: {ML.anchor(P, Q, R) == True{} : Bool},
  +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}, dry: {isnil(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n))) == True{} : Bool},
  +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}) ->
  {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Fast.place(G.read_window(col, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), p, q, r, s))) : G.Outcome}:
  +oc = MFu.norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nrm)
  +ok = read_wok(col, a, b, c, d, e, f, g, h, i, j, rows, oc)
  +ny = need_all(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, width, tall, cells)
  +y20 = base_le20(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, width, tall, cells, ok)
  %Equal.sym(G.Board, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.decode_cu(M.Board{a, b, c, d, e, f, g, h, i, j, rows})) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, _, Fast.place(G.read_window(col, _), p, q, r, s))) : G.Outcome}
  %Equal.sym(G.Window4, G.read_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), MW.cuw(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})), MW.read_cu(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Fast.place(_, p, q, r, s))) : G.Outcome}
  %Equal.sym(G.Window4, Fast.place(MW.cuw(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})), p, q, r, s), MW.cuw(M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})), place_any(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), K, p, q, r, s, P, Q, R, S, width, tall, cells, kle, k20, rp, rq, rr, rs, any, ok)) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _)) : G.Outcome}
  %Equal.sym(G.Board, G.put_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.cuw(M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MW.write_cu(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, _) : G.Outcome}
  %Equal.sym(U32, G.full_rows(MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))), U32{MC.mw(32n, 0n, MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n)))}, MFu.mask_same(piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), nrm, ok, ny, ft, es, y20)) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.finish(remaining, Fast.clear(4n, _, MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), 0n, U32.is_zero(_))) : G.Outcome}
  dry_settle(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n), remaining, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})), Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})),
    MT.lost_placed(piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), ok, ny, oc, y20, ft, es), dry)

def core(valid: Bool, +board: M.Board, +remaining: U32, +col: Nat, +K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation,
  +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +kle: {Nat.is_le(K, 32n) == True{} : Bool}, +k20: {Nat.is_le(20n, K) == True{} : Bool},
  +rp: {ML.rel(K, p, P) == True{} : Bool}, +rq: {ML.rel(K, q, Q) == True{} : Bool}, +rr: {ML.rel(K, r, R) == True{} : Bool}, +rs: {ML.rel(K, s, S) == True{} : Bool},
  +any: {ML.anchor(P, Q, R) == True{} : Bool},
  +nrm: {M.normal(board) == True{} : Bool}, dry: {isnil(MF.fullof(M.fill(cells, M.base(M.read(col, board), M.Shape{P, Q, R, S, width, tall, cells}), M.rows_of(board), 0n))) == True{} : Bool},
  fv: {valid == True{} : Bool} -> {MR.fits(col, P, Q, R, S) == True{} : Bool}) ->
  {M.decode_out(M.play_if(valid, board, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.fit(M.decode(board), remaining, col, p, q, r, s, valid) : G.Outcome}:
  match valid:
    case False{}: {==}
    case True{}:
      match board:
        case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}:
          core_drop(col, a, b, c, d, e, f, g, h, i, j, rows, remaining, K, p, q, r, s, P, Q, R, S, width, tall, cells, piece, rotation, es, kle, k20, rp, rq, rr, rs, any, nrm, dry, fv({==}))


def dry_fast(piece: G.Piece, rotation: G.Rotation, +board: M.Board, +remaining: U32, +column: Nat, +live: {M.normal(board) == True{} : Bool},
  dry: {dry_move(board, piece, rotation, column) == True{} : Bool}) ->
  {M.decode_out(M.play(board, piece, rotation, column), remaining) == Fast.play(G.Turn{M.decode(board), remaining, piece}, rotation, column) : G.Outcome}:
  match piece rotation:
    case G.O{} rr:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 30n, Fast.C1100{}, Fast.C1100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 2n, [2n, 2n], G.O{}, rr,
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 2n}, M.Cells{0n, 2n}, e))
    case G.I{} G.R0{}:
      core(Nat.is_le(column, Nat.sub(10n, 4n)), board, remaining, column, 31n, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, 4n, 1n, [4n], G.I{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w4(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.I{} G.R90{}:
      core(Nat.is_le(column, Nat.sub(10n, 1n)), board, remaining, column, 28n, Fast.C1111{}, Fast.Blank{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, 1n, 4n, [1n, 1n, 1n, 1n], G.I{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w1(column, M.Cells{0n, 4n}, e))
    case G.I{} G.R180{}:
      core(Nat.is_le(column, Nat.sub(10n, 4n)), board, remaining, column, 31n, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, 4n, 1n, [4n], G.I{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w4(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.I{} G.R270{}:
      core(Nat.is_le(column, Nat.sub(10n, 1n)), board, remaining, column, 28n, Fast.C1111{}, Fast.Blank{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, 1n, 4n, [1n, 1n, 1n, 1n], G.I{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w1(column, M.Cells{0n, 4n}, e))
    case G.S{} G.R0{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C1100{}, Fast.C1000{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.S{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.S{} G.R90{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1100{}, Fast.C0110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.S{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, e))
    case G.S{} G.R180{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C1100{}, Fast.C1000{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.S{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.S{} G.R270{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1100{}, Fast.C0110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.S{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, e))
    case G.Z{} G.R0{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.Z{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.Z{} G.R90{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0110{}, Fast.C1100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.Z{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, e))
    case G.Z{} G.R180{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.Z{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.Z{} G.R270{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0110{}, Fast.C1100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.Z{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, e))
    case G.T{} G.R0{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1100{}, Fast.C1000{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [1n, 3n], G.T{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.T{} G.R90{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0100{}, Fast.C1110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.T{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{1n, 1n}, M.Cells{0n, 3n}, e))
    case G.T{} G.R180{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C1100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [3n, 1n], G.T{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.T{} G.R270{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1110{}, Fast.C0100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 3n}, M.Cells{1n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.T{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 3n}, M.Cells{1n, 1n}, e))
    case G.L{} G.R0{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C0100{}, Fast.C1100{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Blank{}, 3n, 2n, [3n, 1n], G.L{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, e))
    case G.L{} G.R90{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1110{}, Fast.C0010{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 3n}, M.Cells{0n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [2n, 1n, 1n], G.L{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 3n}, M.Cells{0n, 1n}, e))
    case G.L{} G.R180{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1100{}, Fast.C1000{}, Fast.C1000{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [1n, 3n], G.L{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, e))
    case G.L{} G.R270{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1000{}, Fast.C1110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{2n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 1n, 2n], G.L{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{2n, 1n}, M.Cells{0n, 3n}, e))
    case G.J{} G.R0{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1100{}, Fast.C0100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [3n, 1n], G.J{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.J{} G.R90{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0010{}, Fast.C1110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [2n, 1n, 1n], G.J{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 1n}, M.Cells{0n, 3n}, e))
    case G.J{} G.R180{}:
      core(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1000{}, Fast.C1100{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Blank{}, 3n, 2n, [1n, 3n], G.J{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w3(column, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, e))
    case G.J{} G.R270{}:
      core(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1110{}, Fast.C1000{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 3n}, M.Cells{2n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 1n, 2n], G.J{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, dry, e => fits_w2(column, M.Cells{0n, 3n}, M.Cells{2n, 1n}, e))

# ===========================================================================
# 1. The bridge for moves that clear no row
# ===========================================================================

# Guarantees: on a model board accepted by `M.normal`, every move whose row walk reports no full row (`dry_move`) decodes to exactly the `G.play` outcome: Invalid for a column out of range, TopOut or Played with the decoded successor and 0 lines.
# Why it matters: `ModelPlaySame` restricted to moves that clear no row; a model replay of non-clearing moves is a replay of the game.
law model_play_dry:
  for +board: M.Board
  for +remaining: U32
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +live: {M.normal(board) == True{} : Bool}
  for +dry: {dry_move(board, piece, rotation, column) == True{} : Bool}
  {M.decode_out(M.play(board, piece, rotation, column), remaining) == G.play(G.Turn{M.decode(board), remaining, piece}, rotation, column) : G.Outcome}

def model_play_dry(board, remaining, piece, rotation, column, live, dry):
  %FP.fast_play_same(G.Turn{M.decode(board), remaining, piece}, rotation, column) :
    {M.decode_out(M.play(board, piece, rotation, column), remaining) == _ : G.Outcome}
  dry_fast(piece, rotation, board, remaining, column, live, dry)
