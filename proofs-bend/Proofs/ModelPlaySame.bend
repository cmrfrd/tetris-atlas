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
import ./ModelFull.bend as MFu
import ./ModelTopOut.bend as MT
import ./ModelBridge.bend as MB
import ./ModelWetCol.bend as MWC
import ./ModelWet.bend as MWt
import ./Model.bend as PM

# The bridge from the board model to the game for every move
# (Proofs/Model.bend, facts 1-8 joined).
#
#   M.play(board, piece, rotation, column)       G.play(Turn{decode(board), ..}, rotation, column)
#     column test, window, drop                  as in ModelBridge.bend (model_play_dry)
#     full rows   M.fill                          G.full_rows   (MFu.mask_same)
#     settle      M.settle                        clear and loss test (MWt.any_settle)
#
# The pipeline is the one of `model_play_dry` with the dry premise dropped:
# the settle step `MWt.any_settle` covers moves that clear rows too. The
# column and shape cases are copied from ModelBridge.bend by the ignored
# generator artifacts/w1/bridge3/gen/gen_same.py in the worker-1 worktree.

def core_drop2(+col: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +remaining: U32, +K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation,
  +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +kle: {Nat.is_le(K, 32n) == True{} : Bool}, +k20: {Nat.is_le(20n, K) == True{} : Bool},
  +rp: {ML.rel(K, p, P) == True{} : Bool}, +rq: {ML.rel(K, q, Q) == True{} : Bool}, +rr: {ML.rel(K, r, R) == True{} : Bool}, +rs: {ML.rel(K, s, S) == True{} : Bool},
  +any: {ML.anchor(P, Q, R) == True{} : Bool},
  +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool},
  +ft: {MR.fits(col, P, Q, R, S) == True{} : Bool}) ->
  {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Fast.place(G.read_window(col, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), p, q, r, s))) : G.Outcome}:
  +oc = MFu.norm_cols(a, b, c, d, e, f, g, h, i, j, rows, nrm)
  +ok = MB.read_wok(col, a, b, c, d, e, f, g, h, i, j, rows, oc)
  +ny = MB.need_all(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, width, tall, cells)
  +y20 = MB.base_le20(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), P, Q, R, S, width, tall, cells, ok)
  %Equal.sym(G.Board, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.decode_cu(M.Board{a, b, c, d, e, f, g, h, i, j, rows})) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, _, Fast.place(G.read_window(col, _), p, q, r, s))) : G.Outcome}
  %Equal.sym(G.Window4, G.read_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), MW.cuw(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})), MW.read_cu(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), Fast.place(_, p, q, r, s))) : G.Outcome}
  %Equal.sym(G.Window4, Fast.place(MW.cuw(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows})), p, q, r, s), MW.cuw(M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})), MB.place_any(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), K, p, q, r, s, P, Q, R, S, width, tall, cells, kle, k20, rp, rq, rr, rs, any, ok)) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, G.put_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), _)) : G.Outcome}
  %Equal.sym(G.Board, G.put_window(col, MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.cuw(M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), MW.write_cu(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.settle(remaining, _) : G.Outcome}
  %Equal.sym(U32, G.full_rows(MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})))), U32{MC.mw(32n, 0n, MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n)))}, MFu.mask_same(piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), nrm, ok, ny, ft, es, y20)) :
    {M.decode_out(M.drop(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.finish(remaining, Fast.clear(4n, _, MW.cub(M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}))), 0n, U32.is_zero(_))) : G.Outcome}
  MWt.any_settle(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n), remaining, M.write(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}, M.place(M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})), Nat.add(tall, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells})),
    MT.lost_placed(piece, rotation, col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), ok, ny, oc, y20, ft, es),
    MWC.asc_fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n),
    A.le_trans(M.count(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n))), M.count(cells), 4n, MWC.cnt_fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n), MFu.c4_from(piece, rotation, P, Q, R, S, width, tall, cells, es)),
    MWt.good_placed(col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), nrm, ny, y20, MT.pk_from(piece, rotation, P, Q, R, S, width, tall, cells, es)),
    MWt.full_mem(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n)), col, a, b, c, d, e, f, g, h, i, j, rows, P, Q, R, S, width, tall, cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), piece, rotation, nrm, ok, ny, ft, es, y20, MWC.allmem_refl(MF.fullof(M.fill(cells, M.base(M.read(col, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), M.Shape{P, Q, R, S, width, tall, cells}), rows, 0n)))))

def core2(valid: Bool, +board: M.Board, +remaining: U32, +col: Nat, +K: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, +P: M.PC, +Q: M.PC, +R: M.PC, +S: M.PC, +width: Nat, +tall: Nat, +cells: +List<Nat>, +piece: G.Piece, +rotation: G.Rotation,
  +es: {M.shape(piece, rotation) == M.Shape{P, Q, R, S, width, tall, cells} : M.Shape}, +kle: {Nat.is_le(K, 32n) == True{} : Bool}, +k20: {Nat.is_le(20n, K) == True{} : Bool},
  +rp: {ML.rel(K, p, P) == True{} : Bool}, +rq: {ML.rel(K, q, Q) == True{} : Bool}, +rr: {ML.rel(K, r, R) == True{} : Bool}, +rs: {ML.rel(K, s, S) == True{} : Bool},
  +any: {ML.anchor(P, Q, R) == True{} : Bool},
  +nrm: {M.normal(board) == True{} : Bool},
  fv: {valid == True{} : Bool} -> {MR.fits(col, P, Q, R, S) == True{} : Bool}) ->
  {M.decode_out(M.play_if(valid, board, M.Shape{P, Q, R, S, width, tall, cells}, col), remaining) == Fast.fit(M.decode(board), remaining, col, p, q, r, s, valid) : G.Outcome}:
  match valid:
    case False{}: {==}
    case True{}:
      match board:
        case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}:
          core_drop2(col, a, b, c, d, e, f, g, h, i, j, rows, remaining, K, p, q, r, s, P, Q, R, S, width, tall, cells, piece, rotation, es, kle, k20, rp, rq, rr, rs, any, nrm, fv({==}))

def play_fast(piece: G.Piece, rotation: G.Rotation, +board: M.Board, +remaining: U32, +column: Nat, +live: {M.normal(board) == True{} : Bool}) ->
  {M.decode_out(M.play(board, piece, rotation, column), remaining) == Fast.play(G.Turn{M.decode(board), remaining, piece}, rotation, column) : G.Outcome}:
  match piece rotation:
    case G.O{} rr:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 30n, Fast.C1100{}, Fast.C1100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 2n, [2n, 2n], G.O{}, rr,
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 2n}, M.Cells{0n, 2n}, e))
    case G.I{} G.R0{}:
      core2(Nat.is_le(column, Nat.sub(10n, 4n)), board, remaining, column, 31n, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, 4n, 1n, [4n], G.I{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w4(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.I{} G.R90{}:
      core2(Nat.is_le(column, Nat.sub(10n, 1n)), board, remaining, column, 28n, Fast.C1111{}, Fast.Blank{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, 1n, 4n, [1n, 1n, 1n, 1n], G.I{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w1(column, M.Cells{0n, 4n}, e))
    case G.I{} G.R180{}:
      core2(Nat.is_le(column, Nat.sub(10n, 4n)), board, remaining, column, 31n, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, Fast.C1000{}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, 4n, 1n, [4n], G.I{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w4(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.I{} G.R270{}:
      core2(Nat.is_le(column, Nat.sub(10n, 1n)), board, remaining, column, 28n, Fast.C1111{}, Fast.Blank{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, 1n, 4n, [1n, 1n, 1n, 1n], G.I{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w1(column, M.Cells{0n, 4n}, e))
    case G.S{} G.R0{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C1100{}, Fast.C1000{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.S{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.S{} G.R90{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1100{}, Fast.C0110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.S{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, e))
    case G.S{} G.R180{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C1100{}, Fast.C1000{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.S{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.S{} G.R270{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1100{}, Fast.C0110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.S{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{1n, 2n}, M.Cells{0n, 2n}, e))
    case G.Z{} G.R0{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.Z{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.Z{} G.R90{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0110{}, Fast.C1100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.Z{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, e))
    case G.Z{} G.R180{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [2n, 2n], G.Z{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.Z{} G.R270{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0110{}, Fast.C1100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.Z{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 2n}, M.Cells{1n, 2n}, e))
    case G.T{} G.R0{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1100{}, Fast.C1000{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [1n, 3n], G.T{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, e))
    case G.T{} G.R90{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0100{}, Fast.C1110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.T{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{1n, 1n}, M.Cells{0n, 3n}, e))
    case G.T{} G.R180{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C1100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [3n, 1n], G.T{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, e))
    case G.T{} G.R270{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1110{}, Fast.C0100{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 3n}, M.Cells{1n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 2n, 1n], G.T{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 3n}, M.Cells{1n, 1n}, e))
    case G.L{} G.R0{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C0100{}, Fast.C0100{}, Fast.C1100{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Blank{}, 3n, 2n, [3n, 1n], G.L{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, e))
    case G.L{} G.R90{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1110{}, Fast.C0010{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 3n}, M.Cells{0n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [2n, 1n, 1n], G.L{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 3n}, M.Cells{0n, 1n}, e))
    case G.L{} G.R180{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1100{}, Fast.C1000{}, Fast.C1000{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Blank{}, 3n, 2n, [1n, 3n], G.L{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, e))
    case G.L{} G.R270{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1000{}, Fast.C1110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{2n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 1n, 2n], G.L{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{2n, 1n}, M.Cells{0n, 3n}, e))
    case G.J{} G.R0{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1100{}, Fast.C0100{}, Fast.C0100{}, Fast.Blank{}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Blank{}, 3n, 2n, [3n, 1n], G.J{}, G.R0{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, e))
    case G.J{} G.R90{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C0010{}, Fast.C1110{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, 2n, 3n, [2n, 1n, 1n], G.J{}, G.R90{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 1n}, M.Cells{0n, 3n}, e))
    case G.J{} G.R180{}:
      core2(Nat.is_le(column, Nat.sub(10n, 3n)), board, remaining, column, 30n, Fast.C1000{}, Fast.C1000{}, Fast.C1100{}, Fast.Blank{}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Blank{}, 3n, 2n, [1n, 3n], G.J{}, G.R180{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w3(column, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, e))
    case G.J{} G.R270{}:
      core2(Nat.is_le(column, Nat.sub(10n, 2n)), board, remaining, column, 29n, Fast.C1110{}, Fast.C1000{}, Fast.Blank{}, Fast.Blank{}, M.Cells{0n, 3n}, M.Cells{2n, 1n}, M.Blank{}, M.Blank{}, 2n, 3n, [1n, 1n, 2n], G.J{}, G.R270{},
        {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, live, e => MB.fits_w2(column, M.Cells{0n, 3n}, M.Cells{2n, 1n}, e))

# ===========================================================================
# 1. The bridge for every move
# ===========================================================================

# Guarantees: on a model board accepted by `M.normal`, every move decodes to exactly the `G.play` outcome: Invalid for a column out of range, TopOut, or Played with the decoded successor and the cleared line count.
# Why it matters: `ModelPlaySame` (Proofs/Model.bend); a model replay from a normal board is a replay of the game.
law model_play_same:
  for +board: M.Board
  for +remaining: U32
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +live: {M.normal(board) == True{} : Bool}
  {M.decode_out(M.play(board, piece, rotation, column), remaining) == G.play(G.Turn{M.decode(board), remaining, piece}, rotation, column) : G.Outcome}

def model_play_same(board, remaining, piece, rotation, column, live):
  %FP.fast_play_same(G.Turn{M.decode(board), remaining, piece}, rotation, column) :
    {M.decode_out(M.play(board, piece, rotation, column), remaining) == _ : G.Outcome}
  play_fast(piece, rotation, board, remaining, column, live)

# Guarantees: the statement `ModelPlaySame` of Proofs/Model.bend holds.
# Why it matters: the model bridge is proven in the exact form a kernel replay on the model uses.
law model_play_same_holds:
  PM.ModelPlaySame()

def model_play_same_holds():
  board => remaining => piece => rotation => column => live => model_play_same(board, remaining, piece, rotation, column, live)
