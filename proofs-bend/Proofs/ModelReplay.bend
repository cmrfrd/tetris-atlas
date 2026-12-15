import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/FastPlay.bend as Fast
import ../Tetris/FamilyStream.bend as R
import ../Tetris/Model.bend as M
import ../Tetris/ModelReplay.bend as MR
import ./Arithmetic.bend as A
import ./FastPlay.bend as FP
import ./ModelColumn.bend as MC
import ./ModelWindow.bend as MW
import ./ModelFull.bend as MFu
import ./ModelLoss.bend as MLo
import ./ModelTopOut.bend as MT
import ./ModelPlaySame.bend as PS
import ./ModelGoodRows.bend as MGR
import ./ModelGood.bend as MG
import ./ModelReplayBag.bend as RB
import ./EveryMove.bend as Every
import ./FamilyCache.bend as Cache
import ./FamilyEntry.bend as FE

# 08. Online policies and entry
#
# A successful guided replay of one bag-boundary record on the cheap board
# model (Tetris/ModelReplay.bend) is a one-bag win of the game from the
# decoded root, every rotation at every column as candidates
# (`model_replay_wins`).
#
#   replay node (board b, bag)        game node State{decode(b), kmask(bag)}
#   bit of kind k set                 draw of k available     (RB.draw_*)
#   Go / Hit / End plays M.play       G.play, same successor  (PS.model_play_same)
#   board stays good                  so the bridge applies   (MG.model_play_good)
#   Go: the child's own walk          its win, then a memo entry
#   Hit: the memo's board, `M.same`   a completed win, same decoded board and bag
#   End: empty bag, board in family   depth-zero landing via `lands`
#
# The memo is a trie over the bag bits. Every entry is a board whose
# remaining bag is won (`Tr`, kept by `insert_sound`, read by `find_sound`),
# so a hit names an exact completed subgame with the same decoded board,
# remaining bag and depth; the record supplies choices and slots only.

# The game's win from a replay node: depth = set bits of the key, mask = the key's bag.
def Won(~inv: G.Board -> Bool, +key: +List<Bool>, +board: M.Board) -> Data:
  {F.wins(~F.every_move, ~inv, RB.cnt(key), G.State{M.decode(board), RB.kmask(key)}) == True{} : Bool}

def AllWon(~inv: G.Board -> Bool, +key: +List<Bool>, boards: +List<M.Board>) -> Data:
  match boards:
    case Nil{}: Unit
    case Con{b, rest}: Sigma<&2, &2, Won(~inv, key, b), _ => AllWon(~inv, key, rest)>

# The reversed trie path in front of the rest of a key.
def revapp(path: +List<Bool>, key: +List<Bool>) -> +List<Bool>:
  match path:
    case Nil{}: key
    case Con{x, rest}: revapp(rest, Con{x, key})

# Every board in the trie wins from its own key.
def Tr(~inv: G.Board -> Bool, +path: +List<Bool>, memo: MR.Memo) -> Data:
  match memo:
    case MR.Blank{}: Unit
    case MR.Bucket{boards}: AllWon(~inv, revapp(path, []), boards)
    case MR.Fork{no, yes}: Sigma<&2, &2, Tr(~inv, Con{False{}, path}, no), _ => Tr(~inv, Con{True{}, path}, yes)>

# ---------------------------------------------------------------------------
# Good boards are valid game nodes.

def zw(n: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p: WCon{False{}, zw(p)}

def not_false(-x: Bool, e: {x == False{} : Bool}) -> {Bool.not(x) == True{} : Bool}:
  %Equal.sym(Bool, x, False{}, e) : {Bool.not(_) == True{} : Bool}
  {==}

def fw_zero(n: Nat, +r: Nat, +a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {MFu.fw(n, r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == zw(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+ +p:
      %Equal.sym(Bool, M.full(r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), False{}, MFu.full_false(a, b, c, d, e, f, g, h, i, j, rows, r, nrm)) : {WCon{_, MFu.fw(p, 1n+r, M.Board{a, b, c, d, e, f, g, h, i, j, rows})} == WCon{False{}, zw(p)} : Word(1n+p)}
      %Equal.sym(Word(p), MFu.fw(p, 1n+r, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), zw(p), fw_zero(p, 1n+r, a, b, c, d, e, f, g, h, i, j, rows, nrm)) : {WCon{False{}, _} == WCon{False{}, zw(p)} : Word(1n+p)}
      {==}

def lost_false(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {M.is_lost(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == False{} : Bool}:
  %Equal.sym(Bool, M.high(a), False{}, MT.high_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(_, Bool.or(M.high(b), Bool.or(M.high(c), Bool.or(M.high(d), Bool.or(M.high(e), Bool.or(M.high(f), Bool.or(M.high(g), Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(b), False{}, MT.high_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(_, Bool.or(M.high(c), Bool.or(M.high(d), Bool.or(M.high(e), Bool.or(M.high(f), Bool.or(M.high(g), Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(c), False{}, MT.high_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(_, Bool.or(M.high(d), Bool.or(M.high(e), Bool.or(M.high(f), Bool.or(M.high(g), Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(d), False{}, MT.high_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(_, Bool.or(M.high(e), Bool.or(M.high(f), Bool.or(M.high(g), Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(e), False{}, MT.high_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(_, Bool.or(M.high(f), Bool.or(M.high(g), Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(f), False{}, MT.high_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(_, Bool.or(M.high(g), Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(g), False{}, MT.high_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(_, Bool.or(M.high(h), Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(h), False{}, MT.high_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(_, Bool.or(M.high(i), M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(i), False{}, MT.high_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(_, M.high(j)))))))))) == False{} : Bool}
  %Equal.sym(Bool, M.high(j), False{}, MT.high_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm))) : {Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, Bool.or(False{}, _))))))))) == False{} : Bool}
  {==}

def glost(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {G.is_lost(M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows})) == False{} : Bool}:
  %Equal.sym(G.Board, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.decode_cu(M.Board{a, b, c, d, e, f, g, h, i, j, rows})) : {G.is_lost(_) == False{} : Bool}
  Equal.trans(Bool, G.is_lost(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), Fast.is_lost(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), False{},
    Equal.sym(Bool, Fast.is_lost(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), G.is_lost(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), FP.lost_same(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}))),
    Equal.trans(Bool, Fast.is_lost(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), M.is_lost(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), False{},
      MLo.model_lost_same(a, b, c, d, e, f, g, h, i, j, rows, MT.wok_same(a, MFu.norm_a(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(b, MFu.norm_b(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(c, MFu.norm_c(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(d, MFu.norm_d(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(e, MFu.norm_e(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(f, MFu.norm_f(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(g, MFu.norm_g(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(h, MFu.norm_h(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(i, MFu.norm_i(a, b, c, d, e, f, g, h, i, j, rows, nrm)), MT.wok_same(j, MFu.norm_j(a, b, c, d, e, f, g, h, i, j, rows, nrm))),
      lost_false(a, b, c, d, e, f, g, h, i, j, rows, nrm)))

def gfull(+a: M.Col, +b: M.Col, +c: M.Col, +d: M.Col, +e: M.Col, +f: M.Col, +g: M.Col, +h: M.Col, +i: M.Col, +j: M.Col, +rows: +List<Nat>, +nrm: {M.normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) == True{} : Bool}) -> {U32.is_zero(G.full_rows(M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}))) == True{} : Bool}:
  %Equal.sym(G.Board, M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), MW.decode_cu(M.Board{a, b, c, d, e, f, g, h, i, j, rows})) : {U32.is_zero(G.full_rows(_)) == True{} : Bool}
  %Equal.sym(U32, G.full_rows(MW.cub(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), U32{MFu.fw(32n, 0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows})}, MFu.full_word(M.Board{a, b, c, d, e, f, g, h, i, j, rows})) : {U32.is_zero(_) == True{} : Bool}
  %Equal.sym(Word(32n), MFu.fw(32n, 0n, M.Board{a, b, c, d, e, f, g, h, i, j, rows}), zw(32n), fw_zero(32n, 0n, a, b, c, d, e, f, g, h, i, j, rows, nrm)) : {U32.is_zero(U32{_}) == True{} : Bool}
  {==}

# Guarantees: a good model board decodes to a game board with no full row and no cell at row 20 or above, so with a bag mask below 128 it is a valid game node.
# Why it matters: every node of a replay passes the evaluator's validity test.
law valid_good:
  for +board: M.Board
  for +gd: {MG.good(board) == True{} : Bool}
  for +mask: U32
  for small: {U32.is_zero(U32.shrn(mask, 7n)) == True{} : Bool}
  {P.node_valid(G.State{M.decode(board), mask}) == True{} : Bool}

def valid_good(board, gd, mask, small):
  match board:
    case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}:
      +nrm = MG.good_normal(M.Board{a, b, c, d, e, f, g, h, i, j, rows}, gd)
      MGR.and_tt(U32.is_zero(G.full_rows(M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}))), Bool.and(Bool.not(G.is_lost(M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}))), U32.is_zero(U32.shrn(mask, 7n))),
        gfull(a, b, c, d, e, f, g, h, i, j, rows, nrm),
        MGR.and_tt(Bool.not(G.is_lost(M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows}))), U32.is_zero(U32.shrn(mask, 7n)), not_false(G.is_lost(M.decode(M.Board{a, b, c, d, e, f, g, h, i, j, rows})), glost(a, b, c, d, e, f, g, h, i, j, rows, nrm)), small))

# ---------------------------------------------------------------------------
# A memo hit compares columns only, which is all `M.decode` reads.

def eqn_eq(+a: Nat, +b: Nat, e: {M.eqn(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(e))
    case 1n+p 0n: Empty.absurd({1n+p == 0n : Nat}, A.false_true(e))
    case 1n+ +p 1n+ +k: MGR.succ_cong(p, k, eqn_eq(p, k, e))

def holes_eq(xs: +List<Nat>, ys: +List<Nat>, +e: {M.holes_same(xs, ys) == True{} : Bool}) -> {xs == ys : +List<Nat>}:
  match xs ys:
    case Nil{} Nil{}: {==}
    case Nil{} Con{y, yr}: Empty.absurd({[] == Con{y, yr} : +List<Nat>}, A.false_true(e))
    case Con{x, xr} Nil{}: Empty.absurd({Con{x, xr} == [] : +List<Nat>}, A.false_true(e))
    case Con{+x, +xr} Con{+y, +yr}:
      +ex = eqn_eq(x, y, MC.and_l(M.eqn(x, y), M.holes_same(xr, yr), e))
      +er = holes_eq(xr, yr, MC.and_r(M.eqn(x, y), M.holes_same(xr, yr), e))
      %ex : {Con{x, xr} == Con{_, yr} : +List<Nat>}
      %er : {Con{x, xr} == Con{x, _} : +List<Nat>}
      {==}

def col_eq(x: M.Col, y: M.Col, +e: {M.col_same(x, y) == True{} : Bool}) -> {x == y : M.Col}:
  match x y:
    case M.Col{+h, +hs} M.Col{+k, +ks}:
      +eh = eqn_eq(h, k, MC.and_l(M.eqn(h, k), M.holes_same(hs, ks), e))
      +es = holes_eq(hs, ks, MC.and_r(M.eqn(h, k), M.holes_same(hs, ks), e))
      %eh : {M.Col{h, hs} == M.Col{_, ks} : M.Col}
      %es : {M.Col{h, hs} == M.Col{h, _} : M.Col}
      {==}

# Guarantees: two model boards that `M.same` accepts decode to the same game board.
# Why it matters: a memo hit reuses a win from exactly the decoded board the replay reached.
law decode_same:
  for +x: M.Board
  for +y: M.Board
  for +hs: {M.same(x, y) == True{} : Bool}
  {M.decode(x) == M.decode(y) : G.Board}

def decode_same(x, y, hs):
  match x y:
    case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, r1} M.Board{+p, +q, +r, +s, +t, +u, +v, +w, +k, +l, r2}:
      +c0 = col_eq(a, p, MC.and_l(M.col_same(a, p), Bool.and(M.col_same(b, q), Bool.and(M.col_same(c, r), Bool.and(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))))))))), hs))
      +n1 = MC.and_r(M.col_same(a, p), Bool.and(M.col_same(b, q), Bool.and(M.col_same(c, r), Bool.and(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))))))))), hs)
      +c1 = col_eq(b, q, MC.and_l(M.col_same(b, q), Bool.and(M.col_same(c, r), Bool.and(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)))))))), n1))
      +n2 = MC.and_r(M.col_same(b, q), Bool.and(M.col_same(c, r), Bool.and(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)))))))), n1)
      +c2 = col_eq(c, r, MC.and_l(M.col_same(c, r), Bool.and(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))))))), n2))
      +n3 = MC.and_r(M.col_same(c, r), Bool.and(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))))))), n2)
      +c3 = col_eq(d, s, MC.and_l(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)))))), n3))
      +n4 = MC.and_r(M.col_same(d, s), Bool.and(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)))))), n3)
      +c4 = col_eq(e, t, MC.and_l(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))))), n4))
      +n5 = MC.and_r(M.col_same(e, t), Bool.and(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))))), n4)
      +c5 = col_eq(f, u, MC.and_l(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)))), n5))
      +n6 = MC.and_r(M.col_same(f, u), Bool.and(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)))), n5)
      +c6 = col_eq(g, v, MC.and_l(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))), n6))
      +n7 = MC.and_r(M.col_same(g, v), Bool.and(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l))), n6)
      +c7 = col_eq(h, w, MC.and_l(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)), n7))
      +n8 = MC.and_r(M.col_same(h, w), Bool.and(M.col_same(i, k), M.col_same(j, l)), n7)
      +c8 = col_eq(i, k, MC.and_l(M.col_same(i, k), M.col_same(j, l), n8))
      +n9 = MC.and_r(M.col_same(i, k), M.col_same(j, l), n8)
      +c9 = col_eq(j, l, n9)
      %c0 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(_), M.word(q), M.word(r), M.word(s), M.word(t), M.word(u), M.word(v), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c1 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(_), M.word(r), M.word(s), M.word(t), M.word(u), M.word(v), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c2 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(_), M.word(s), M.word(t), M.word(u), M.word(v), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c3 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(_), M.word(t), M.word(u), M.word(v), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c4 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(_), M.word(u), M.word(v), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c5 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(_), M.word(v), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c6 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(_), M.word(w), M.word(k), M.word(l)} : G.Board}
      %c7 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(_), M.word(k), M.word(l)} : G.Board}
      %c8 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(_), M.word(l)} : G.Board}
      %c9 : {G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(j)} == G.Board{M.word(a), M.word(b), M.word(c), M.word(d), M.word(e), M.word(f), M.word(g), M.word(h), M.word(i), M.word(_)} : G.Board}
      {==}

# ---------------------------------------------------------------------------
# The memo trie.

def is_some(m: Maybe<&2, M.Board>) -> Bool:
  match m:
    case Some{x}: True{}
    case None{}: False{}

def from_some(m: Maybe<&2, M.Board>, d: M.Board) -> M.Board:
  match m:
    case Some{x}: x
    case None{}: d

def none_some(-old: M.Board, e: {None{} == Some{old} : Maybe<&2, M.Board>}) -> Empty:
  A.false_true(Equal.cong(Maybe<&2, M.Board>, Bool, m => is_some(m), None{}, Some{old}, e))

def won_move(~inv: G.Board -> Bool, +key: +List<Bool>, -x: M.Board, -y: M.Board, e: {x == y : M.Board}, w: Won(~inv, key, x)) -> Won(~inv, key, y):
  %e : Won(~inv, key, _)
  w

def nth_sound(~inv: G.Board -> Bool, slot: Nat, boards: +List<M.Board>, +key: +List<Bool>, aw: AllWon(~inv, key, boards), +old: M.Board,
  e: {MR.nth(slot, boards) == Some{old} : Maybe<&2, M.Board>}) -> Won(~inv, key, old):
  match slot boards:
    case _ Nil{}: Empty.absurd(Won(~inv, key, old), none_some(old, e))
    case 0n Con{+b, rest}:
      (w, more) = aw
      won_move(~inv, key, b, old, Equal.cong(Maybe<&2, M.Board>, M.Board, m => from_some(m, b), Some{b}, Some{old}, e), w)
    case 1n+ +p Con{b, +rest}:
      (w, more) = aw
      nth_sound(~inv, p, rest, key, more, old, e)

# Guarantees: a board the memo returns for a key and slot wins from that key, when every memo entry does.
# Why it matters: a memo hit is a completed win of the same remaining bag.
law find_sound:
  for ~inv: G.Board -> Bool
  for key: +List<Bool>
  for +slot: Nat
  for memo: MR.Memo
  for +path: +List<Bool>
  for tr: Tr(~inv, path, memo)
  for +old: M.Board
  for e: {MR.find(key, slot, memo) == Some{old} : Maybe<&2, M.Board>}
  Won(~inv, revapp(path, key), old)

def find_sound(inv, key, slot, memo, path, tr, old, e):
  match key memo:
    case Nil{} MR.Blank{}: Empty.absurd(Won(~inv, revapp(path, []), old), none_some(old, e))
    case Nil{} MR.Bucket{boards}: nth_sound(~inv, slot, boards, revapp(path, []), tr, old, e)
    case Nil{} MR.Fork{no, yes}: Empty.absurd(Won(~inv, revapp(path, []), old), none_some(old, e))
    case Con{False{}, rest} MR.Blank{}: Empty.absurd(Won(~inv, revapp(path, Con{False{}, rest}), old), none_some(old, e))
    case Con{False{}, rest} MR.Bucket{boards}: Empty.absurd(Won(~inv, revapp(path, Con{False{}, rest}), old), none_some(old, e))
    case Con{False{}, +rest} MR.Fork{no, yes}:
      (tn, ty) = tr
      find_sound(~inv, rest, slot, no, Con{False{}, path}, tn, old, e)
    case Con{True{}, rest} MR.Blank{}: Empty.absurd(Won(~inv, revapp(path, Con{True{}, rest}), old), none_some(old, e))
    case Con{True{}, rest} MR.Bucket{boards}: Empty.absurd(Won(~inv, revapp(path, Con{True{}, rest}), old), none_some(old, e))
    case Con{True{}, +rest} MR.Fork{no, yes}:
      (tn, ty) = tr
      find_sound(~inv, rest, slot, yes, Con{True{}, path}, ty, old, e)

# Guarantees: inserting a board that wins from its key into a memo whose entries all win leaves a memo whose entries all win.
# Why it matters: the replay publishes a board only after its own walk proved it.
law insert_sound:
  for ~inv: G.Board -> Bool
  for key: +List<Bool>
  for +board: M.Board
  for memo: MR.Memo
  for +path: +List<Bool>
  for tr: Tr(~inv, path, memo)
  for +w: Won(~inv, revapp(path, key), board)
  Tr(~inv, path, MR.insert(key, board, memo))

def insert_sound(inv, key, board, memo, path, tr, w):
  match key memo:
    case Nil{} MR.Bucket{boards}: (w, tr)
    case Nil{} MR.Blank{}: (w, Unit{})
    case Nil{} MR.Fork{no, yes}: (w, Unit{})
    case Con{False{}, +rest} MR.Fork{no, yes}:
      (tn, ty) = tr
      (insert_sound(~inv, rest, board, no, Con{False{}, path}, tn, w), ty)
    case Con{True{}, +rest} MR.Fork{no, yes}:
      (tn, ty) = tr
      (tn, insert_sound(~inv, rest, board, yes, Con{True{}, path}, ty, w))
    case Con{False{}, +rest} MR.Blank{}: (insert_sound(~inv, rest, board, MR.Blank{}, Con{False{}, path}, Unit{}, w), Unit{})
    case Con{False{}, +rest} MR.Bucket{boards}: (insert_sound(~inv, rest, board, MR.Blank{}, Con{False{}, path}, Unit{}, w), Unit{})
    case Con{True{}, +rest} MR.Blank{}: (Unit{}, insert_sound(~inv, rest, board, MR.Blank{}, Con{True{}, path}, Unit{}, w))
    case Con{True{}, +rest} MR.Bucket{boards}: (Unit{}, insert_sound(~inv, rest, board, MR.Blank{}, Con{True{}, path}, Unit{}, w))

# ---------------------------------------------------------------------------
# Cursors.

# A failed cursor claims nothing; a live one carries a sound memo and the evidence Q.
def Covered(~inv: G.Board -> Bool, -Q: Type, cur: MR.Cur) -> Type:
  match cur:
    case MR.Failed{}: Unit
    case MR.Live{steps, memo}: Tr(~inv, [], memo) & Q

def lift(~inv: G.Board -> Bool, -Q: Type, -V: Type, cur: MR.Cur, given: Covered(~inv, Q, cur), build: Q -> V) -> Covered(~inv, V, cur):
  match cur:
    case MR.Failed{}: Unit{}
    case MR.Live{steps, memo}:
      (tr, q) = given
      (tr, build(q))

def checked_sound(~inv: G.Board -> Bool, -Q: Type, ok: Bool, cur: MR.Cur, given: Covered(~inv, Q, cur)) -> Covered(~inv, Q, MR.checked(ok, cur)):
  match ok:
    case True{}: given
    case False{}: Unit{}

def remember_sound(~inv: G.Board -> Bool, -V: Type, +key: +List<Bool>, +b2: M.Board, cur: MR.Cur,
  cov: Covered(~inv, Won(~inv, key, b2), cur), build: Won(~inv, key, b2) -> V) -> Covered(~inv, V, MR.remember(key, b2, cur)):
  match cur:
    case MR.Failed{}: Unit{}
    case MR.Live{steps, memo}:
      (tr, +w) = cov
      (insert_sound(~inv, key, b2, memo, [], tr, w), build(w))

# ---------------------------------------------------------------------------
# One move of the replay is one move of the game.

def bridge(+b: M.Board, +rem: U32, +piece: G.Piece, m: P.AtlasMove, +live: {M.normal(b) == True{} : Bool}) ->
  {M.decode_out(MR.apply(b, piece, m), rem) == P.play_move(G.Turn{M.decode(b), rem, piece}, m) : G.Outcome}:
  match m:
    case P.AtlasMove{+rot, +col}: PS.model_play_same(b, rem, piece, rot, col, live)

def kept_apply(+b: M.Board, +piece: G.Piece, m: P.AtlasMove, +gd: {MG.good(b) == True{} : Bool}) -> {MG.kept(MR.apply(b, piece, m)) == True{} : Bool}:
  match m:
    case P.AtlasMove{+rot, +col}: MG.model_play_good(b, piece, rot, col, gd)

def played_of(+b: M.Board, +rem: U32, +piece: G.Piece, +m: P.AtlasMove, +live: {M.normal(b) == True{} : Bool}, +b2: M.Board, +lines: Nat,
  eqo: {MR.apply(b, piece, m) == M.MOk{b2, lines} : M.Out}) ->
  {P.play_move(G.Turn{M.decode(b), rem, piece}, m) == G.Played{G.State{M.decode(b2), rem}, lines} : G.Outcome}:
  Equal.trans(G.Outcome, P.play_move(G.Turn{M.decode(b), rem, piece}, m), M.decode_out(MR.apply(b, piece, m), rem), G.Played{G.State{M.decode(b2), rem}, lines},
    Equal.sym(G.Outcome, M.decode_out(MR.apply(b, piece, m), rem), P.play_move(G.Turn{M.decode(b), rem, piece}, m), bridge(b, rem, piece, m, live)),
    Equal.cong(M.Out, G.Outcome, o => M.decode_out(o, rem), MR.apply(b, piece, m), M.MOk{b2, lines}, eqo))

def good_of(+b: M.Board, +piece: G.Piece, +m: P.AtlasMove, +gd: {MG.good(b) == True{} : Bool}, +b2: M.Board, +lines: Nat,
  eqo: {MR.apply(b, piece, m) == M.MOk{b2, lines} : M.Out}) -> {MG.good(b2) == True{} : Bool}:
  %eqo : {MG.kept(_) == True{} : Bool}
  kept_apply(b, piece, m, gd)

def draw_from(~inv: G.Board -> Bool, +d: Nat, +turn: G.Turn, +m: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(turn, m) == G.Played{next, lines} : G.Outcome}, won: Cache.Won(~inv, d, next)) -> Cache.Draw(~inv, d, Some{turn}):
  Every.hit_lift(~F.every_move, ~F.every_move, ~inv, ~Every.every_lists, d, turn, (m, next, lines, played, won), +s => w => w)

def won_at(~inv: G.Board -> Bool, +d: Nat, +key: +List<Bool>, +b2: M.Board, dd: {d == RB.cnt(key) : Nat}, w: Won(~inv, key, b2)) ->
  Cache.Won(~inv, d, G.State{M.decode(b2), RB.kmask(key)}):
  %Equal.sym(Nat, d, RB.cnt(key), dd) : Cache.Won(~inv, _, G.State{M.decode(b2), RB.kmask(key)})
  w

def dr_none(~inv: G.Board -> Bool, +d: Nat, -drawn: Maybe<&2, G.Turn>, e: {drawn == None{} : Maybe<&2, G.Turn>}) -> Cache.Draw(~inv, d, drawn):
  %Equal.sym(Maybe<&2, G.Turn>, drawn, None{}, e) : Cache.Draw(~inv, d, _)
  Every.known_true(~F.every_move, ~inv, d)

def retag(~inv: G.Board -> Bool, -Q: Type, +d: Nat, -drawn: Maybe<&2, G.Turn>, -turn: G.Turn, e: {drawn == Some{turn} : Maybe<&2, G.Turn>},
  pr: Cache.Draw(~inv, d, Some{turn}) & Q) -> Cache.Draw(~inv, d, drawn) & Q:
  (x, qq) = pr
  %Equal.sym(Maybe<&2, G.Turn>, drawn, Some{turn}, e) : Cache.Draw(~inv, d, _) & Q
  (x, qq)

def land_won(~inv: G.Board -> Bool, +bagp: MR.Bag, +b2: M.Board, +em: {MR.is_empty(bagp) == True{} : Bool},
  w0: {F.wins(~F.every_move, ~inv, 0n, G.State{M.decode(b2), 0}) == True{} : Bool}) -> Won(~inv, MR.key(bagp), b2):
  %Equal.sym(Nat, RB.cnt(MR.key(bagp)), 0n, RB.empty_cnt(bagp, em)) : {F.wins(~F.every_move, ~inv, _, G.State{M.decode(b2), RB.kmask(MR.key(bagp))}) == True{} : Bool}
  %Equal.sym(U32, RB.kmask(MR.key(bagp)), 0, RB.empty_mask(bagp, em)) : {F.wins(~F.every_move, ~inv, 0n, G.State{M.decode(b2), _}) == True{} : Bool}
  w0

def won_back(~inv: G.Board -> Bool, +n: Nat, +bag: MR.Bag, +db: G.Board, dc: {1n+n == RB.cnt(MR.key(bag)) : Nat},
  w: {F.wins(~F.every_move, ~inv, 1n+n, G.State{db, RB.kmask(MR.key(bag))}) == True{} : Bool}) ->
  {F.wins(~F.every_move, ~inv, RB.cnt(MR.key(bag)), G.State{db, RB.kmask(MR.key(bag))}) == True{} : Bool}:
  %dc : {F.wins(~F.every_move, ~inv, _, G.State{db, RB.kmask(MR.key(bag))}) == True{} : Bool}
  w

def Children(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, +d: Nat) -> Type:
  @+b2: M.Board -> @+bag2: MR.Bag -> @+steps2: +List<MR.Step> -> @+memo2: MR.Memo -> {MG.good(b2) == True{} : Bool} -> {d == RB.cnt(MR.key(bag2)) : Nat} -> Tr(~inv, [], memo2) -> Covered(~inv, Won(~inv, MR.key(bag2), b2), MR.walk(d, b2, bag2, fam, MR.Live{steps2, memo2}))

def go_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rank: Nat, +col: Nat, +rest: +List<MR.Step>, +memo: MR.Memo, out: M.Out, +eqo: {MR.play(b, piece, rank, col) == out : M.Out}, +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q, rec: Children(~inv, ~fam, ~lands, d)) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.entered(bagp, out, MR.Live{rest, memo}, x1 => x2 => x3 => MR.walk(d, x1, x2, fam, x3))):
  match out:
    case M.MOk{+b2, +lines}:
      +gd2 = good_of(b, piece, R.choice(piece, rank, col), gd, b2, lines, eqo)
      +pl = played_of(b, RB.kmask(MR.key(bagp)), piece, R.choice(piece, rank, col), MG.good_normal(b, gd), b2, lines, eqo)
      remember_sound(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.key(bagp), b2, MR.checked(Bool.not(MR.is_empty(bagp)), MR.walk(d, b2, bagp, fam, MR.Live{rest, memo})),
        checked_sound(~inv, Won(~inv, MR.key(bagp), b2), Bool.not(MR.is_empty(bagp)), MR.walk(d, b2, bagp, fam, MR.Live{rest, memo}), rec(b2, bagp, rest, memo, gd2, dd, tr)),
        w => (draw_from(~inv, d, G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}, R.choice(piece, rank, col), G.State{M.decode(b2), RB.kmask(MR.key(bagp))}, lines, pl, won_at(~inv, d, MR.key(bagp), b2, dd, w)), q))
    case M.MBad{}: Unit{}
    case M.MLost{}: Unit{}

def won_dec(~inv: G.Board -> Bool, +key: +List<Bool>, -x: M.Board, -y: M.Board, ed: {M.decode(x) == M.decode(y) : G.Board}, w: Won(~inv, key, x)) -> Won(~inv, key, y):
  %ed : {F.wins(~F.every_move, ~inv, RB.cnt(key), G.State{_, RB.kmask(key)}) == True{} : Bool}
  w

def same_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rank: Nat, +col: Nat, +rest: +List<MR.Step>, +memo: MR.Memo, +b2: M.Board, +lines: Nat, +old: M.Board, s: Bool, es: {M.same(old, b2) == s : Bool},
  +eqo: {MR.play(b, piece, rank, col) == M.MOk{b2, lines} : M.Out}, wo: Won(~inv, MR.key(bagp), old), +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.checked(s, MR.Live{rest, memo})):
  match s:
    case True{}:
      (tr, (draw_from(~inv, d, G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}, R.choice(piece, rank, col), G.State{M.decode(b2), RB.kmask(MR.key(bagp))}, lines, played_of(b, RB.kmask(MR.key(bagp)), piece, R.choice(piece, rank, col), MG.good_normal(b, gd), b2, lines, eqo),
        won_at(~inv, d, MR.key(bagp), b2, dd, won_dec(~inv, MR.key(bagp), old, b2, decode_same(old, b2, es), wo))), q))
    case False{}: Unit{}

def found_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rank: Nat, +col: Nat, +rest: +List<MR.Step>, +memo: MR.Memo, +b2: M.Board, +lines: Nat, +slot: Nat, found: Maybe<&2, M.Board>,
  eqf: {MR.find(MR.key(bagp), slot, memo) == found : Maybe<&2, M.Board>},
  +eqo: {MR.play(b, piece, rank, col) == M.MOk{b2, lines} : M.Out}, +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.matched(found, b2, MR.Live{rest, memo})):
  match found:
    case Some{+old}:
      same_sound(~inv, ~fam, ~lands, Q, d, b, piece, bagp, rank, col, rest, memo, b2, lines, old, M.same(old, b2), {==}, eqo,
        find_sound(~inv, MR.key(bagp), slot, memo, [], tr, old, eqf), gd, dd, tr, q)
    case None{}: Unit{}

def hit_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rank: Nat, +col: Nat, +rest: +List<MR.Step>, +memo: MR.Memo, +slot: Nat, out: M.Out, +eqo: {MR.play(b, piece, rank, col) == out : M.Out}, +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.recalled(bagp, out, slot, MR.Live{rest, memo})):
  match out:
    case M.MOk{+b2, +lines}:
      found_sound(~inv, ~fam, ~lands, Q, d, b, piece, bagp, rank, col, rest, memo, b2, lines, slot, MR.find(MR.key(bagp), slot, memo), {==}, eqo, gd, dd, tr, q)
    case M.MBad{}: Unit{}
    case M.MLost{}: Unit{}

def land_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rank: Nat, +col: Nat, +rest: +List<MR.Step>, +memo: MR.Memo, +b2: M.Board, +lines: Nat, ok: Bool, +eok: {Bool.and(MR.is_empty(bagp), MR.member(b2, fam)) == ok : Bool},
  +eqo: {MR.play(b, piece, rank, col) == M.MOk{b2, lines} : M.Out}, +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.checked(ok, MR.Live{rest, memo})):
  match ok:
    case True{}:
      +gd2 = good_of(b, piece, R.choice(piece, rank, col), gd, b2, lines, eqo)
      +em = MC.and_l(MR.is_empty(bagp), MR.member(b2, fam), eok)
      +w0 = MGR.and_tt(P.node_valid(G.State{M.decode(b2), 0}), Bool.and(U32.is_zero(0), inv(M.decode(b2))),
        valid_good(b2, gd2, 0, {==}), lands(b2, gd2, MC.and_r(MR.is_empty(bagp), MR.member(b2, fam), eok)))
      (tr, (draw_from(~inv, d, G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}, R.choice(piece, rank, col), G.State{M.decode(b2), RB.kmask(MR.key(bagp))}, lines, played_of(b, RB.kmask(MR.key(bagp)), piece, R.choice(piece, rank, col), MG.good_normal(b, gd), b2, lines, eqo),
        won_at(~inv, d, MR.key(bagp), b2, dd, land_won(~inv, bagp, b2, em, w0))), q))
    case False{}: Unit{}

def end_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rank: Nat, +col: Nat, +rest: +List<MR.Step>, +memo: MR.Memo, out: M.Out, +eqo: {MR.play(b, piece, rank, col) == out : M.Out}, +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.landed(bagp, out, fam, MR.Live{rest, memo})):
  match out:
    case M.MOk{+b2, +lines}:
      land_sound(~inv, ~fam, ~lands, Q, d, b, piece, bagp, rank, col, rest, memo, b2, lines, Bool.and(MR.is_empty(bagp), MR.member(b2, fam)), {==}, eqo, gd, dd, tr, q)
    case M.MBad{}: Unit{}
    case M.MLost{}: Unit{}

def act_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, step: MR.Step, +d: Nat, +b: M.Board, +piece: G.Piece, +bagp: MR.Bag, +rest: +List<MR.Step>, +memo: MR.Memo, +gd: {MG.good(b) == True{} : Bool}, +dd: {d == RB.cnt(MR.key(bagp)) : Nat}, +tr: Tr(~inv, [], memo), q: Q, rec: Children(~inv, ~fam, ~lands, d)) ->
  Covered(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(bagp)), piece}}) & Q, MR.act(step, b, piece, bagp, fam, MR.Live{rest, memo}, x1 => x2 => x3 => MR.walk(d, x1, x2, fam, x3))):
  match step:
    case MR.Go{+rank, +col}: go_sound(~inv, ~fam, ~lands, Q, d, b, piece, bagp, rank, col, rest, memo, MR.play(b, piece, rank, col), {==}, gd, dd, tr, q, rec)
    case MR.Hit{+rank, +col, +slot}: hit_sound(~inv, ~fam, ~lands, Q, d, b, piece, bagp, rank, col, rest, memo, slot, MR.play(b, piece, rank, col), {==}, gd, dd, tr, q)
    case MR.End{+rank, +col}: end_sound(~inv, ~fam, ~lands, Q, d, b, piece, bagp, rank, col, rest, memo, MR.play(b, piece, rank, col), {==}, gd, dd, tr, q)

def turn_sound(~inv: G.Board -> Bool, ~fam: MR.Fam, ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}, -Q: Type, here: Bool, +d: Nat, +b: M.Board, +piece: G.Piece, +bag: MR.Bag, cur: MR.Cur, +gd: {MG.good(b) == True{} : Bool},
  eqd: {G.draw(G.State{M.decode(b), RB.kmask(MR.key(bag))}, piece) == Bool.pick(Maybe<&2, G.Turn>, here, Some{G.Turn{M.decode(b), RB.kmask(MR.key(MR.remove(piece, bag))), piece}}, None{}) : Maybe<&2, G.Turn>},
  dct: {here == True{} : Bool} -> {d == RB.cnt(MR.key(MR.remove(piece, bag))) : Nat},
  before: Covered(~inv, Q, cur), rec: Children(~inv, ~fam, ~lands, d)) ->
  Covered(~inv, Cache.Draw(~inv, d, G.draw(G.State{M.decode(b), RB.kmask(MR.key(bag))}, piece)) & Q, MR.turn(here, b, piece, bag, fam, cur, x1 => x2 => x3 => MR.walk(d, x1, x2, fam, x3))):
  match here cur:
    case False{} c:
      lift(~inv, Q, Cache.Draw(~inv, d, G.draw(G.State{M.decode(b), RB.kmask(MR.key(bag))}, piece)) & Q, c, before, qq => (dr_none(~inv, d, G.draw(G.State{M.decode(b), RB.kmask(MR.key(bag))}, piece), eqd), qq))
    case True{} MR.Live{Con{+step, +rest}, +memo}:
      (tr, q) = before
      lift(~inv, Cache.Draw(~inv, d, Some{G.Turn{M.decode(b), RB.kmask(MR.key(MR.remove(piece, bag))), piece}}) & Q, Cache.Draw(~inv, d, G.draw(G.State{M.decode(b), RB.kmask(MR.key(bag))}, piece)) & Q,
        MR.act(step, b, piece, MR.remove(piece, bag), fam, MR.Live{rest, memo}, x1 => x2 => x3 => MR.walk(d, x1, x2, fam, x3)),
        act_sound(~inv, ~fam, ~lands, Q, step, d, b, piece, MR.remove(piece, bag), rest, memo, gd, dct({==}), tr, q, rec),
        pr => retag(~inv, Q, d, G.draw(G.State{M.decode(b), RB.kmask(MR.key(bag))}, piece), G.Turn{M.decode(b), RB.kmask(MR.key(MR.remove(piece, bag))), piece}, eqd, pr))
    case True{} MR.Live{Nil{}, memo}: Unit{}
    case True{} MR.Failed{}: Unit{}

def pred(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

def succ_inj(-a: Nat, -b: Nat, e: {1n+a == 1n+b : Nat}) -> {a == b : Nat}:
  Equal.cong(Nat, Nat, v => pred(v), 1n+a, 1n+b, e)

def cnt_rel(+n: Nat, -c: Nat, -c2: Nat, dc: {1n+n == c : Nat}, ec: {c == 1n+c2 : Nat}) -> {n == c2 : Nat}:
  succ_inj(n, c2, Equal.trans(Nat, 1n+n, c, 1n+c2, dc, ec))

# Guarantees: from a good board, a live cursor with a sound memo, and depth equal to the pieces left in the bag, the replay walk either fails or returns a sound memo and the game's win from the node.
# Why it matters: the induction behind `model_replay_wins`; each Go publishes only a proven win, each Hit reads one.
law walk_sound:
  for ~inv: G.Board -> Bool
  for ~fam: MR.Fam
  for ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}
  for d: Nat
  for +b: M.Board
  for +bag: MR.Bag
  for +steps: +List<MR.Step>
  for +memo: MR.Memo
  for +gd: {MG.good(b) == True{} : Bool}
  for +dc: {d == RB.cnt(MR.key(bag)) : Nat}
  for +tr: Tr(~inv, [], memo)
  Covered(~inv, Won(~inv, MR.key(bag), b), MR.walk(d, b, bag, fam, MR.Live{steps, memo}))

def walk_sound(inv, fam, lands, d, b, bag, steps, memo, gd, dc, tr):
  match d bag:
    case 0n _: Unit{}
    case 1n+ +n MR.Bag{+i, +j, +l, +o, +s, +t, +z}:
      +ne = RB.nonempty(MR.Bag{i, j, l, o, s, t, z}, n, dc)
      +c0 = {MR.Live{steps, memo} : MR.Cur}
      -q0 = {Unit : Type}
      w0 = turn_sound(~inv, ~fam, ~lands, q0, i, n, b, G.I{}, MR.Bag{i, j, l, o, s, t, z}, c0, gd, RB.draw_i(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.I{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_i(MR.Bag{i, j, l, o, s, t, z}, e)),
        (tr, Unit{}), +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c1 = {MR.turn(i, b, G.I{}, MR.Bag{i, j, l, o, s, t, z}, fam, c0, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      -q1 = {Cache.Draw(~inv, n, G.draw(G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, G.I{})) & q0 : Type}
      w1 = turn_sound(~inv, ~fam, ~lands, q1, j, n, b, G.J{}, MR.Bag{i, j, l, o, s, t, z}, c1, gd, RB.draw_j(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.J{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_j(MR.Bag{i, j, l, o, s, t, z}, e)),
        w0, +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c2 = {MR.turn(j, b, G.J{}, MR.Bag{i, j, l, o, s, t, z}, fam, c1, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      -q2 = {Cache.Draw(~inv, n, G.draw(G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, G.J{})) & q1 : Type}
      w2 = turn_sound(~inv, ~fam, ~lands, q2, l, n, b, G.L{}, MR.Bag{i, j, l, o, s, t, z}, c2, gd, RB.draw_l(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.L{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_l(MR.Bag{i, j, l, o, s, t, z}, e)),
        w1, +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c3 = {MR.turn(l, b, G.L{}, MR.Bag{i, j, l, o, s, t, z}, fam, c2, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      -q3 = {Cache.Draw(~inv, n, G.draw(G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, G.L{})) & q2 : Type}
      w3 = turn_sound(~inv, ~fam, ~lands, q3, o, n, b, G.O{}, MR.Bag{i, j, l, o, s, t, z}, c3, gd, RB.draw_o(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.O{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_o(MR.Bag{i, j, l, o, s, t, z}, e)),
        w2, +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c4 = {MR.turn(o, b, G.O{}, MR.Bag{i, j, l, o, s, t, z}, fam, c3, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      -q4 = {Cache.Draw(~inv, n, G.draw(G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, G.O{})) & q3 : Type}
      w4 = turn_sound(~inv, ~fam, ~lands, q4, s, n, b, G.S{}, MR.Bag{i, j, l, o, s, t, z}, c4, gd, RB.draw_s(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.S{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_s(MR.Bag{i, j, l, o, s, t, z}, e)),
        w3, +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c5 = {MR.turn(s, b, G.S{}, MR.Bag{i, j, l, o, s, t, z}, fam, c4, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      -q5 = {Cache.Draw(~inv, n, G.draw(G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, G.S{})) & q4 : Type}
      w5 = turn_sound(~inv, ~fam, ~lands, q5, t, n, b, G.T{}, MR.Bag{i, j, l, o, s, t, z}, c5, gd, RB.draw_t(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.T{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_t(MR.Bag{i, j, l, o, s, t, z}, e)),
        w4, +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c6 = {MR.turn(t, b, G.T{}, MR.Bag{i, j, l, o, s, t, z}, fam, c5, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      -q6 = {Cache.Draw(~inv, n, G.draw(G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, G.T{})) & q5 : Type}
      w6 = turn_sound(~inv, ~fam, ~lands, q6, z, n, b, G.Z{}, MR.Bag{i, j, l, o, s, t, z}, c6, gd, RB.draw_z(M.decode(b), MR.Bag{i, j, l, o, s, t, z}, ne),
        e => cnt_rel(n, RB.cnt(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.cnt(MR.key(MR.remove(G.Z{}, MR.Bag{i, j, l, o, s, t, z}))), dc, RB.cnt_z(MR.Bag{i, j, l, o, s, t, z}, e)),
        w5, +b2 => +bag2 => +st2 => +me2 => g2 => d2 => t2 => walk_sound(~inv, ~fam, ~lands, n, b2, bag2, st2, me2, g2, d2, t2))
      +c7 = {MR.turn(z, b, G.Z{}, MR.Bag{i, j, l, o, s, t, z}, fam, c6, x1 => x2 => x3 => MR.walk(n, x1, x2, fam, x3)) : MR.Cur}
      lift(~inv, Cache.Replies(~inv, n, G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}), Won(~inv, MR.key(MR.Bag{i, j, l, o, s, t, z}), b), c7, w6,
        reps => won_back(~inv, n, MR.Bag{i, j, l, o, s, t, z}, M.decode(b), dc, Cache.assemble(~inv, n, G.State{M.decode(b), RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z}))}, valid_good(b, gd, RB.kmask(MR.key(MR.Bag{i, j, l, o, s, t, z})), RB.mask_small(MR.Bag{i, j, l, o, s, t, z})), reps)))

def extract(~inv: G.Board -> Bool, -Q: Type, cur: MR.Cur, cov: Covered(~inv, Q, cur), ok: {MR.done(cur) == True{} : Bool}) -> Q:
  match cur:
    case MR.Failed{}: Empty.absurd(Q, A.false_true(ok))
    case MR.Live{steps, memo}:
      (tr, q) = cov
      q

# Guarantees: if the model replay of a record from a good root succeeds, and every good model board in the family decodes to a board `inv` accepts, then the game wins one whole bag from the decoded root with an exhausted bag, every rotation at every column as candidates, into boards `inv` accepts.
# Why it matters: the premise of `Inv.Step` for one board follows from one cheap model replay; the memo, the move decoder and the model are all checked, not trusted.
law model_replay_wins:
  for ~inv: G.Board -> Bool
  for ~fam: MR.Fam
  for ~lands: @+b: M.Board -> {MG.good(b) == True{} : Bool} -> {MR.member(b, fam) == True{} : Bool} -> {inv(M.decode(b)) == True{} : Bool}
  for +root: M.Board
  for +steps: +List<MR.Step>
  for +start: {MG.good(root) == True{} : Bool}
  for won: {MR.wins(root, steps, fam) == True{} : Bool}
  {F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(root), 0}) == True{} : Bool}

def model_replay_wins(inv, fam, lands, root, steps, start, won):
  +w = extract(~inv, Won(~inv, MR.key(MR.full_bag()), root), MR.walk(7n, root, MR.full_bag(), fam, MR.Live{steps, MR.Blank{}}),
    walk_sound(~inv, ~fam, ~lands, 7n, root, MR.full_bag(), steps, MR.Blank{}, start, {==}, Unit{}), won)
  Equal.trans(Bool, F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(root), 0}), F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(root), RB.kmask(MR.key(MR.full_bag()))}), True{},
    FE.wins_same_draws(~F.every_move, ~inv, 6n, G.State{M.decode(root), 0}, G.State{M.decode(root), RB.kmask(MR.key(MR.full_bag()))},
      {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}), w)

