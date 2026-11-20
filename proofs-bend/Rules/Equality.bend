import Base
import ../Tetris/Game.bend as G

def word_same(n: Nat, left: Word(n), right: Word(n)) -> Bool:
  match n:
    case 0n: True{}
    case 1n+p:
      match left right:
        case WCon{False{}, a} WCon{False{}, b}: word_same(p, a, b)
        case WCon{True{}, a} WCon{True{}, b}: word_same(p, a, b)
        case _ _: False{}

def column_same(left: U32, right: U32) -> Bool:
  U32{a} = left
  U32{b} = right
  word_same(32n, a, b)

def board_same(left: G.Board, right: G.Board) -> Bool:
  G.Board{a, b, c, d, e, f, g, h, i, j} = left
  G.Board{p, q, r, s, t, u, v, w, x, y} = right
  Bool.and(column_same(a, p), Bool.and(column_same(b, q), Bool.and(column_same(c, r), Bool.and(column_same(d, s), Bool.and(column_same(e, t), Bool.and(column_same(f, u), Bool.and(column_same(g, v), Bool.and(column_same(h, w), Bool.and(column_same(i, x), Bool.and(column_same(j, y), True{}))))))))))

def state_same(left: G.State, right: G.State) -> Bool:
  G.State{a, am} = left
  G.State{b, bm} = right
  Bool.and(board_same(a, b), column_same(am, bm))
