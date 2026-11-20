import Base
import ../Tetris/Game.bend as G

# Proof-facing observation of the common shift in the actual window placement.
def landing_shift(window: G.Window4, shape: G.Shape) -> Nat:
  G.Window4{a, b, c, d} = window
  G.Shape{p, q, r, s, width} = shape
  Nat.min(Nat.min(G.distance(p, a), G.distance(q, b)), Nat.min(G.distance(r, c), G.distance(s, d)))

def band(window: G.Window4, shape: G.Shape) -> U32:
  U32.shrn(4026531840, landing_shift(window, shape))

def merge_band(board: G.Board, shape: G.Shape, column: Nat) -> U32:
  band(G.read_window(column, board), shape)

def mask_window(window: G.Window4, +mask: U32) -> G.Window4:
  G.Window4{a, b, c, d} = window
  G.Window4{U32.and(a, mask), U32.and(b, mask), U32.and(c, mask), U32.and(d, mask)}

def mask_board(board: G.Board, +mask: U32) -> G.Board:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  G.Board{U32.and(a, mask), U32.and(b, mask), U32.and(c, mask), U32.and(d, mask),
    U32.and(e, mask), U32.and(f, mask), U32.and(g, mask), U32.and(h, mask), U32.and(i, mask), U32.and(j, mask)}
