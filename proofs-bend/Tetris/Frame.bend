# Column projections of a board and the local frame of a placement.
# The laws are in Proofs/Frame.bend.
import Base
import ./Game.bend as G

# Column k of the board, bit 0 the floor. Columns past the right wall read 0.
def col(board: G.Board, k: Nat) -> U32:
  match board k:
    case G.Board{a, b, c, d, e, f, g, h, i, j} 0n: a
    case G.Board{a, b, c, d, e, f, g, h, i, j} 1n: b
    case G.Board{a, b, c, d, e, f, g, h, i, j} 2n: c
    case G.Board{a, b, c, d, e, f, g, h, i, j} 3n: d
    case G.Board{a, b, c, d, e, f, g, h, i, j} 4n: e
    case G.Board{a, b, c, d, e, f, g, h, i, j} 5n: f
    case G.Board{a, b, c, d, e, f, g, h, i, j} 6n: g
    case G.Board{a, b, c, d, e, f, g, h, i, j} 7n: h
    case G.Board{a, b, c, d, e, f, g, h, i, j} 8n: i
    case G.Board{a, b, c, d, e, f, g, h, i, j} 9n: j
    case _ _: 0

# Field i of a four-column window; fields past 3 read 0.
def field(window: G.Window4, i: Nat) -> U32:
  match window i:
    case G.Window4{a, b, c, d} 0n: a
    case G.Window4{a, b, c, d} 1n: b
    case G.Window4{a, b, c, d} 2n: c
    case G.Window4{a, b, c, d} 3n: d
    case _ _: 0

# Column k lies outside the columns column .. column + width - 1.
def outside(+column: Nat, width: Nat, +k: Nat) -> Bool:
  Bool.or(Nat.is_lt(k, column), Nat.is_le(Nat.add(column, width), k))

# The part of a window that `put_window` stores: fields past the right wall
# are dropped, and a column past 9 stores nothing.
def clip(column: Nat, window: G.Window4) -> G.Window4:
  match column window:
    case 0n w: w
    case 1n w: w
    case 2n w: w
    case 3n w: w
    case 4n w: w
    case 5n w: w
    case 6n w: w
    case 7n G.Window4{a, b, c, d}: G.Window4{a, b, c, 0}
    case 8n G.Window4{a, b, c, d}: G.Window4{a, b, 0, 0}
    case 9n G.Window4{a, b, c, d}: G.Window4{a, 0, 0, 0}
    case _ _: G.Window4{0, 0, 0, 0}

# Field `i` of `left` equals field `i` of `right` when `width <= i`.
def keep_if(same: Bool, left: U32, right: U32) -> Type:
  match same:
    case True{}: {left == right : U32}
    case False{}: Unit

def keep(width: Nat, +i: Nat, +left: G.Window4, +right: G.Window4) -> Type:
  keep_if(Nat.is_le(width, i), field(left, i), field(right, i))

# Two windows agree on every field from `width` on.
def Keeps(+width: Nat, +left: G.Window4, +right: G.Window4) -> Type:
  keep(width, 0n, left, right) & keep(width, 1n, left, right) &
  keep(width, 2n, left, right) & keep(width, 3n, left, right)

# The cells a shape has in window fields at or past its width.
def tail_cells(shape: G.Shape) -> U32:
  G.Shape{p, q, r, s, width} = shape
  match width:
    case 0n: U32.or(U32.or(U32.or(G.packed_cells(p), G.packed_cells(q)), G.packed_cells(r)), G.packed_cells(s))
    case 1n: U32.or(U32.or(G.packed_cells(q), G.packed_cells(r)), G.packed_cells(s))
    case 2n: U32.or(G.packed_cells(r), G.packed_cells(s))
    case 3n: G.packed_cells(s)
    case _: 0

# The board a played outcome carries, or `fallback` for any other outcome.
def played_board(outcome: G.Outcome, fallback: G.Board) -> G.Board:
  match outcome:
    case G.Invalid{}: fallback
    case G.TopOut{}: fallback
    case G.Played{state, lines}:
      G.State{board, remaining} = state
      board
