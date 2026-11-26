# Fixed standard variant: 20x10, hard drop, no hold, no future-piece input.
# Public interface: init(), draw(state, piece), play(turn, rotation, column).
# The environment chooses an available piece before the policy chooses a move.
import Base

# Order and geometry follow crates/tetris-game/src/tetris.rs.
type Piece is Data:
  O{}
  I{}
  S{}
  Z{}
  T{}
  L{}
  J{}

type Rotation is Data:
  R0{}
  R90{}
  R180{}
  R270{}

# Ten native words; bit 0 is the floor. Bits 20..31 retain overflow until clear.
type Board is Data:
  Board{a: U32, b: U32, c: U32, d: U32, e: U32,
        f: U32, g: U32, h: U32, i: U32, j: U32}

# remaining uses bits 0..6. Zero refills at the NEXT draw.
type State is Data:
  State{board: Board, remaining: U32}

type Turn is Data:
  Turn{board: Board, remaining: U32, current: Piece}

type Outcome is Data:
  Invalid{}
  TopOut{}
  Played{state: State, lines: Nat}

# Internal shape: high four bits are cells, low two bits are the bottom offset.
type Shape is Data:
  Shape{a: U32, b: U32, c: U32, d: U32, width: Nat}

type Window4 is Data:
  Window4{a: U32, b: U32, c: U32, d: U32}


def rows() -> Nat:
  20n

def cols() -> Nat:
  10n

def piece_count() -> Nat:
  7n

def pieces() -> +List<Piece>:
  [O{}, I{}, S{}, Z{}, T{}, L{}, J{}]

def empty() -> Board:
  Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}

def init() -> State:
  State{empty(), 127}

def piece_mask(piece: Piece) -> U32:
  match piece:
    case O{}: 1
    case I{}: 2
    case S{}: 4
    case Z{}: 8
    case T{}: 16
    case L{}: 32
    case J{}: 64

def refill(mask: U32, exhausted: Bool) -> U32:
  match exhausted:
    case True{}: 127
    case False{}: mask

def available(+mask: U32, piece: Piece) -> Bool:
  U32.is_ne(U32.and(refill(mask, U32.is_zero(mask)), piece_mask(piece)), 0)

def draw_if(board: Board, mask: U32, +piece: Piece, allowed: Bool) -> Maybe<&2, Turn>:
  match allowed:
    case False{}: None{}
    case True{}:
      Some{Turn{board, U32.and(mask, U32.not(piece_mask(piece))), piece}}

# None rejects a piece already consumed from this bag. No RNG or hidden order.
def draw(state: State, +piece: Piece) -> Maybe<&2, Turn>:
  State{board, +remaining} = state
  +mask = refill(remaining, U32.is_zero(remaining))
  draw_if(board, mask, piece, available(mask, piece))

# Geometry names; masks are already aligned for the drop, offsets occupy unused low bits.
def col_1000() -> U32:
  2147483651

def col_1100() -> U32:
  3221225474

def col_0100() -> U32:
  1073741826

def col_1111() -> U32:
  4026531840

def col_0110() -> U32:
  1610612737

def col_1110() -> U32:
  3758096385

def col_0010() -> U32:
  536870913

def shape(piece: Piece, rotation: Rotation) -> Shape:
  match piece rotation:
    case O{} _:
      Shape{col_1100(), col_1100(), 0, 0, 2n}
    case I{} R0{}:
      Shape{col_1000(), col_1000(), col_1000(), col_1000(), 4n}
    case I{} R90{}:
      Shape{col_1111(), 0, 0, 0, 1n}
    case I{} R180{}:
      Shape{col_1000(), col_1000(), col_1000(), col_1000(), 4n}
    case I{} R270{}:
      Shape{col_1111(), 0, 0, 0, 1n}
    case S{} R0{}:
      Shape{col_0100(), col_1100(), col_1000(), 0, 3n}
    case S{} R90{}:
      Shape{col_1100(), col_0110(), 0, 0, 2n}
    case S{} R180{}:
      Shape{col_0100(), col_1100(), col_1000(), 0, 3n}
    case S{} R270{}:
      Shape{col_1100(), col_0110(), 0, 0, 2n}
    case Z{} R0{}:
      Shape{col_1000(), col_1100(), col_0100(), 0, 3n}
    case Z{} R90{}:
      Shape{col_0110(), col_1100(), 0, 0, 2n}
    case Z{} R180{}:
      Shape{col_1000(), col_1100(), col_0100(), 0, 3n}
    case Z{} R270{}:
      Shape{col_0110(), col_1100(), 0, 0, 2n}
    case T{} R0{}:
      Shape{col_1000(), col_1100(), col_1000(), 0, 3n}
    case T{} R90{}:
      Shape{col_0100(), col_1110(), 0, 0, 2n}
    case T{} R180{}:
      Shape{col_0100(), col_1100(), col_0100(), 0, 3n}
    case T{} R270{}:
      Shape{col_1110(), col_0100(), 0, 0, 2n}
    case L{} R0{}:
      Shape{col_0100(), col_0100(), col_1100(), 0, 3n}
    case L{} R90{}:
      Shape{col_1110(), col_0010(), 0, 0, 2n}
    case L{} R180{}:
      Shape{col_1100(), col_1000(), col_1000(), 0, 3n}
    case L{} R270{}:
      Shape{col_1000(), col_1110(), 0, 0, 2n}
    case J{} R0{}:
      Shape{col_1100(), col_0100(), col_0100(), 0, 3n}
    case J{} R90{}:
      Shape{col_0010(), col_1110(), 0, 0, 2n}
    case J{} R180{}:
      Shape{col_1000(), col_1000(), col_1100(), 0, 3n}
    case J{} R270{}:
      Shape{col_1110(), col_1000(), 0, 0, 2n}

def height_if(bits: U32, zero: Bool) -> Nat:
  match zero:
    case True{}: 0n
    case False{}: 1n+U32.log2(bits)

def height(+bits: U32) -> Nat:
  height_if(bits, U32.is_zero(bits))

def nibble(column: U32) -> U32:
  U32.shrn(column, 28n)

def packed_cells(column: U32) -> U32:
  U32.and(column, 4026531840)

def bottom(column: U32) -> Nat:
  U32.to_nat(U32.and(column, 3))

def distance_if(shape: U32, bits: U32, zero: Bool) -> Nat:
  match zero:
    case True{}: 32n
    case False{}: Nat.sub(28n+bottom(shape), height(bits))

# Called only on live boards (each column height <= 20).
def distance(+shape: U32, bits: U32) -> Nat:
  distance_if(shape, bits, U32.is_zero(shape))

def read_window(column: Nat, board: Board) -> Window4:
  match column board:
    case 0n Board{a, b, c, d, e, f, g, h, i, j}: Window4{a, b, c, d}
    case 1n Board{a, b, c, d, e, f, g, h, i, j}: Window4{b, c, d, e}
    case 2n Board{a, b, c, d, e, f, g, h, i, j}: Window4{c, d, e, f}
    case 3n Board{a, b, c, d, e, f, g, h, i, j}: Window4{d, e, f, g}
    case 4n Board{a, b, c, d, e, f, g, h, i, j}: Window4{e, f, g, h}
    case 5n Board{a, b, c, d, e, f, g, h, i, j}: Window4{f, g, h, i}
    case 6n Board{a, b, c, d, e, f, g, h, i, j}: Window4{g, h, i, j}
    case 7n Board{a, b, c, d, e, f, g, h, i, j}: Window4{h, i, j, 0}
    case 8n Board{a, b, c, d, e, f, g, h, i, j}: Window4{i, j, 0, 0}
    case 9n Board{a, b, c, d, e, f, g, h, i, j}: Window4{j, 0, 0, 0}
    case _ _: Window4{0, 0, 0, 0}

def place_window(window: Window4, shape: Shape) -> Window4:
  match window shape:
    case Window4{+a, +b, +c, +d} Shape{+p, +q, +r, +s, width}:
      +shift = Nat.min(Nat.min(distance(p, a), distance(q, b)),
                       Nat.min(distance(r, c), distance(s, d)))
      Window4{U32.or(a, U32.shrn(packed_cells(p), shift)),
             U32.or(b, U32.shrn(packed_cells(q), shift)),
             U32.or(c, U32.shrn(packed_cells(r), shift)),
             U32.or(d, U32.shrn(packed_cells(s), shift))}

# Width validation ensures clipped fields past the right wall are unoccupied.
def put_window(column: Nat, board: Board, window: Window4) -> Board:
  match column board window:
    case 0n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{p, q, r, s, e, f, g, h, i, j}
    case 1n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, p, q, r, s, f, g, h, i, j}
    case 2n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, p, q, r, s, g, h, i, j}
    case 3n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, p, q, r, s, h, i, j}
    case 4n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, d, p, q, r, s, i, j}
    case 5n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, d, e, p, q, r, s, j}
    case 6n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, d, e, f, p, q, r, s}
    case 7n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, d, e, f, g, p, q, r}
    case 8n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, d, e, f, g, h, p, q}
    case 9n Board{a, b, c, d, e, f, g, h, i, j} Window4{p, q, r, s}:
      Board{a, b, c, d, e, f, g, h, i, p}
    case _ b _: b

def merge(+board: Board, shape: Shape, +column: Nat) -> Board:
  put_window(column, board, place_window(read_window(column, board), shape))

def full_rows(board: Board) -> U32:
  Board{a, b, c, d, e, f, g, h, i, j} = board
  U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a, b), c), d), e), f), g), h), i), j)

def collapse_col(+bits: U32, +keep: U32) -> U32:
  U32.or(U32.and(bits, keep), U32.and(U32.shr(bits), U32.not(keep)))

def collapse(board: Board, +keep: U32) -> Board:
  Board{a, b, c, d, e, f, g, h, i, j} = board
  Board{collapse_col(a, keep), collapse_col(b, keep), collapse_col(c, keep), collapse_col(d, keep), collapse_col(e, keep), collapse_col(f, keep), collapse_col(g, keep), collapse_col(h, keep), collapse_col(i, keep), collapse_col(j, keep)}

# At most four rows can be completed by a tetromino from a normalized board.
# The shrinking fuel makes termination explicit to the proof checker.
def clear(fuel: Nat, +mask: U32, board: Board, count: Nat, done: Bool) -> Board & Nat:
  match fuel done:
    case 0n _: (board, count)
    case 1n+p True{}: (board, count)
    case 1n+p False{}:
      +keep = U32.sub(U32.shln(1, U32.ctz(mask)), 1)
      +next = collapse_col(mask, keep)
      clear(p, next, collapse(board, keep), 1n+count, U32.is_zero(next))

def is_lost(board: Board) -> Bool:
  Board{a, b, c, d, e, f, g, h, i, j} = board
  U32.is_ne(U32.shrn(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a, b), c), d), e), f), g), h), i), j), 20n), 0)

def finish_if(board: Board, remaining: U32, count: Nat, lost: Bool) -> Outcome:
  match lost:
    case True{}: TopOut{}
    case False{}: Played{State{board, remaining}, count}

def finish(remaining: U32, cleared: Board & Nat) -> Outcome:
  (+board, count) = cleared
  finish_if(board, remaining, count, is_lost(board))

def play_if(board: Board, remaining: U32, shape: Shape, column: Nat, valid: Bool) -> Outcome:
  match valid:
    case False{}: Invalid{}
    case True{}:
      +placed = merge(board, shape, column)
      +mask = full_rows(placed)
      finish(remaining, clear(4n, mask, placed, 0n, U32.is_zero(mask)))

# Only a rotation and column are chosen AFTER seeing current. No hold/lookahead.
# Input contract: a Turn from draw and previously Played states, starting at init.
# TopOut carries no successor: terminal play stops here. Invalid is not a loss.
def play_shape(board: Board, remaining: U32, s: Shape, +column: Nat) -> Outcome:
  Shape{a, b, c, d, +width} = s
  play_if(board, remaining, Shape{a, b, c, d, width}, column,
          Nat.is_le(column, Nat.sub(10n, width)))

def play(turn: Turn, rotation: Rotation, column: Nat) -> Outcome:
  Turn{board, remaining, current} = turn
  play_shape(board, remaining, shape(current, rotation), column)
