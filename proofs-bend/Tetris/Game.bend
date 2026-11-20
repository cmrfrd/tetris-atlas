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

# Internal four-column shape, aligned to the TOP of a four-row window.
type Shape is Data:
  Shape{a: U32, b: U32, c: U32, d: U32, width: Nat}

def rows() -> Nat:
  20n

def cols() -> Nat:
  10n

def piece_count() -> Nat:
  7n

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

def draw_if(board: Board, +mask: U32, +piece: Piece, allowed: Bool) -> Maybe<&2, Turn>:
  match allowed:
    case False{}: None{}
    case True{}:
      Some{Turn{board, U32.and(mask, U32.not(piece_mask(piece))), piece}}

# None rejects a piece already consumed from this bag. No RNG or hidden order.
def draw(state: State, +piece: Piece) -> Maybe<&2, Turn>:
  State{board, +remaining} = state
  +mask = refill(remaining, U32.is_zero(remaining))
  draw_if(board, mask, piece, available(mask, piece))

def shape(piece: Piece, rotation: Rotation) -> Shape:
  match piece rotation:
    case O{} R0{}:
      Shape{12, 12, 0, 0, 2n}
    case O{} R90{}:
      Shape{12, 12, 0, 0, 2n}
    case O{} R180{}:
      Shape{12, 12, 0, 0, 2n}
    case O{} R270{}:
      Shape{12, 12, 0, 0, 2n}
    case I{} R0{}:
      Shape{8, 8, 8, 8, 4n}
    case I{} R90{}:
      Shape{15, 0, 0, 0, 1n}
    case I{} R180{}:
      Shape{8, 8, 8, 8, 4n}
    case I{} R270{}:
      Shape{15, 0, 0, 0, 1n}
    case S{} R0{}:
      Shape{4, 12, 8, 0, 3n}
    case S{} R90{}:
      Shape{12, 6, 0, 0, 2n}
    case S{} R180{}:
      Shape{4, 12, 8, 0, 3n}
    case S{} R270{}:
      Shape{12, 6, 0, 0, 2n}
    case Z{} R0{}:
      Shape{8, 12, 4, 0, 3n}
    case Z{} R90{}:
      Shape{6, 12, 0, 0, 2n}
    case Z{} R180{}:
      Shape{8, 12, 4, 0, 3n}
    case Z{} R270{}:
      Shape{6, 12, 0, 0, 2n}
    case T{} R0{}:
      Shape{8, 12, 8, 0, 3n}
    case T{} R90{}:
      Shape{4, 14, 0, 0, 2n}
    case T{} R180{}:
      Shape{4, 12, 4, 0, 3n}
    case T{} R270{}:
      Shape{14, 4, 0, 0, 2n}
    case L{} R0{}:
      Shape{4, 4, 12, 0, 3n}
    case L{} R90{}:
      Shape{14, 2, 0, 0, 2n}
    case L{} R180{}:
      Shape{12, 8, 8, 0, 3n}
    case L{} R270{}:
      Shape{8, 14, 0, 0, 2n}
    case J{} R0{}:
      Shape{12, 4, 4, 0, 3n}
    case J{} R90{}:
      Shape{2, 14, 0, 0, 2n}
    case J{} R180{}:
      Shape{8, 8, 12, 0, 3n}
    case J{} R270{}:
      Shape{14, 8, 0, 0, 2n}

def get(column: Nat, board: Board) -> U32:
  match column board:
    case 0n Board{a, b, c, d, e, f, g, h, i, j}: a
    case 1n Board{a, b, c, d, e, f, g, h, i, j}: b
    case 2n Board{a, b, c, d, e, f, g, h, i, j}: c
    case 3n Board{a, b, c, d, e, f, g, h, i, j}: d
    case 4n Board{a, b, c, d, e, f, g, h, i, j}: e
    case 5n Board{a, b, c, d, e, f, g, h, i, j}: f
    case 6n Board{a, b, c, d, e, f, g, h, i, j}: g
    case 7n Board{a, b, c, d, e, f, g, h, i, j}: h
    case 8n Board{a, b, c, d, e, f, g, h, i, j}: i
    case 9n Board{a, b, c, d, e, f, g, h, i, j}: j
    case _ _: 0

def shape_col(column: Nat, shape: Shape) -> U32:
  match column shape:
    case 0n Shape{a, b, c, d, width}: a
    case 1n Shape{a, b, c, d, width}: b
    case 2n Shape{a, b, c, d, width}: c
    case 3n Shape{a, b, c, d, width}: d
    case _ _: 0

def height_if(bits: U32, zero: Bool) -> Nat:
  match zero:
    case True{}: 0n
    case False{}: 1n+U32.log2(bits)

def height(+bits: U32) -> Nat:
  height_if(bits, U32.is_zero(bits))

def distance_if(shape: U32, bits: U32, zero: Bool) -> Nat:
  match zero:
    case True{}: 32n
    case False{}: Nat.sub(28n+U32.ctz(shape), height(bits))

# Called only on live boards (each column height <= 20).
def distance(+shape: U32, bits: U32) -> Nat:
  distance_if(shape, bits, U32.is_zero(shape))

def landing(shape: Shape, +board: Board, +column: Nat) -> Nat:
  Shape{a, b, c, d, width} = shape
  Nat.min(Nat.min(distance(a, get(column, board)), distance(b, get(1n+column, board))),
          Nat.min(distance(c, get(2n+column, board)), distance(d, get(3n+column, board))))

def merge_col_if(column: Nat, x: Nat, shape: Shape, shift: Nat, bits: U32, before: Bool) -> U32:
  match before:
    case True{}: bits
    case False{}:
      U32.or(bits, U32.shrn(U32.shln(shape_col(Nat.sub(column, x), shape), 28n), shift))

def merge_col(+column: Nat, +x: Nat, shape: Shape, shift: Nat, bits: U32) -> U32:
  merge_col_if(column, x, shape, shift, bits, Nat.is_lt(column, x))

def merge(board: Board, +shape: Shape, +x: Nat, +shift: Nat) -> Board:
  Board{a, b, c, d, e, f, g, h, i, j} = board
  Board{
    merge_col(0n, x, shape, shift, a),
    merge_col(1n, x, shape, shift, b),
    merge_col(2n, x, shape, shift, c),
    merge_col(3n, x, shape, shift, d),
    merge_col(4n, x, shape, shift, e),
    merge_col(5n, x, shape, shift, f),
    merge_col(6n, x, shape, shift, g),
    merge_col(7n, x, shape, shift, h),
    merge_col(8n, x, shape, shift, i),
    merge_col(9n, x, shape, shift, j)}

def full_rows(board: Board) -> U32:
  Board{a, b, c, d, e, f, g, h, i, j} = board
  U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a, b), c), d), e), f), g), h), i), j)

def collapse_col(bits: U32, +keep: U32) -> U32:
  +col = bits
  U32.or(U32.and(col, keep), U32.and(U32.shr(col), U32.not(keep)))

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

def play_if(+board: Board, remaining: U32, +shape: Shape, +column: Nat, valid: Bool) -> Outcome:
  match valid:
    case False{}: Invalid{}
    case True{}:
      +placed = merge(board, shape, column, landing(shape, board, column))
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
