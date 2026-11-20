# Checked starter claims only. Open research obligations live in OBLIGATIONS.md.
import Base
import ./Tetris/Game.bend as Game

# Proof-facing predicates stay outside the runtime core.
def column_valid(+column: U32) -> Bool:
  Bool.and(U32.is_eq(U32.and(column, 268435452), 0),
    Bool.or(U32.is_zero(column), Bool.and(U32.is_ne(Game.nibble(column), 0),
      Nat.is_eq(Game.bottom(column), U32.ctz(Game.nibble(column))))))

def offsets_valid(shape: Game.Shape) -> Bool:
  Game.Shape{a, b, c, d, width} = shape
  Bool.and(Bool.and(column_valid(a), column_valid(b)),
           Bool.and(column_valid(c), column_valid(d)))

def cells(shape: Game.Shape) -> Nat:
  Game.Shape{a, b, c, d, width} = shape
  Nat.add(Nat.add(U32.popcount(Game.nibble(a)), U32.popcount(Game.nibble(b))),
          Nat.add(U32.popcount(Game.nibble(c)), U32.popcount(Game.nibble(d))))

def column_active(index: Nat, width: Nat, column: U32) -> Bool:
  Bool.not(Bool.xor(Nat.is_lt(index, width), U32.is_ne(Game.nibble(column), 0)))

def width_valid(shape: Game.Shape) -> Bool:
  Game.Shape{a, b, c, d, +width} = shape
  Bool.and(Bool.and(Nat.is_le(1n, width), Nat.is_le(width, 4n)),
    Bool.and(Bool.and(column_active(0n, width, a), column_active(1n, width, b)),
             Bool.and(column_active(2n, width, c), column_active(3n, width, d))))

def width(shape: Game.Shape) -> Nat:
  Game.Shape{a, b, c, d, width} = shape
  width

# Guarantees: the target board has 20 playable rows and 10 columns.
# Why it matters: a theorem about a smaller board would solve a different task.
law standard_dimensions:
  {(Game.rows(), Game.cols()) == (20n, 10n) : Nat & Nat}

# Guarantees: the declared standard bag size is seven.
# Why it matters: the intended environment draws the seven standard tetrominoes.
law standard_piece_count:
  {Game.piece_count() == 7n : Nat}

# Guarantees: a new empty board has no cells above the playable ceiling.
# Why it matters: a survival policy needs a non-losing initial board.
law empty_not_lost:
  {Game.is_lost(Game.empty()) == False{} : Bool}

# Guarantees: every piece constructor is available in a fresh bag.
# Why it matters: the first response must cover every possible opening draw.
law full_contains:
  for piece: Game.Piece
  {Game.available(127, piece) == True{} : Bool}

# Guarantees: after exhaustion, any of the seven pieces may open the next bag.
# Why it matters: a policy cannot rule out an adversarial draw at bag boundaries.
law exhausted_refills:
  for piece: Game.Piece
  {Game.available(0, piece) == True{} : Bool}

# Guarantees: every tetromino and rotation contains exactly four occupied cells.
# Why it matters: cell conservation and line-clear arithmetic use this fact.
law shape_cells:
  for piece: Game.Piece
  for rotation: Game.Rotation
  {cells(Game.shape(piece, rotation)) == 4n : Nat}

# Guarantees: every stored offset agrees with the actual column geometry.
# Why it matters: the fast landing calculation must use the true bottom cell.
law shape_offsets:
  for piece: Game.Piece
  for rotation: Game.Rotation
  {offsets_valid(Game.shape(piece, rotation)) == True{} : Bool}

# Guarantees: width is 1..4 and exactly the columns below that width are occupied.
# Why it matters: the window method must not wrap any occupied cell past a wall.
law shape_width:
  for piece: Game.Piece
  for rotation: Game.Rotation
  {width_valid(Game.shape(piece, rotation)) == True{} : Bool}

# Guarantees: writing back a window just read preserves the complete board.
# Why it matters: local placement must preserve every other physical column.
law window_round_trip:
  for +column: Nat
  for +board: Game.Board
  {Game.put_window(column, board, Game.read_window(column, board)) == board : Game.Board}

# Guarantees: every O rotation produces the same complete placement outcome.
# Why it matters: proofs and searches may fold O's four orientation aliases.
law o_rotation:
  for +board: Game.Board
  for +remaining: U32
  for rotation: Game.Rotation
  for +column: Nat
  {Game.play(Game.Turn{board, remaining, Game.O{}}, rotation, column)
    == Game.play(Game.Turn{board, remaining, Game.O{}}, Game.R0{}, column) : Game.Outcome}

# Guarantees: every placement extending past the right wall is rejected.
# Why it matters: a proof must not admit off-board cells as a legal response.
law right_wall:
  for board: Game.Board
  for remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for extra: Nat
  {Game.play(Game.Turn{board, remaining, piece}, rotation,
    Nat.add(Nat.sub(11n, width(Game.shape(piece, rotation))), extra)) == Game.Invalid{} : Game.Outcome}
