# Checked starter claims only. Open research obligations live in OBLIGATIONS.md.
import Base
import ./Tetris/Game.bend as Game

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
