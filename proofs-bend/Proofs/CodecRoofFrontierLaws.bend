import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves

# 99. Locality of the canonical roof search

type Origin is Data:
  AtOrigin{board: Game.Board, origin: Nat}

type AtPiece is Data:
  At{board: Game.Board, origin: Nat, piece: Game.Piece}

def move_at(+query: AtPiece, +move: Policy.AtlasMove) -> Bool:
  At{board, origin, piece} = query
  Policy.AtlasMove{_, column} = move
  Bool.and(Nat.is_eq(column, origin), Roof.at_move(Roof.Query{board, piece}, move))

def piece_at(+query: Origin, +piece: Game.Piece) -> Bool:
  AtOrigin{board, origin} = query
  Scan.any(~Policy.AtlasMove, ~AtPiece, ~move_at, At{board, origin, piece}, Moves.actions(piece))

# Guarantees: the compiled four-column plan gives exactly the original scan restricted to moves starting at that origin.
# Why it matters: each origin can be processed as soon as its window is known, while the rest of the board may still be unknown.
law codec_roof_frontier_plan_exact:
  for +board: Game.Board
  for +origin: Nat
  {Frontier.possible(Game.read_window(origin, board), Frontier.plan(origin)) ==
    Scan.any(~Game.Piece, ~Origin, ~piece_at, AtOrigin{board, origin}, Game.pieces()) : Bool}

# Guarantees: a candidate seen in a compiled exact window prevents exclusion on every complete board sharing that window.
# Why it matters: a partial branch may be pruned as soon as one finalized window admits a candidate.
law codec_roof_frontier_prune:
  for +board: Game.Board
  for +origin: Nat
  for +window: Game.Window4
  for same: {window == Game.read_window(origin, board) : Game.Window4}
  for yes: {Frontier.possible(window, Frontier.plan(origin)) == True{} : Bool}
  {Roof.excluded(board) == False{} : Bool}

# Guarantees: scanning the ten origins with their compiled local plans has exactly the same result as scanning by piece and move.
# Why it matters: a rolling counter can replace one whole-board candidate query with ten finalized window checks.
law codec_roof_frontier_transpose_exact:
  for +board: Game.Board
  {Frontier.transposed(board) == Roof.possible(board) : Bool}


# Guarantees: the rolling sequence and its three right-wall checks match the ten-origin scan.
# Why it matters: the counter can discard a column once all windows containing it are complete.
law codec_roof_frontier_rolling_exact:
  for +board: Game.Board
  {Frontier.rolling(board) == Roof.possible(board) : Bool}

# Guarantees: the four-state ceiling scan detects exactly a second occupied run.
# Why it matters: the streamed count needs no stored ceiling word to test this part of the exclusion.
law codec_roof_frontier_ceiling_exact:
  for +bits: +List<Bool>
  {Frontier.ceiling(bits, Frontier.Leading{}) == Bool.not(Cells.row_at_most_one_run(bits)) : Bool}
