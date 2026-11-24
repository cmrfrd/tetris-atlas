import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ./Loss.bend as Loss

def finish_if_model(board: G.Board, remaining: U32, count: Nat, lost: Bool) ->
  {G.finish_if(board, remaining, count, lost) == R.classify(board, remaining, count, lost) : G.Outcome}:
  match lost:
    case True{}: {==}
    case False{}: {==}

def finish_model(remaining: U32, cleared: G.Board & Nat) ->
  {G.finish(remaining, cleared) == R.after_clear(remaining, cleared) : G.Outcome}:
  match cleared:
    case (+board, count):
      %Equal.sym(Bool, G.is_lost(board), R.overflow(board), Loss.ceiling(board)) :
        {G.finish_if(board, remaining, count, _) == R.classify(board, remaining, count, R.overflow(board)) : G.Outcome}
      finish_if_model(board, remaining, count, R.overflow(board))

def play_if_model(board: G.Board, remaining: U32, shape: G.Shape, column: Nat, valid: Bool) ->
  {G.play_if(board, remaining, shape, column, valid) == R.after_placement(board, remaining, shape, column, valid) : G.Outcome}:
  match valid:
    case False{}: {==}
    case True{}:
      +placed = G.merge(board, shape, column)
      +mask = G.full_rows(placed)
      finish_model(remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)))

def play_shape_model(board: G.Board, remaining: U32, shape: G.Shape, +column: Nat) ->
  {G.play_shape(board, remaining, shape, column) == R.expected_shape(board, remaining, shape, column) : G.Outcome}:
  match shape:
    case G.Shape{a, b, c, d, +width}:
      play_if_model(board, remaining, G.Shape{a, b, c, d, width}, column,
        Nat.is_le(column, Nat.sub(10n, width)))

def play_model(turn: G.Turn, rotation: G.Rotation, column: Nat) ->
  {G.play(turn, rotation, column) == R.expected_play(turn, rotation, column) : G.Outcome}:
  match turn:
    case G.Turn{board, remaining, current}:
      play_shape_model(board, remaining, G.shape(current, rotation), column)
