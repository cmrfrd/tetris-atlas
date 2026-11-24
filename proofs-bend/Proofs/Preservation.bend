import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ./FullClear.bend as FullClear
import ./Budget.bend as Budget

def finish_if(+board: G.Board, remaining: U32, count: Nat, lost: Bool,
  normalized: {G.full_rows(board) == 0 : U32}, aligned: {G.is_lost(board) == lost : Bool}) ->
  R.BoardPreserved(G.finish_if(board, remaining, count, lost)):
  match lost:
    case True{}: Unit{}
    case False{}: (normalized, aligned)

def finish(+original: G.Board, +mask: U32, +offset: Nat, remaining: U32, cleared: G.Board & Nat,
  complete: FullClear.Complete(original, mask, offset, cleared)) -> R.BoardPreserved(G.finish(remaining, cleared)):
  match cleared:
    case (+board, count):
      (clean, same, counted, cells) = complete
      finish_if(board, remaining, count, G.is_lost(board), clean, {==})

def play_if(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, valid: Bool,
  normalized: {G.full_rows(board) == 0 : U32}) -> R.BoardPreserved(G.play_if(board, remaining, shape, column, valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board, shape, column)
      +mask = G.full_rows(placed)
      finish(placed, mask, 0n, remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)),
        Budget.clear_exact(board, shape, column, normalized))

def play_shape(+board: G.Board, remaining: U32, shape: G.Shape, +column: Nat,
  normalized: {G.full_rows(board) == 0 : U32}) -> R.BoardPreserved(G.play_shape(board, remaining, shape, column)):
  match shape:
    case G.Shape{a, b, c, d, +width}:
      play_if(board, remaining, G.Shape{a, b, c, d, width}, column,
        Nat.is_le(column, Nat.sub(10n, width)), normalized)

def play(+turn: G.Turn, rotation: G.Rotation, column: Nat,
  normalized: {G.full_rows(R.turn_board(turn)) == 0 : U32}) -> R.BoardPreserved(G.play(turn, rotation, column)):
  match turn:
    case G.Turn{board, remaining, current}:
      play_shape(board, remaining, G.shape(current, rotation), column, normalized)
