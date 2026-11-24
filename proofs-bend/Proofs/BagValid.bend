import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ./Algebra.bend as A

def cleared(+mask: U32, +piece: G.Piece, valid: R.BagValid(mask)) ->
  R.BagValid(U32.and(mask, U32.not(G.piece_mask(piece)))):
  %Equal.sym(U32, U32.shrn(U32.and(mask, U32.not(G.piece_mask(piece))), 7n),
    U32.and(U32.shrn(mask, 7n), U32.shrn(U32.not(G.piece_mask(piece)), 7n)),
    A.u32_shrn_and(7n, mask, U32.not(G.piece_mask(piece)))) : {_ == 0 : U32}
  %Equal.sym(U32, U32.shrn(mask, 7n), 0, valid) :
    {U32.and(_, U32.shrn(U32.not(G.piece_mask(piece)), 7n)) == 0 : U32}
  A.u32_and_zero(U32.shrn(U32.not(G.piece_mask(piece)), 7n))

def refill(mask: U32, exhausted: Bool, valid: R.BagValid(mask)) -> R.BagValid(G.refill(mask, exhausted)):
  match exhausted:
    case True{}: {==}
    case False{}: valid

def draw_if(board: G.Board, +mask: U32, +piece: G.Piece, allowed: Bool, valid: R.BagValid(mask)) ->
  R.DrawBagValid(G.draw_if(board, mask, piece, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}: cleared(mask, piece, valid)

def draw(+state: G.State, +piece: G.Piece, valid: R.BagValid(R.state_bag(state))) -> R.DrawBagValid(G.draw(state, piece)):
  match state:
    case G.State{board, +remaining}:
      +mask = G.refill(remaining, U32.is_zero(remaining))
      draw_if(board, mask, piece, G.available(mask, piece), refill(remaining, U32.is_zero(remaining), valid))

def finish_if(board: G.Board, +remaining: U32, count: Nat, lost: Bool, valid: R.BagValid(remaining)) ->
  R.PlayBagValid(G.finish_if(board, remaining, count, lost)):
  match lost:
    case True{}: Unit{}
    case False{}: valid

def finish(+remaining: U32, cleared: G.Board & Nat, valid: R.BagValid(remaining)) -> R.PlayBagValid(G.finish(remaining, cleared)):
  match cleared:
    case (+board, count): finish_if(board, remaining, count, G.is_lost(board), valid)

def play_if(board: G.Board, +remaining: U32, shape: G.Shape, column: Nat, allowed: Bool, valid: R.BagValid(remaining)) ->
  R.PlayBagValid(G.play_if(board, remaining, shape, column, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board, shape, column)
      +mask = G.full_rows(placed)
      finish(remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)), valid)

def play_shape(board: G.Board, +remaining: U32, shape: G.Shape, +column: Nat, valid: R.BagValid(remaining)) ->
  R.PlayBagValid(G.play_shape(board, remaining, shape, column)):
  match shape:
    case G.Shape{a, b, c, d, +width}:
      play_if(board, remaining, G.Shape{a, b, c, d, width}, column, Nat.is_le(column, Nat.sub(10n, width)), valid)

def play(+turn: G.Turn, rotation: G.Rotation, column: Nat, valid: R.BagValid(R.turn_bag(turn))) ->
  R.PlayBagValid(G.play(turn, rotation, column)):
  match turn:
    case G.Turn{board, remaining, current}: play_shape(board, remaining, G.shape(current, rotation), column, valid)
