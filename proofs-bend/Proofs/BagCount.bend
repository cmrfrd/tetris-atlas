import Base
import ./Count.bend as Count
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as R

# Every actual piece selector is a singleton; high bag bits remain unrestricted.
def piece_single(piece: G.Piece) -> {C.column_count(G.piece_mask(piece)) == 1n : Nat}:
  match piece:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def remove_one(+piece: G.Piece, +mask: U32,
  present: {U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0) == True{} : Bool}) ->
  {1n+C.column_count(U32.and(mask, U32.not(G.piece_mask(piece)))) == C.column_count(mask) : Nat}:
  Count.remove_single_column(mask, G.piece_mask(piece), piece_single(piece), present)

def refill_nonempty(+mask: U32, zero: Bool, aligned: {U32.is_zero(mask) == zero : Bool}) ->
  {U32.is_zero(G.refill(mask, zero)) == False{} : Bool}:
  match zero:
    case True{}: {==}
    case False{}: aligned

def draw_if(board: G.Board, +mask: U32, +piece: G.Piece, allowed: Bool,
  aligned: {U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0) == allowed : Bool}) -> R.DrawCount(mask, G.draw_if(board, mask, piece, allowed)):
  match allowed:
    case False{}: Unit{}
    case True{}: remove_one(piece, mask, aligned)

def draw_nonempty(+board: G.Board, +mask: U32, +piece: G.Piece, nonempty: {U32.is_zero(mask) == False{} : Bool}) ->
  R.DrawCount(mask, G.draw_if(board, mask, piece, G.available(mask, piece))):
  %Equal.sym(Bool, U32.is_zero(mask), False{}, nonempty) :
    R.DrawCount(mask, G.draw_if(board, mask, piece, U32.is_ne(U32.and(G.refill(mask, _), G.piece_mask(piece)), 0)))
  draw_if(board, mask, piece, U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0), {==})

def draw(+state: G.State, +piece: G.Piece) ->
  R.DrawCount(G.refill(R.state_bag(state), U32.is_zero(R.state_bag(state))), G.draw(state, piece)):
  match state:
    case G.State{+board, +mask}:
      draw_nonempty(board, G.refill(mask, U32.is_zero(mask)), piece, refill_nonempty(mask, U32.is_zero(mask), {==}))
