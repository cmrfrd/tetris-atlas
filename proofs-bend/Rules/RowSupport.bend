import Base
import ../Tetris/Game.bend as G
import ./Placement.bend as P

# The exact sprite in the pre-clear merge, in original physical row coordinates.
# This is a proof-facing specification; the Game runtime does not import it.
def sprite(board: G.Board, +shape: G.Shape, +column: Nat) -> G.Board:
  P.sprite_board(shape,column,P.landing_shift(G.read_window(column,board),shape))
