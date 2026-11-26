import Base
import ../Tetris/Game.bend as G
import ../Tetris/Process.bend as T

# Only I remains in the bag. The left shaft accepts a vertical I. The
# other nine columns each have a single cell in row 18, so no I reply
# clears them. When the bag refills, O cannot fit across any two columns.
def shaft_before_refill() -> G.State:
  G.State{G.Board{0, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144, 262144}, 2}

law choice_strict_horizon:
  {T.survives(1n, shaft_before_refill()) == True{} : Bool} &
  {T.survives(2n, shaft_before_refill()) == False{} : Bool}

def choice_strict_horizon():
  ({==}, {==})
