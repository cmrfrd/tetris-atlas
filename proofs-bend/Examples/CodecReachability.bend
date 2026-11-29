import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as S

def gapped_target() -> G.Board:
  G.Board{15, 0, 9, 0, 0, 0, 0, 0, 0, 0}

def five_row_parent() -> G.Board:
  G.Board{15, 0, 9, 0, 16, 16, 16, 16, 16, 16}

# The fifth row is six old cells plus the I that fills its four-cell gap.
def clear_from_above_cap() ->
  {S.play_draw(G.draw(G.State{five_row_parent(), 127}, G.I{}), G.R0{}, 0n) ==
    G.Played{G.State{gapped_target(), 125}, 1n} : G.Outcome}:
  {==}
