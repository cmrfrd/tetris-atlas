import Base
import ../Tetris/Game.bend as G
import ../Tetris/RowSupport.bend as R
import ../Tetris/Occupancy.bend as O
import ../Tetris/Placement.bend as P

def parent() -> G.Board:
  G.Board{15,15,15,15,16,16,16,16,16,16}

# Guarantees: this horizontal I touches only row four, completes it and clears one line in actual play.
# Why it matters: actual sprite support is strictly smaller than the four-row band and uses pre-clear coordinates.
law horizontal_i_support:
  {(G.full_rows(parent()),R.sprite(parent(),G.shape(G.I{},G.R0{}),0n),
    O.rows(R.sprite(parent(),G.shape(G.I{},G.R0{}),0n)),P.merge_band(parent(),G.shape(G.I{},G.R0{}),0n),
    G.full_rows(G.merge(parent(),G.shape(G.I{},G.R0{}),0n)),
    G.draw(G.State{parent(),2},G.I{}),G.play(G.Turn{parent(),0,G.I{}},G.R0{},0n)) ==
   (0,G.Board{16,16,16,16,0,0,0,0,0,0},16,30,16,
    Some{G.Turn{parent(),0,G.I{}}},G.Played{G.State{G.Board{15,15,15,15,0,0,0,0,0,0},0},1n}) :
    U32 & G.Board & U32 & U32 & U32 & Maybe<&2,G.Turn> & G.Outcome}

def horizontal_i_support(): {==}
