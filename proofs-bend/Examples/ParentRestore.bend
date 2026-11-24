import Base
import ../Tetris/Game.bend as G
import ../Tetris/ParentRestore.bend as R
import ../Tetris/RowSupport.bend as Support

def parent() -> G.Board: G.Board{15,15,15,15,16,16,16,16,16,16}
def child() -> G.Board: G.Board{15,15,15,15,0,0,0,0,0,0}

# Guarantees: a successful one-row clear has exact parent recovery with computed or literal sprite; raw erasure preserves distinct low/high column bits.
# Why it matters: row insertion precedes sprite erasure and keeps all ten columns and overflow bits in their original coordinates.
law horizontal_i_parent_recovery:
  {(G.play(G.Turn{parent(),0,G.I{}},G.R0{},0n),
    R.restore(child(),16,Support.sprite(parent(),G.shape(G.I{},G.R0{}),0n)),
    R.restore(child(),16,G.Board{16,16,16,16,0,0,0,0,0,0}),
    R.erase(G.Board{2147483649,2,4,8,16,32,64,128,256,2147484160},
      G.Board{2147483648,0,0,0,0,0,0,0,0,512})) ==
   (G.Played{G.State{child(),0},1n},parent(),parent(),G.Board{1,2,4,8,16,32,64,128,256,2147483648}) :
    G.Outcome & G.Board & G.Board & G.Board}

def horizontal_i_parent_recovery(): {==}
