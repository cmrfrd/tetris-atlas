import Base
import ../Tetris/Game.bend as G
import ../Tetris/Submasks.bend as S

def parent() -> G.Board: G.Board{15,15,15,15,16,16,16,16,16,16}
# Guarantees: empty, separated and high-bit support masks and tight/empty actual sprites have these exact candidate lists.
# Why it matters: candidate masks retain original row positions, include zero and avoid the broader four-row band when the sprite is smaller.
law submask_boundaries:
  {(S.masks(0),S.masks(10),S.masks(2147483649),
    S.actual(parent(),G.shape(G.I{},G.R0{}),0n),
    S.actual(G.empty(),G.shape(G.I{},G.R0{}),10n)) ==
   ([0],[0,2,8,10],[0,1,2147483648,2147483649],[0,16],[0]) :
    +List<U32> & +List<U32> & +List<U32> & +List<U32> & +List<U32>}

def submask_boundaries(): {==}
