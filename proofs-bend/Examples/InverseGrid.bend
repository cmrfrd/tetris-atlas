import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/InverseGrid.bend as I

def parent() -> G.Board: G.Board{15,15,15,15,16,16,16,16,16,16}
def child() -> G.Board: G.Board{15,15,15,15,0,0,0,0,0,0}
# Guarantees: forty actions, twenty-four shifts and sixteen entries give this slot ceiling; literal buckets recover the parent and retain raw invalid-column behavior.
# Why it matters: the carrier can be traversed by small independent buckets without knowing the original parent.
law inverse_grid_boundaries:
  {(List.length(&2,P.AtlasMove,I.actions()),List.length(&2,Nat,I.shifts()),
    Nat.mul(List.length(&2,P.AtlasMove,I.actions()),Nat.mul(List.length(&2,Nat,I.shifts()),16n)),
    I.masks(G.I{},P.AtlasMove{G.R0{},0n},27n),I.parents(child(),G.I{},P.AtlasMove{G.R0{},0n},27n),
    List.length(&2,G.Board,I.parents(G.empty(),G.I{},P.AtlasMove{G.R90{},0n},28n)),
    I.parents(child(),G.I{},P.AtlasMove{G.R0{},10n},27n)) ==
   (40n,24n,15360n,[0,16],[child(),parent()],16n,[child()]) :
    Nat & Nat & Nat & +List<U32> & +List<G.Board> & Nat & +List<G.Board>}

def inverse_grid_boundaries(): {==}
