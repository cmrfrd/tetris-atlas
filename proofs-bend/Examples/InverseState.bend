import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/InverseState.bend as I

def child() -> G.State: G.State{G.Board{3,3,0,0,0,0,0,0,0,0},126}
# Guarantees: both refill parents are retained, exact bag equality is checked and unavailable draws are rejected.
# Why it matters: the replay gate must distinguish board-identical successors with different bags.
law inverse_state_boundaries:
  {(I.bags(126,G.O{}),I.bags(0,G.O{}),
    I.accept(child(),G.State{G.empty(),0},G.O{},P.AtlasMove{G.R0{},0n}),
    I.accept(child(),G.init(),G.O{},P.AtlasMove{G.R0{},0n}),
    I.accept(G.State{G.Board{3,3,0,0,0,0,0,0,0,0},125},G.init(),G.O{},P.AtlasMove{G.R0{},0n}),
    I.accept(G.State{G.Board{3,3,0,0,0,0,0,0,0,0},0},G.State{G.empty(),1},G.O{},P.AtlasMove{G.R0{},0n}),
    I.accept(child(),G.State{G.empty(),2},G.O{},P.AtlasMove{G.R0{},0n})) ==
   ([0,127],[0,1],True{},True{},False{},True{},False{}) :
    +List<U32> & +List<U32> & Bool & Bool & Bool & Bool & Bool}

def inverse_state_boundaries(): {==}
