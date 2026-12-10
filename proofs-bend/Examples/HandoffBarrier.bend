import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as Cells
import ../Tetris/State.bend as State
import ../Proofs/HandoffBarrier.bend as HandoffProof
import ../Proofs/HandoffBarrierLaws.bend as Barrier
import ../Proofs/FloorBarrier.bend as F

def buried() -> G.Board:
  G.Board{5,1,1,1,1,1,1,1,1,0}

law buried_middle_row_blocks_clear:
  {Cells.cell(G.full_rows(G.merge(buried(),G.shape(G.I{},G.R90{}),9n)),1n) == False{} : Bool}
def buried_middle_row_blocks_clear():
  Barrier.buried_gap_blocks_clear(buried(),G.I{},G.R90{},9n,0n,1n,{==},{==},{==},{==})

# Column 9 completes the floor. The hole in column 0 shifts from row 1 to row 0.
law buried_gap_shifts_after_floor_clear:
  {Cells.cell(F.at(Cells.filter_board(G.merge(buried(),G.shape(G.I{},G.R90{}),9n),1),0n),0n) == False{} : Bool}
def buried_gap_shifts_after_floor_clear():
  Barrier.buried_gap_after_clear(buried(),G.I{},G.R90{},9n,0n,1n,{==},{==},{==},{==},{==})

def before() -> G.State:
  G.State{buried(),2}

def after() -> G.State:
  G.State{G.Board{2,0,0,0,0,0,0,0,0,7},0}

law buried_gap_survives_actual_clear:
  {Cells.cell(F.at(State.state_board(after()),0n),0n) == False{} : Bool}
def buried_gap_survives_actual_clear():
  Barrier.successful_drop_retains_buried_gap(before(),G.I{},G.R90{},9n,0n,1n,after(),1n,
    {==},{==},({==},{==}),{==},{==},{==})
