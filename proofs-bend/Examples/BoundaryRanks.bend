import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as State
import ../Tetris/Policy.bend as P
import ../Tetris/Safety.bend as S
import ../Proofs/LossRank.bend as LossProof
import ../Proofs/LossRankLaws.bend as Loss

def alive(unit: Unit, state: G.State) -> Bool:
  P.node_valid(state)

def shaft_o_row() -> G.Turn:
  G.Turn{G.Board{15,262144,262144,262144,262144,262144,262144,262144,262144,262144},126,G.O{}}

# The vertical I survives the first drop. Its successor admits O but every
# O placement tops out, which is checked through the universal row law.
law ranked_shaft_child_loses:
  {S.survives(~Unit,~alive,1n,Unit{},G.State{State.turn_board(shaft_o_row()),0}) == False{} : Bool}
def ranked_shaft_child_loses():
  Loss.losing_draw_refutes(~Unit,~alive,Unit{},G.State{State.turn_board(shaft_o_row()),0},
    G.O{},shaft_o_row(),0n,{==},{==})

# A legal I reply survives the next drop, but the same board has no O reply.
def fresh_shaft() -> G.State:
  G.State{G.Board{0,262144,262144,262144,262144,262144,262144,262144,262144,262144},127}

def fresh_turn(piece: G.Piece, remaining: U32) -> G.Turn:
  G.Turn{State.state_board(fresh_shaft()),remaining,piece}

law shaft_reveals_can_disagree:
  {S.survives(~Unit,~alive,1n,Unit{},fresh_shaft()) == False{} : Bool}
def shaft_reveals_can_disagree():
  Loss.incompatible_reveals_refute(~Unit,~alive,Unit{},fresh_shaft(),G.I{},G.O{},
    fresh_turn(G.I{},125),fresh_turn(G.O{},126),0n,{==},{==},{==})
