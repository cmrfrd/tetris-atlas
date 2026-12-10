import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ../Tetris/State.bend as State
import ../Tetris/ReturnBank.bend as Bank
import ../Proofs/ReturnBranches.bend as Branches

# A last-I state from the checked O-first continuation into the residue-zero
# family. The vertical I clears four rows and lands at the exhausted boundary.
def before() -> G.State:
  G.State{G.Board{63,31,0,15,31,31,31,31,31,63},2}

def destination() -> G.State:
  G.State{G.Board{3,1,0,0,1,1,1,1,1,3},0}

def target() -> R.ReturnTarget:
  R.Atlas{[destination()]}

def vertical_i() -> R.ReturnEdge:
  R.ReturnEdge{P.AtlasMove{G.R90{},2n},destination(),R.Finish{}}

def unused() -> R.ReturnEdge:
  R.ReturnEdge{P.AtlasMove{G.R0{},10n},G.init(),R.Finish{}}

law final_i_clears_four:
  {G.play(G.Turn{R.state_board(before()),0,G.I{}},G.R90{},2n) == G.Played{destination(),4n} : G.Outcome}
def final_i_clears_four():
  {==}

law final_i_reaches_boundary:
  Exists(R.ReturnTree, tree => {Bank.check_row(tree,target(),before()) == True{} : Bool})
def final_i_reaches_boundary():
  Branches.renewal(before(),target(),({==},
    (unused(),{==}), (vertical_i(),{==}), (unused(),{==}), (unused(),{==}),
    (unused(),{==}), (unused(),{==}), (unused(),{==})))

law final_i_wrong_rotation_fails:
  {Branches.checked(target(),G.draw(before(),G.I{}),
    R.ReturnEdge{P.AtlasMove{G.R0{},2n},destination(),R.Finish{}}) == False{} : Bool}
def final_i_wrong_rotation_fails():
  {==}

# Exact first steps of the two independently replayed entry branches.
def after_opening_i() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,1,1,1,0},125}

def after_opening_t() -> G.State:
  G.State{G.Board{0,0,0,0,0,0,0,1,3,1},111}

law opening_i_and_t_steps:
  {State.play_draw(G.draw(G.init(),G.I{}),G.R0{},5n) == G.Played{after_opening_i(),0n} : G.Outcome} &
  {State.play_draw(G.draw(G.init(),G.T{}),G.R180{},7n) == G.Played{after_opening_t(),0n} : G.Outcome}
def opening_i_and_t_steps():
  ({==},{==})
