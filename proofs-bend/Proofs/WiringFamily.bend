import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/StrategyTable.bend as T
import ../Tetris/WiringFamily.bend as Fam
import ./WiringTable.bend as Tab
import ./WiringTableCheck0.bend as Check0
import ./WiringTableCheck1.bend as Check1
import ./StrategyTable.bend as Table
import ./EveryMove.bend as Every
import ./MirrorLayers.bend as Mirrored
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# The Wiring family: 13 boards in 1 layer(s) (Tetris/WiringFamily.bend) and a
# strategy table of 631 decision states and 1966 edges (Proofs/WiringTable.bend),
# written by scripts/gen-family-proof.py.
# Every handoff lands on a listed board or the mirror image of one.
#
#   T.check(landing, table) ─┐  runs in Proofs/WiringTableCheck*.bend
#                            ├─ table_closed ─> F.closed(T.moves(table), landing, roots)
#   T.roots(table, roots) ───┘                          │ closed_every_move
#                                                       v
#                              L.handoff(every_move, landing, roots)
#
# Regression of the generator on the proven links. The family is the boards of
# Chain.layer0(), layer1() and layer2(); the roots are the empty board and the
# two boards of layer 1; table.txt is the tables of Proofs/ChainLink0Table.bend
# and Proofs/ChainLink1Table.bend, turned back into rows by
# scripts/table-from-literal.py. Regenerate with
#   gen-family-proof.py Wiring family.txt table.txt --mirror --roots roots.txt
#     --chunk-edges 1000 --part-states 200
# (small chunks and parts, to keep the split paths checked).
#
# The computed equations are the table facts; every step that mentions
# `F.closed` works on abstract arguments, and the layer list is written
# the same way everywhere, so no bag search is normalised.

def tail2() -> {T.check_entries(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table(), Tab.rest2()) == True{} : Bool}:
  {==}

def tail1() -> {T.check_entries(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table(), Tab.rest1()) == True{} : Bool}:
  Table.check_take_drop(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table(), Tab.rest1(), 317n, Tab.rest2(), {==},
    Check1.run1(), tail2())

def checked() -> {T.check(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table()) == True{} : Bool}:
  Table.check_split(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table(), List.take(&2, T.Entry, Tab.rest0(), 314n), Tab.rest1(), {==},
    Check0.run0(), tail1())

# A closed list of a layer's boards is a handoff of that layer.
def handoff_intro(~cands: G.Turn -> +List<P.AtlasMove>, ~into: G.Board -> Bool, from: Boards.BoardSet,
  closed: {F.closed(~cands, ~into, Boards.boards(from)) == True{} : Bool}) ->
  {L.handoff(~cands, ~into, from) == True{} : Bool}:
  closed

def wiring_roots_hand_off_rooted() -> {T.roots(Tab.table(), Boards.boards(Fam.roots())) == True{} : Bool}:
  {==}

# Guarantees: all boards of `Fam.roots()`, each with a full bag ahead, win that bag against every order under every rotation at every column, and every end board is a listed board or the mirror image of one.
# Why it matters: the listed roots enter the Wiring family in one certified bag.
law wiring_roots_hand_off:
  {L.handoff(~F.every_move, ~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Fam.roots()) == True{} : Bool}
def wiring_roots_hand_off():
  handoff_intro(~F.every_move, ~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Fam.roots(),
    Every.closed_every_move(~T.moves(Tab.table()), ~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Boards.boards(Fam.roots()),
      Table.table_closed(~Tab.table(), ~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Boards.boards(Fam.roots()), checked(), wiring_roots_hand_off_rooted())))
