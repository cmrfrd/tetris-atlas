import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/StrategyTable.bend as T
import ../Tetris/Chain.bend as Chain
import ./ChainLink1Table.bend as Link1
import ./StrategyTable.bend as Table
import ./EveryMove.bend as Every

# 08. Online policies and entry
#
# Link 1 of the chain: both boards of layer 1 hand off, against every order
# of their bag, onto a board of layer 2 or the mirror image of one. The
# strategy is the literal table of Proofs/ChainLink1Table.bend, written by
# scripts/gen-strategy-table.py from the native table search; the checker
# re-decides it with `T.check`. The steps are those of Proofs/ChainLink0.bend:
#
#   T.check(either side of layer 2, table1) ─┐
#                                            ├─ table_closed ─> F.closed(T.moves(table1), side, layer 1)
#   T.roots(table1, layer 1) ────────────────┘                          │ closed_every_move
#                                                                       v
#                                            F.closed(every_move, side, layer 1)
#                                                                       │ handoff_intro
#                                                                       v
#                                            L.handoff(every_move, side, layer 1)
#
# The only computed equations are the two table facts; the lift and the fold
# work on abstract arguments, so no `F.closed` term is normalised.

def table1_checked() -> {T.check(~(board => ML.either_side([Chain.layer2()], board)), Link1.table1()) == True{} : Bool}:
  {==}

def table1_rooted() -> {T.roots(Link1.table1(), Boards.boards(Chain.layer1())) == True{} : Bool}:
  {==}

# Guarantees: from either board of layer 1 with a full bag ahead, the stored table answers every order of the bag and every end board is in layer 2 or is the mirror image of a board of layer 2.
# Why it matters: this is link 1 under the table's own candidates, the input to the lift below.
law link1_table:
  {F.closed(~T.moves(Link1.table1()), ~(board => ML.either_side([Chain.layer2()], board)), Boards.boards(Chain.layer1())) == True{} : Bool}
def link1_table():
  Table.table_closed(~Link1.table1(), ~(board => ML.either_side([Chain.layer2()], board)), Boards.boards(Chain.layer1()),
    table1_checked(), table1_rooted())

# A closed list of a layer's boards is a handoff of that layer (as `handoff_intro` of Proofs/ChainLink0.bend).
def handoff_intro(~cands: G.Turn -> +List<P.AtlasMove>, ~into: G.Board -> Bool, from: Boards.BoardSet,
  closed: {F.closed(~cands, ~into, Boards.boards(from)) == True{} : Bool}) ->
  {L.handoff(~cands, ~into, from) == True{} : Bool}:
  closed

# Guarantees: both boards of layer 1, each with a full bag ahead, win that bag against every order under every rotation at every column, and every end board is in layer 2 or is the mirror image of a board of layer 2.
# Why it matters: link 1 of the chain, the second certified bag from the new game, landing up to mirror on a listed layer.
law link1:
  {L.handoff(~F.every_move, ~(board => ML.either_side([Chain.layer2()], board)), Chain.layer1()) == True{} : Bool}
def link1():
  handoff_intro(~F.every_move, ~(board => ML.either_side([Chain.layer2()], board)), Chain.layer1(),
    Every.closed_every_move(~T.moves(Link1.table1()), ~(board => ML.either_side([Chain.layer2()], board)),
      Boards.boards(Chain.layer1()), link1_table()))
