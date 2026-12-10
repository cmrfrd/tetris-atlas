import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/StrategyTable.bend as T
import ../Tetris/Chain.bend as Chain
import ./ChainLink0Table.bend as Link0
import ./StrategyTable.bend as Table
import ./EveryMove.bend as Every

# 08. Online policies and entry
#
# Link 0 of the chain: the empty board hands off into layer 1 against
# every order of the first bag. The strategy is the literal table of
# Proofs/ChainLink0Table.bend, written by scripts/gen-strategy-table.py
# from the native table search (run-family-search.sh table, guided by the
# five-lane opening plan); the checker re-decides it with `T.check`.
#
#   T.check(in layer 1, table0) ─┐
#                                ├─ table_closed ─> F.closed(T.moves(table0), in layer 1, [empty])
#   T.roots(table0, [empty]) ────┘                          │ closed_every_move
#                                                           v
#                                  F.closed(every_move, in layer 1, [empty])
#                                                           │ handoff_intro
#                                                           v
#                                  L.handoff(every_move, in layer 1, layer 0)
#
# The only computed equations are the two table facts. The lift to
# `F.every_move` and the fold into `L.handoff` work on abstract arguments,
# so no `F.closed` term is normalised.

def table0_checked() -> {T.check(~(board => Boards.has(Chain.layer1(), board)), Link0.table0()) == True{} : Bool}:
  {==}

def table0_rooted() -> {T.roots(Link0.table0(), Boards.boards(Chain.layer0())) == True{} : Bool}:
  {==}

# Guarantees: from the empty board with a full bag ahead, the stored table answers every order of the bag and every end board is in layer 1.
# Why it matters: this is link 0 under the table's own candidates, the input to the lift below.
law link0_table:
  {F.closed(~T.moves(Link0.table0()), ~(board => Boards.has(Chain.layer1(), board)), Boards.boards(Chain.layer0())) == True{} : Bool}
def link0_table():
  Table.table_closed(~Link0.table0(), ~(board => Boards.has(Chain.layer1(), board)), Boards.boards(Chain.layer0()),
    table0_checked(), table0_rooted())

# Guarantees: a closed list of a layer's boards is a handoff of that layer, for any candidates and landing test.
# Why it matters: unfolds `L.handoff` with the layer abstract, so a concrete link never normalises `F.closed`.
law handoff_intro:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~into: G.Board -> Bool
  for from: Boards.BoardSet
  for closed: {F.closed(~cands, ~into, Boards.boards(from)) == True{} : Bool}
  {L.handoff(~cands, ~into, from) == True{} : Bool}
def handoff_intro(cands, into, from, closed):
  closed

# Guarantees: the empty board, with a full bag ahead, wins that bag against every order under every rotation at every column, and every end board is in layer 1.
# Why it matters: link 0 of the chain, the first certified bag from the new game into a listed layer.
law link0:
  {L.handoff(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)), Chain.layer0()) == True{} : Bool}
def link0():
  handoff_intro(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)), Chain.layer0(),
    Every.closed_every_move(~T.moves(Link0.table0()), ~(board => Boards.has(Chain.layer1(), board)),
      Boards.boards(Chain.layer0()), link0_table()))
