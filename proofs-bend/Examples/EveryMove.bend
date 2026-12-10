import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/StrategyTable.bend as T
import ../Proofs/EveryMove.bend as Every
import ./StrategyTable.bend as Table

# A first bag won under a stored strategy table is won under every
# rotation at every column. The table check is the one of
# Examples/StrategyTable.bend (table_entry over the literal trie of
# Examples/StrategyTableData.bend); the transfer adds no search: it is
# wins_every_move applied to that Boolean, with turns and states kept
# abstract inside the law.
#
#   T.check(~anything, table) ── table_entry ──> wins(~T.moves(table), 7, init)
#                                                   │ wins_every_move
#                                                   v
#                                             wins(~F.every_move, 7, init)

def first_bag_every_move() -> {F.wins(~F.every_move, ~Table.anything, 7n, G.init()) == True{} : Bool}:
  Every.wins_every_move(~T.moves(Table.table()), ~Table.anything, 7n, G.init(), Table.first_bag_wins())
