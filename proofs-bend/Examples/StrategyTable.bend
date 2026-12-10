import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/StrategyTable.bend as T
import ../Proofs/StrategyTable.bend as Table
import ./StrategyTableData.bend as D

# A stored strategy for the first bag from the new game, checked by one flat pass.
#
# Every piece has one fixed placement in its own column band, so the board
# after a bag prefix depends only on which pieces were placed, up to the
# order inside the two shared bands:
#
#   col  0    1-2   3-4    5-6    7-8   9
#        I    O     S/Z    L/J    T     (empty: no row ever clears)
#
# The trie is the literal in Examples/StrategyTableData.bend, written out by
# the ignored generator artifacts/w1/gen/gen.py, which mirrors `T.insert`: 196 decision states
# (bag masks 1..127), 620 edges (state, available piece), 200 reached
# states. A literal keeps the law instances cheap: re-checking a template
# instance never rebuilds the trie. The family test accepts every board,
# so this certifies the first bag only. Examples/StrategyTableJoin.bend
# reaches the same check from two halves checked in separate files.

def anything(board: G.Board) -> Bool:
  D.anything(board)

def reply() -> T.Reply:
  D.reply()

def table() -> T.Table:
  D.table()

def table_size() -> {T.size(table()) == 196n : Nat}:
  {==}

# The flat check: 196 move lookups, one per stored state, and 620 plays, each followed by one key lookup.
def table_checked() -> {T.check(~anything, table()) == True{} : Bool}:
  {==}

def table_starts() -> {T.has(table(), G.init()) == True{} : Bool}:
  {==}

# The first bag from the new game is won under the table's moves.
def first_bag_wins() -> {F.wins(~T.moves(table()), ~anything, 7n, G.init()) == True{} : Bool}:
  Table.table_entry(~table(), ~anything, table_checked(), table_starts())

# A table holding only the new game's state fails: its successors are not stored.
def lone_root_fails() -> {T.check(~anything, T.from_list([T.Entry{G.init(), reply()}])) == False{} : Bool}:
  {==}
