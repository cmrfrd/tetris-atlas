import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/StrategyTable.bend as T
import ../Proofs/StrategyTable.bend as Table
import ./StrategyTableData.bend as D
import ./StrategyTableZero.bend as Zero
import ./StrategyTableOne.bend as One

# The flat check of the example table, assembled from two halves checked in
# separate files. `T.entries` of a root fork lists the zero side, then the
# one side, so the concatenation is the whole entry list:
#
#   StrategyTableZero: check_entries(entries(table_zero)) ─┐
#                                                          ├─ check_split ─> T.check(table)
#   StrategyTableOne:  check_entries(entries(table_one))  ─┘   (check_append)
#
# `check_split` joins the runs with `check_append` and states its result as
# `T.check` itself; the only computed equation is the list identity, which
# compares 196 literal entries. Passing the bare `check_append` result here
# instead makes the checker evaluate the whole flat check to compare
# `T.check(table)` with a concatenation.
#
# Checking this file re-checks both imports, so the halves split the work
# across files but not the cost of the join's import closure.

def table_checked() -> {T.check(~D.anything, D.table()) == True{} : Bool}:
  Table.check_split(~D.anything, D.table(), T.entries(D.table_zero()), T.entries(D.table_one()), {==},
    Zero.zero_checked(), One.one_checked())

def table_starts() -> {T.has(D.table(), G.init()) == True{} : Bool}:
  {==}

# The first bag from the new game is won under the table's moves.
def first_bag_wins() -> {F.wins(~T.moves(D.table()), ~D.anything, 7n, G.init()) == True{} : Bool}:
  Table.table_entry(~D.table(), ~D.anything, table_checked(), table_starts())
