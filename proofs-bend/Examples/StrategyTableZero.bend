import Base
import ../Tetris/StrategyTable.bend as T
import ./StrategyTableData.bend as D

# The flat check of the example table, restricted to the 96 entries stored
# under the root's zero side. Successors are still looked up in the whole
# table. Examples/StrategyTableJoin.bend joins this half with the other.

def zero_checked() -> {T.check_entries(~D.anything, D.table(), T.entries(D.table_zero())) == True{} : Bool}:
  {==}
