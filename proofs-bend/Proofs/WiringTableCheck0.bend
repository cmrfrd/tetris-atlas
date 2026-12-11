import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/StrategyTable.bend as T
import ../Tetris/WiringFamily.bend as Fam
import ./WiringTable.bend as Tab

# 08. Online policies and entry
#
# Chunk 0 of the check of the Wiring strategy table: runs 0 to 0, 1000 edges.
# Run k: the first n_k entries of `Tab.rest<k>()` pass `T.check_entries`
# against the family's landing test.

# 314 entries, 1000 edges.
def run0() -> {T.check_entries(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table(), List.take(&2, T.Entry, Tab.rest0(), 314n)) == True{} : Bool}:
  {==}
