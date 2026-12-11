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
# Chunk 1 of the check of the Wiring strategy table: runs 1 to 1, 966 edges.
# Run k: the first n_k entries of `Tab.rest<k>()` pass `T.check_entries`
# against the family's landing test.

# 317 entries, 966 edges.
def run1() -> {T.check_entries(~(board => ML.either_side(Con{Boards.insert(Fam.first(), G.empty()), []}, board)), Tab.table(), List.take(&2, T.Entry, Tab.rest1(), 317n)) == True{} : Bool}:
  {==}
