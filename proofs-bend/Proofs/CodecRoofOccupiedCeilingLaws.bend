import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks

# 241. Top-row witness for the catalog's structural rule

# Guarantees: a board satisfying the canonical roof exclusion has an occupied top row in the catalog's typed occupancy mask.
# Why it matters: the catalog's occupied-prefix test then requires every physical row to be occupied, which is exactly the two counted band gates.
law codec_roof_excluded_ceiling_occupied:
  for +grid: Grid.Grid(10n,20n)
  for +board: Game.Board
  for columns: {Cells.columns(board) == Grid.native_columns(10n,20n,grid) : +List<U32>}
  for excluded: {Roof.excluded(board) == True{} : Bool}
  {Rows.last(20n,Masks.mask(False{},10n,20n,grid)) == True{} : Bool}
