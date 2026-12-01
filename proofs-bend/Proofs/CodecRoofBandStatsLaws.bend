import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Game.bend as Game
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofCountLaws.bend as Count
import ./CodecRoofGridLaws.bend as Grid

# 212. Physical cell and hole totals across the roof cut

def population(lines: Nat,+width: Nat,grid: Grid.Grid(lines,width)) -> Nat:
  match lines grid:
    case 0n Unit{}: 0n
    case 1n+k Grid.Line{bits,rest}: Nat.add(Cells.count(width,bits),population(k,width,rest))

def lower_cells(+width: Nat,+low: Nat,+high: Nat,board: Grid.Grid(width,Nat.add(low,high))) -> Nat:
  population(low,width,Grid.transpose(width,low,Bands.lower_columns(width,low,high,board)))

def Tall(+low: Nat,columns: +List<U32>) -> Data:
  match columns:
    case Nil{}: Unit
    case Con{head,rest}: Sigma<&2,&2,{Nat.is_le(low,Game.height(head)) == True{} : Bool},_ => Tall(low,rest)>

# Guarantees: counting the occupied cells of the column grid agrees with the count in its physical row grid.
# Why it matters: the lower row sweep counts exactly the same cells as the native column reader.
law codec_roof_grid_population_transpose:
  for +lines: Nat
  for +width: Nat
  for +grid: Grid.Grid(lines,width)
  {population(width,lines,Grid.transpose(lines,width,grid)) == population(lines,width,grid) : Nat}

# Guarantees: the catalog's whole-board population is the sum of the lower row population and the catalog population of the upper masks.
# Why it matters: the full-board occupancy residue can use exactly the counts attached to the two represented layouts.
law codec_roof_bands_catalog_cells:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +board: Grid.Grid(width,Nat.add(low,high))
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  {Count.cells(Catalog.measure(Grid.native_columns(width,Nat.add(low,high),board))) ==
    Nat.add(lower_cells(width,low,high,board),Count.cells(Catalog.measure(Bands.native_upper(width,low,high,board)))) : Nat}

# Guarantees: if all columns reach the cut, the whole-board hole count is the sum of the lower vacancies and upper column holes.
# Why it matters: the native join's separate hole charges enforce the catalog cap for every reconstructed board in the tall roof domain.
law codec_roof_bands_catalog_holes:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +board: Grid.Grid(width,Nat.add(low,high))
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  for tall: Tall(low,Grid.native_columns(width,Nat.add(low,high),board))
  {Count.holes(Catalog.measure(Grid.native_columns(width,Nat.add(low,high),board))) ==
    Nat.add(Nat.sub(Nat.mul(width,low),lower_cells(width,low,high,board)),Count.holes(Catalog.measure(Bands.native_upper(width,low,high,board)))) : Nat}
