import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofNativeEligibilityLaws.bend as Native
import ./CodecRoofNativeRowsLaws.bend as Width
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofWeightedPolynomialLaws.bend as Join

# 237. Canonical lower-band gate and population of a physical board

def band(+rows: Nat,+width: Nat,board: Grid.Grid(width,Nat.add(rows,8n))) -> Grid.Grid(rows,width):
  Grid.transpose(width,rows,Bands.lower_columns(width,rows,8n,board))

def expected(+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+board: Grid.Grid(width,Nat.add(rows,8n))) -> Maybe<&2,Nat>:
  +cols = Grid.native_columns(width,Nat.add(rows,8n),board)
  +lower = band(rows,width,board)
  Choices.keep(Bool.and(Native.column_masks(rows,fixed,cols),Rows.proper_rows(rows,width,lower)),Stats.population(rows,width,lower))

# Guarantees: the real lower-band inspector of a typed board accepts exactly the lower prefix and canonical row gate and returns the canonical lower occupied-cell count.
# Why it matters: the lower half of the exact board occurrence condition can use the same row and population definitions as the full catalog.
law codec_roof_physical_lower_gate_population:
  for +rows: Nat
  for +width: Nat
  for +fixed: +List<Count.Fixed>
  for +board: Grid.Grid(width,Nat.add(rows,8n))
  for +inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}
  for +wide: {Width.fixed_width(fixed) == width : Nat}
  {Native.total(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,
    Sweep.native_rows(rows,fixed,Grid.native_columns(width,Nat.add(rows,8n),board)))) ==
    expected(rows,width,fixed,board) : Maybe<&2,Nat>}

def with_full_prefix(+rows: Nat,+width: Nat,+prefix: +List<Bool>,+board: Grid.Grid(width,Nat.add(rows,8n))) -> Maybe<&2,Nat>:
  +cols = Grid.native_columns(width,Nat.add(rows,8n),board)
  +lower = band(rows,width,board)
  Choices.keep(Bool.and(Prefix.observed(width,prefix,cols),Rows.proper_rows(rows,width,lower)),Stats.population(rows,width,lower))

# Guarantees: when the upper masks fit, the lower inspector returns the canonical population exactly when the complete board matches the prefix and passes the lower row test.
# Why it matters: for a valid upper word, the pair predicate uses the codec's full column-major prefix, including prefixes that cross the band cut.
law codec_roof_physical_lower_full_prefix:
  for +rows: Nat
  for +width: Nat
  for +prefix: +List<Bool>
  for +board: Grid.Grid(width,Nat.add(rows,8n))
  for +inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}
  for fits: {Upper.fits_masks(rows,Upper.masks(width,prefix),Upper.shifted_layout(rows,Grid.native_columns(width,Nat.add(rows,8n),board))) == True{} : Bool}
  {Native.total(Sweep.inspected(rows,1n+Join.area(rows,width),width,Upper.masks(width,prefix),
    Sweep.native_rows(rows,Upper.masks(width,prefix),Grid.native_columns(width,Nat.add(rows,8n),board)))) ==
    with_full_prefix(rows,width,prefix,board) : Maybe<&2,Nat>}
