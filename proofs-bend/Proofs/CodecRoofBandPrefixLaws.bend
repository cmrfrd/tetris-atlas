import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofNativeRowsLaws.bend as Sweep
import ./CodecRoofPrefixLaws.bend as Prefix

# 213. Prefix and sweep observations of the complete band layout

def upper_fits(+cut: Nat,fixed: +List<Count.Fixed>,upper: +List<U32>) -> Bool:
  match fixed upper:
    case Nil{} Nil{}: True{}
    case Con{Count.Fixed{ones,zeros},rest} Con{bits,tail}:
      Bool.and(Upper.matches(bits,U32.shrn(ones,cut),U32.shrn(zeros,cut)),upper_fits(cut,rest,tail))
    case _ _: False{}

# Guarantees: the complete board prefix equals the combined mask test of the lower cells and the actual upper band words.
# Why it matters: reconstructing the two bands cannot add or omit a prefix requirement.
law codec_roof_bands_prefix_exact:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +prefix: +List<Bool>
  for +board: Grid.Grid(width,Nat.add(low,high))
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  {Prefix.observed(width,prefix,Grid.native_columns(width,Nat.add(low,high),board)) ==
    Bool.and(Eligible.column_masks(low,Upper.masks(width,prefix),Grid.native_columns(width,Nat.add(low,high),board)),
      upper_fits(low,Upper.masks(width,prefix),Bands.native_upper(width,low,high,board))) : Bool}

# Guarantees: each top-first row in the native sweep observes exactly the same cell as the bottom-origin lower band at the reversed row index.
# Why it matters: the enumerated lower row language and the geometric band split use the same row order after the coordinate conversion.
law codec_roof_bands_sweep_cell:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +fixed: +List<Count.Fixed>
  for +board: Grid.Grid(width,Nat.add(low,high))
  for +depth: Nat
  for +column: Nat
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  for +in_band: {Nat.is_lt(depth,low) == True{} : Bool}
  for +in_width: {Nat.is_lt(column,Sweep.fixed_width(fixed)) == True{} : Bool}
  {Grid.cell(low,Sweep.fixed_width(fixed),Sweep.grid_of(low,fixed,Sweep.words(low,fixed,Grid.native_columns(width,Nat.add(low,high),board))),depth,column) ==
    Grid.cell(low,width,Grid.transpose(width,low,Bands.lower_columns(width,low,high,board)),Nat.sub(low,1n+depth),column) : Bool}
