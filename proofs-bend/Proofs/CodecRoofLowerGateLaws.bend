import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofNativeEligibilityLaws.bend as Native
import ./CodecRoofWeightedPolynomialLaws.bend as Join

# 236. Physical acceptance and occupied-cell total of the lower band

def population(rows: Nat,+columns: +List<U32>) -> Nat:
  match rows:
    case 0n: 0n
    case 1n++k: Nat.add(Native.row_cells(k,columns),population(k,columns))

def proper_rows(rows: Nat,+limit: Nat,+columns: +List<U32>) -> Bool:
  match rows:
    case 0n: True{}
    case 1n++k: Bool.and(Native.proper(limit,Native.row_cells(k,columns)),proper_rows(k,limit,columns))

def lower_gate(+rows: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Bool:
  Bool.and(Native.column_masks(rows,fixed,columns),proper_rows(rows,limit,columns))

# Guarantees: with one slot per possible occupied-cell total, the actual lower inspection returns the physical population exactly when the lower prefix and row gates both pass.
# Why it matters: the capacity check contributes no extra rejection when the full 12-by-10 lower band qualifies for the joint budget.
law codec_roof_lower_gate_population:
  for +rows: Nat
  for +width: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  for +inside: {Nat.is_le(rows,32n) == True{} : Bool}
  for +sized: {List.length(&2,U32,columns) == width : Nat}
  for +aligned: Native.SameWidth(fixed,columns)
  {Native.total(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,Sweep.native_rows(rows,fixed,columns))) ==
    Choices.keep(lower_gate(rows,width,fixed,columns),population(rows,columns)) : Maybe<&2,Nat>}
