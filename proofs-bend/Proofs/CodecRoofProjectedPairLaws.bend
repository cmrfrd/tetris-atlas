import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofNativeRowsLaws.bend as Native
import ./CodecRoofPairCarrierLaws.bend as Carrier

# 234. Agreement of the whole-board and native projections

def native_pair(+rows: Nat,+slots: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Pairs.BandPair:
  +swept = Sweep.inspected(rows,slots,limit,fixed,Sweep.native_rows(rows,fixed,columns))
  Pairs.BandPair{Eligible.layout(swept),Upper.shifted_layout(rows,columns)}

# Guarantees: projecting either the typed board or its native column masks produces the same complete raw pair, including boards that fail the inspected gates.
# Why it matters: exact native pair multiplicity now applies to the very same representation used by the inverse from pairs to physical boards.
law codec_roof_native_pair_projection:
  for +rows: Nat
  for +width: Nat
  for +slots: Nat
  for +limit: Nat
  for +board: Grid.Grid(width,Nat.add(rows,8n))
  for +fixed: +List<Count.Fixed>
  for +wide: {Native.fixed_width(fixed) == width : Nat}
  for +inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}
  {Carrier.project(rows,width,board) ==
    native_pair(rows,slots,limit,fixed,Grid.native_columns(width,Nat.add(rows,8n),board)) : Pairs.BandPair}
