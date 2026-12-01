import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofPhysicalRowLaws.bend as Row

# 233. Physical lower layout produced by the native sweep

def native_bits(+row: Nat,+fixed: +List<Count.Fixed>,columns: +List<U32>) -> +List<Bool>:
  Assembly.bits(Row.width(Row.constraints(row,fixed)),Sweep.native_word(row,fixed,columns))

def physical_rows(count: Nat,+first: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+after: Assembly.Layout) -> Assembly.Layout:
  match count:
    case 0n: after
    case 1n+k: Assembly.RowLayout{native_bits(first,fixed,columns),physical_rows(k,1n+first,fixed,columns,after)}

# Guarantees: the layout read by the actual sweep consists of the native board's rows in increasing physical row order, independent of whether the layout passes the gates.
# Why it matters: a canonical board with a conflicting prefix still projects to the same cell assignment whose occurrence can be tested.
law codec_roof_native_sweep_layout:
  for +rows: Nat
  for +slots: Nat
  for +width: Nat
  for +fixed: +List<Count.Fixed>
  for +columns: +List<U32>
  {Eligible.layout(Sweep.inspected(rows,slots,width,fixed,Sweep.native_rows(rows,fixed,columns))) ==
    physical_rows(rows,0n,fixed,columns,Assembly.Ground{}) : Assembly.Layout}
