import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row

# 264. Empty column options in a masked roof scan

def allowed(+prefix: +List<Bool>,+ones: U32,+zeros: U32) -> Bool:
  List.all(&2,+List<Upper.Byte>,Upper.nonempty,Bound.columns(Upper.masks(10n,prefix),ones,zeros))

# Guarantees: if any masked column has no options, the physical reference is empty and the production scan returns exact zero with zero work.
# Why it matters: the fast guard handles every empty column at every fuel budget.
law codec_roof_masked_empty_column:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +cap: Nat
  for +depth: Nat
  for +fuel: Nat
  for +query: Relaxed.Query
  for +absent: {allowed(prefix,ones,zeros) == False{} : Bool}
  {Relaxed.from_stages(query,Upper.stages(Bound.columns(Upper.masks(10n,prefix),ones,zeros),Rep.checks(Frontier.compile()))) == [] : +List<Row.Entry>} &
    {Bound.measure(Relaxed.full_height(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel) ==
      Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}

# Guarantees: a masked charged scan with any empty column option list matches the empty physical reference and emits exact zero with zero work.
# Why it matters: the fast guard returns a valid zero even when no scheduler frame is entered.
law codec_roof_charged_masked_empty_column:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +cap: Nat
  for +depth: Nat
  for +fuel: Nat
  for +query: Relaxed.Query
  for +absent: {allowed(prefix,ones,zeros) == False{} : Bool}
  {Relaxed.from_stages(query,Upper.stages(Bound.columns(Upper.masks(10n,prefix),ones,zeros),Rep.checks(Frontier.compile()))) == [] : +List<Row.Entry>} &
    {Bound.measure_with(~Merge.scan_charged,Relaxed.full_height(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel) ==
      Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}
