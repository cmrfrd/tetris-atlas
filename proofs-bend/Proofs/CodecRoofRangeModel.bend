import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentativeLaws.bend as Rep

def options(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+column: Nat,+limit: Nat) -> +List<+List<Upper.Byte>>:
  Range.narrow(column,limit,Bound.columns(Upper.masks(10n,prefix),ones,zeros))

def context(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+column: Nat,+limit: Nat) -> Range.Query:
  Range.Query{Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},column,limit}

def physical(+prefix: +List<Bool>,+cap: Nat,+schedule: +List<+List<Upper.Byte>>) -> Nat:
  +plan = Frontier.compile()
  Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,Rep.border(plan)},
    Upper.stages(schedule,Rep.checks(plan))))

def spectrum(+schedule: +List<+List<Upper.Byte>>,+depth: Nat,+cap: Nat,+fuel: Nat) -> Merge.Spectrum:
  Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,schedule,Merge.layout_limited(depth,2097152n),cap,fuel,Frontier.compile())
