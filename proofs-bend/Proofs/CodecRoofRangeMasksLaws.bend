import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./CodecRoofChargeLimitLaws.bend as Limit
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 434. Forced rows in range-restricted roof schedules

def available(schedule: +List<+List<Upper.Byte>>) -> Bool:
  List.all(&2,+List<Upper.Byte>,Upper.nonempty,schedule)

# Guarantees: a schedule that permits every column after range restriction already permitted every column before restriction.
# Why it matters: the range scan cannot revive an impossible row-correction branch.
law codec_roof_range_availability:
  for +column: Nat
  for +limit: Nat
  for +schedule: +List<+List<Upper.Byte>>
  for +available_after: {available(Range.narrow(column,limit,schedule)) == True{} : Bool}
  {available(schedule) == True{} : Bool}

# Guarantees: the real forced-row range schedule counts the row-filtered mass of the same range population.
# Why it matters: the row-correction recursion can partition one fixed range population without changing its lower completion weights.
law codec_roof_range_forced_mass:
  for +fixed: +List<Count.Fixed>
  for +shapes: +List<+List<Game.Shape>>
  for +query: Relaxed.Query
  for +column: Nat
  for +limit: Nat
  for +ones: U32
  for +zeros: U32
  {Relaxed.mass(Relaxed.from_stages(query,Upper.stages(Range.narrow(column,limit,Bound.columns(fixed,ones,zeros)),shapes))) ==
    Row.count(0n,ones,zeros,Relaxed.from_stages(query,Upper.stages(Range.narrow(column,limit,Upper.columns(fixed)),shapes))) : Nat}

# Guarantees: range narrowing preserves the ten-column scheduler's total hole allowance, byte bounds and option-count limits.
# Why it matters: the ordinary charged scheduler and digit proofs apply unchanged to the exact range schedule.
law codec_roof_range_scheduler_bounds:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +column: Nat
  for +limit: Nat
  for +plans: +List<+List<Game.Shape>>
  -stages = Upper.stages(Range.narrow(column,limit,Bound.columns(Upper.masks(10n,prefix),ones,zeros)),plans)
  Budget.Fits(0n,stages) & (Budget.StageFit(stages) & Limit.StagesFit(240n,stages))
