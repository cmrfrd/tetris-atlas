import Base
import ../Tetris/CodecRoofBound.bend as Mask
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofStageBudget.bend as Budget

# 133. Seven-hole bounds for the production prefix schedule

def StageFit(stages: +List<Upper.Stage>) -> Data:
  Budget.StageFit(stages)

# Guarantees: the Boolean byte bound supplies the seven-hole proof for each byte of the column.
# Why it matters: the grouped scan can consume the proof without expanding the finite options generator.
law codec_roof_schedule_bytes_fit:
  for +bytes: +List<Upper.Byte>
  for +yes: {Upper.bytes_bounded(bytes) == True{} : Bool}
  G.BytesFit(7n,bytes)

# Guarantees: every stage of the exact prefix-derived column schedule contains only bytes costing at most seven holes.
# Why it matters: the scheduler can use this witness for the actual masked column generator at every prefix.
law codec_roof_prefix_schedule_bytes_bounded:
  for +prefix: +List<Bool>
  for +plans: +List<+List<Game.Shape>>
  StageFit(Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans))

# Guarantees: every actual forced-row choice satisfies the scheduler's seven-hole bound.
# Why it matters: the relaxed native spectrum can use the same upper histogram and fuel laws.
law codec_roof_masked_schedule_bytes_bounded:
  for +fixed: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  StageFit(Upper.stages(Mask.columns(fixed,ones,zeros),plans))
