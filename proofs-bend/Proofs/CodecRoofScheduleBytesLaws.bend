import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofUpperLaws.bend as Bound
import ./CodecRoofGroupsLaws.bend as G

# 133. Seven-hole bounds for the production prefix schedule

def StageFit(stages: +List<Upper.Stage>) -> Data:
  match stages:
    case Nil{}: Unit
    case Con{Upper.Stage{options,_},tail}:
      Sigma<&2,&2,{Bound.bounded(options) == True{} : Bool},_ => StageFit(tail)>

# Guarantees: the Boolean byte bound supplies the seven-hole proof for each byte of the column.
# Why it matters: the grouped scan can consume the proof without expanding the finite options generator.
law codec_roof_schedule_bytes_fit:
  for +bytes: +List<Upper.Byte>
  for +yes: {Bound.bounded(bytes) == True{} : Bool}
  G.BytesFit(7n,bytes)

# Guarantees: every stage of the exact prefix-derived column schedule contains only bytes costing at most seven holes.
# Why it matters: the scheduler can use this witness for the actual masked column generator at every prefix.
law codec_roof_prefix_schedule_bytes_bounded:
  for +prefix: +List<Bool>
  for +plans: +List<+List<Game.Shape>>
  StageFit(Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans))
