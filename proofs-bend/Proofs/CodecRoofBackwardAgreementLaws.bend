import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardLaws.bend as Fold
import ./CodecRoofBackwardModel.bend as Direct
import ./CodecRoofTerminalBin.bend as Bin

# 169. Agreement of direct and folded backward scores

# Guarantees: matching byte selectors give identical backward scores for every schedule and initial label.
# Why it matters: the scheduler's weighted continuation fold may be read as a direct count of continuations.
law codec_roof_backward_model_agrees:
  for ~C: Data
  for ~project: Upper.Cursor -> Merge.Key
  for ~represent: C -> Upper.Byte -> U32
  for ~mode: C
  for ~chosen: Upper.Byte -> U32
  for ~same: @+byte: Upper.Byte -> {chosen(byte) == represent(mode,byte) : U32}
  for +schedule: +List<Upper.Stage>
  for +query: Bin.Bin
  for +key: Merge.Key
  for +holes: Nat
  for +odd: Bool
  {Fold.score(~project,~chosen,schedule)(query,key,holes,odd) ==
    Direct.score(~C,~project,~represent,mode,schedule)(query,key,holes,odd) : Nat}
