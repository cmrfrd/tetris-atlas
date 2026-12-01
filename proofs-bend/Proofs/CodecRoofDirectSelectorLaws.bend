import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardModel.bend as Direct
import ./CodecRoofTerminalBin.bend as Bin

# 177. Selector agreement for the direct continuation count

# Guarantees: using a fixed callback or a runtime selection mode gives the same count whenever their columns agree.
# Why it matters: the actual grouped scheduler's selector can share the production reference count without interpreting a second recursion.
law codec_roof_direct_selectors_agree:
  for ~C: Data
  for ~project: Upper.Cursor -> Merge.Key
  for ~select: C -> Upper.Byte -> U32
  for ~mode: C
  for ~fixed: Upper.Byte -> U32
  for ~agrees: @+byte: Upper.Byte -> {fixed(byte) == select(mode,byte) : U32}
  for +stages: +List<Upper.Stage>
  for +query: Bin.Bin
  for +key: Merge.Key
  for +holes: Nat
  for +odd: Bool
  {Direct.fixed_score(~project,~fixed,stages)(query,key,holes,odd) ==
    Direct.score(~C,~project,~select,mode,stages)(query,key,holes,odd) : Nat}
