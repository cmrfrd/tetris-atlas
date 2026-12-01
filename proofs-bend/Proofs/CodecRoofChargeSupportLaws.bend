import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofGroupsLaws.bend as Original

# 298. Hole support through a native counted-charge scan

# Guarantees: each returned destination preserves the source hole bound plus seven after a complete charged stage.
# Why it matters: the terminal scan receives its finite geometric hole budget from its own preceding stages.
law codec_roof_charged_scan_support:
  for source: Merge.Layer
  for +raw: +List<Upper.Byte>
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +limit: Nat
  for +fuel: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for byte_bounds: Original.BytesFit(7n,raw)
  for prior: Support.LayerSupport(limit,source)
  for checked: Support.TargetSupport(Nat.add(limit,7n),target)
  Support.MeteredSupport(Nat.add(limit,7n),Merge.scan_charged(Merge.layout_limited(depth,allowance),raw,shapes,cap,border,source,fuel,target))
