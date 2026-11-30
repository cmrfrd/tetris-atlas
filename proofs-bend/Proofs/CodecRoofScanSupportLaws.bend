import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofGroupsLaws.bend as G

# 132. Hole support through the native grouped scan

# Guarantees: the production grouped scan preserves the next column's hole bound on any returned destination layer.
# Why it matters: every native read supplies the source spectrum bound, including repeated reads and skipped groups.
law codec_roof_grouped_scan_support:
  for ~project: Upper.Cursor -> Merge.Key
  for source: Merge.Layer
  for +options: +List<Upper.Byte>
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +limit: Nat
  for +fuel: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for byte_bounds: G.BytesFit(7n,options)
  for prior: S.LayerSupport(limit,source)
  for checked: S.TargetSupport(Nat.add(limit,7n),target)
  S.MeteredSupport(Nat.add(limit,7n),Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target))
