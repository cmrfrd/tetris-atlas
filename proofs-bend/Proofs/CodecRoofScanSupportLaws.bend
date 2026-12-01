import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofGroupsLaws.bend as G

# 132. Coefficient invariants through the native grouped scan

def Advance(~P: S.BinCheck(),~Q: S.HistogramCheck(),~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key) -> Type:
  @+byte: Upper.Byte -> @+before: Upper.Cursor -> @+column: U32 -> @+depth: Nat -> @+allowance: Nat ->
  @+shapes: +List<Game.Shape> -> @+cap: Nat -> @+border: Frontier.Border -> @+limit: Nat ->
  @+bins: +List<Weights.Bin> -> @+fuel: Nat -> @target: Merge.Target ->
  {Nat.is_le(depth,31n) == True{} : Bool} -> G.Small(7n,byte) -> P(limit,bins) -> S.TargetChecked(~P,~Q,Nat.add(limit,7n),target) ->
  S.MeteredChecked(~P,~Q,Nat.add(limit,7n),Merge.advance(~join,~project,
    Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,byte,bins,fuel,target))

# Guarantees: when each original byte preserves a coefficient invariant, the whole grouped scan preserves it.
# Why it matters: the scan's skips, slots and fuel exits share the same proof for hole bounds and normalized counts.
law codec_roof_grouped_scan_checked:
  for ~P: S.BinCheck()
  for ~Q: S.HistogramCheck()
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for ~advance: Advance(~P,~Q,~join,~project)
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
  for prior: S.LayerChecked(~P,limit,source)
  for checked: S.TargetChecked(~P,~Q,Nat.add(limit,7n),target)
  S.MeteredChecked(~P,~Q,Nat.add(limit,7n),Merge.scan_layer(~join,~project,
    Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target))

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
