import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./Bits.bend as Bits

# 121. Preservation of the destination layer invariant

def Ready(+depth: Nat, layer: Merge.Layer) -> Data:
  Merge.Layer{table,_,span} = layer
  Sigma<&2,&2,Insert.Bounded(depth,Some{Merge.Layer{table,Merge.Size{0n,0n},span}}),
    _ => Insert.Invariant(table,span,0,Bits.word_range(depth))>

def MaybeReady(+depth: Nat, result: Maybe<&1,Merge.Layer>) -> Data:
  match result:
    case None{}: Unit
    case Some{layer}: Ready(depth,layer)

def TargetReady(+depth: Nat, target: Merge.Target) -> Data:
  match target:
    case Merge.More{layer}: Ready(depth,layer)
    case Merge.Last{_}: Unit

def ReadyMeter(+depth: Nat, run: Merge.Metered) -> Data:
  match run:
    case Merge.Running{_,target}: TargetReady(depth,target)
    case _: Unit

# Guarantees: a fresh native layer satisfies the complete shape, span and open-read invariant.
# Why it matters: each middle stage begins with a certified destination.
law codec_roof_fresh_ready:
  for plan: Merge.Layout
  Ready(Merge.plan_depth(plan),Merge.fresh(plan))

# Guarantees: the actual seeded layer satisfies the same invariant as fresh and scanned layers.
# Why it matters: the scheduler starts from a certified source.
law codec_roof_seed_ready:
  for +depth: Nat
  for +allowance: Nat
  for +key: Merge.Key
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  Ready(depth,Merge.seeded_layer(Merge.layout_limited(depth,allowance),key))

# Guarantees: the native grouped scan preserves the destination layer invariant through all transfers.
# Why it matters: any layer returned by a successful stage is certified for the next stage.
law codec_roof_grouped_scan_ready:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for source: Merge.Layer
  for +options: +List<Upper.Byte>
  for +depth: Nat
  for +allowance: Nat
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for +fuel: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for checked: TargetReady(depth,target)
  ReadyMeter(depth,Merge.scan_layer_with(~join,~project,Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target))
