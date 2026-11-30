import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/Game.bend as Game
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofLayerLaws.bend as Ready

# 122. Full-table correspondence of the native roof scheduler

def charge(stages: +List<Upper.Stage>) -> Nat:
  Nat.mul(List.length(&2,Upper.Stage,stages),7n)

def Fits(+limit: Nat,+stages: +List<Upper.Stage>) -> Data:
  {Nat.is_le(Nat.add(limit,charge(stages)),70n) == True{} : Bool}

def full_scan(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  plan: Merge.Layout,options: +List<Upper.Byte>,shapes: +List<Game.Shape>,cap: Nat,border: Frontier.Border,
  source: Merge.Layer,fuel: Nat,target: Merge.Target) -> Merge.Metered:
  Merge.Layout{+depth,slots,limit,allowance,mask} = plan
  Merge.Layer{table,_,_} = source
  Span.scan(~join,~project,Insert.last_slot(depth),0,Groups.choices(~Groups.representative,options),
    Merge.Step{Merge.Layout{depth,slots,limit,allowance,mask},shapes,cap,border},Merge.Running{fuel,target},table)

def LayersSame(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +stages: +List<Upper.Stage>,+layout: Merge.Layout,+cap: Nat,+border: Frontier.Border,-source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes) -> Data:
  {Merge.layers(~full_scan(~join,~project),stages,layout,cap,border,source,fuel,peak) ==
   Merge.layers(~Merge.scan_layer(~join,~project),stages,layout,cap,border,source,fuel,peak) : Merge.Spectrum}

# Guarantees: the span and full-table schedulers agree from every certified input layer.
# Why it matters: successful stages carry the invariant to later stages, and the entire spectrum and cutoff receipt are equal.
law codec_roof_layers_full_scan_exact:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +stages: +List<Upper.Stage>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +border: Frontier.Border
  for source: Merge.Layer
  for +fuel: Nat
  for +peak: Merge.Sizes
  for +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for checked: Ready.Ready(depth,source)
  LayersSame(~join,~project,stages,Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak)

# Guarantees: the production seed and schedule construction produce the same spectrum using either scan.
# Why it matters: the induction starts from the actual initialized table and uses every scheduled stage.
law codec_roof_begin_full_scan_exact:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +schedule: +List<+List<Upper.Byte>>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +fuel: Nat
  for compiled: Frontier.Plan
  for +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  {Merge.begin(~full_scan(~join,~project),~project,schedule,Merge.layout_limited(depth,allowance),cap,fuel,compiled) ==
   Merge.begin(~Merge.scan_layer(~join,~project),~project,schedule,Merge.layout_limited(depth,allowance),cap,fuel,compiled) : Merge.Spectrum}

# Guarantees: the public merge query with native coefficient addition returns exactly the full-table reference report.
# Why it matters: the change of scan range preserves the final count or cutoff, the charged transitions and the recorded peak sizes.
law codec_roof_query_full_scan_exact:
  for ~project: Upper.Cursor -> Merge.Key
  for cache: Maybe<&1,Band.Cache>
  for +schedule: +List<+List<Upper.Byte>>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +fuel: Nat
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  {Merge.query_with(~full_scan(~Weights.add,~project),~project,cache,schedule,Merge.layout_limited(depth,allowance),cap,fuel) ==
   Merge.query(~project,cache,schedule,Merge.layout_limited(depth,allowance),cap,fuel) : Merge.Report}

# Guarantees: the native schedule built from any 10-column prefix masks has at most ten stages.
# Why it matters: seven holes per stage suffice for the 70-hole terminal histogram bound.
law codec_roof_prefix_stages_bounded:
  for +prefix: +List<Bool>
  for +plans: +List<+List<Game.Shape>>
  {Nat.is_le(List.length(&2,Upper.Stage,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)),10n) == True{} : Bool}
