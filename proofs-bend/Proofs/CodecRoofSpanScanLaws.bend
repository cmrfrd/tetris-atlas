import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./Bits.bend as Bits

# 120. Certified native merge scans

def FullScanSame(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,-table: Array<Merge.Slot>,+depth: Nat,+span: Merge.Span,
  +options: +List<Groups.Choice>,+step: Merge.ScanStep,-state: Merge.Metered) -> Type:
  {Span.scan(~join,~project,Insert.last_slot(depth),0,options,step,state,table) ==
    Merge.scan_span(~join,~project,span,options,step,table,state) : Merge.Metered}

# Guarantees: on a certified layer, the entire native scan and the span scan return the same metered outcome.
# Why it matters: an outside-open certificate supplies every read hypothesis for the optimization.
law codec_roof_span_certified_exact:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +span: Merge.Span
  for table: Array<Merge.Slot>
  for +depth: Nat
  for +options: +List<Groups.Choice>
  for +step: Merge.ScanStep
  for state: Merge.Metered
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for bounded: Span.Within(span,Insert.last_slot(depth))
  for evidence: Insert.Invariant(table,span,0,Bits.word_range(depth))
  FullScanSame(~join,~project,table,depth,span,options,step,state)

# Guarantees: the actual merge stage's grouped span scan equals a full native table scan on a certified layer.
# Why it matters: grouping, the cutoff result, and the remaining work are preserved at the production entry point.
law codec_roof_scan_layer_exact:
  for ~join: Merge.CoefficientJoin()
  for ~project: Upper.Cursor -> Merge.Key
  for +plan: Merge.Layout
  for +options: +List<Upper.Byte>
  for +shapes: +List<Game.Shape>
  for +cap: Nat
  for +border: Frontier.Border
  for table: Array<Merge.Slot>
  for sizes: Merge.Sizes
  for +span: Merge.Span
  for remaining: Nat
  for target: Merge.Target
  for depth_ok: {Nat.is_le(Merge.plan_depth(plan),31n) == True{} : Bool}
  for bounded: Span.Within(span,Insert.last_slot(Merge.plan_depth(plan)))
  for evidence: Insert.Invariant(table,span,0,Bits.word_range(Merge.plan_depth(plan)))
  {Span.scan(~join,~project,Insert.last_slot(Merge.plan_depth(plan)),0,Groups.choices(~Groups.representative,options),
      Merge.Step{plan,shapes,cap,border},Merge.Running{remaining,target},table) ==
    Merge.scan_layer(~join,~project,plan,options,shapes,cap,border,Merge.Layer{table,sizes,span},remaining,target) : Merge.Metered}
