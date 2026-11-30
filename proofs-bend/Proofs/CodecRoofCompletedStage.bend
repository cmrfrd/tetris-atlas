import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecArrayUpdate.bend as U
import ./CodecRoofGroupMass.bend as GroupProof
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayer.bend as LayerProof
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanObservation.bend as Span
import ./CodecRoofSpanTotal.bend as SpanProof
import ./CodecRoofSpanTotalLaws.bend as Total
import ./CodecRoofWeightedLayer.bend as WeightedProof
import ./CodecRoofSpanMassLaws.bend as SpanMass
import ./CodecRoofSpanMass.bend as ScanProof
import ./CodecRoofWholeSource.bend as WholeProof
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofCompletedStageLaws.bend as Laws

def native_step(~C: Data,~join: Merge.CoefficientJoin(),
  ~mass: Digits.Number -> Nat,~score: Label.Score(~C),
  ~adds: Observe.JoinAdds(~C,~join,~Label.measure(~C,~mass,~score)),
  ~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,stage: Upper.Stage,
  +tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})) ->
  Laws.Count(~C,~join,~mass,~score,~project,context,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel):
  match stage:
    case Upper.Stage{+raw,+shapes}:
      ((perfect,bounded),padding) = ready
      +column : Whole.Column<C> = Whole.Column{context,cap,stage}
      +pass = Whole.pass(~C,~Groups.representative,column,depth,allowance,border)
      +source_amount = Span.observed_span(~C,~Label.measure(~C,~mass,~score),~project,context,pass,span,U.build(Merge.Slot,tree))
      +slot_amount = ArrayMass.total(~Merge.Slot,~Span.observed_slot(~C,~Label.measure(~C,~mass,~score),~project,context,pass),U.build(Merge.Slot,tree))
      +expected = Whole.layer_before(~C,~mass,~score,~project,~Groups.representative,column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
      -outcome = Laws.run(~join,~project,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel)
      GroupProof.adjust(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),source_amount,expected,outcome,
        Equal.trans(Nat,source_amount,slot_amount,expected,
          Total.codec_roof_span_observes_whole(~C,~Label.measure(~C,~mass,~score),~project,context,pass,
            U.build(Merge.Slot,tree),span,depth,scope,perfect,bounded,padding),
          Whole.codec_roof_whole_source_score(~C,~mass,~score,~project,~Groups.representative,context,cap,stage,
            depth,allowance,border,U.build(Merge.Slot,tree))),
        SpanMass.codec_roof_grouped_scan_observation(~C,~join,~Label.measure(~C,~mass,~score),
          ~adds,~WeightedProof.empty(~C,~mass,~score),~project,context,depth,allowance,cap,shapes,border,raw,
          Merge.Layer{U.build(Merge.Slot,tree),sizes,span},Merge.fresh(Merge.layout_limited(depth,allowance)),fuel,0n,scope,
          Observe.codec_roof_fresh_observation_zero(~C,~Label.measure(~C,~mass,~score),context,Merge.layout_limited(depth,allowance))))

def on_snapshot(~C: Data,~join: Merge.CoefficientJoin(),
  ~mass: Digits.Number -> Nat,~score: Label.Score(~C),
  ~adds: Observe.JoinAdds(~C,~join,~Label.measure(~C,~mass,~score)),
  ~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,+stage: Upper.Stage,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},snapshot: U.Snapshot(Merge.Slot,table)) ->
    Ready.Ready(depth,Merge.Layer{table,sizes,span}) ->
    Laws.Count(~C,~join,~mass,~score,~project,context,cap,depth,allowance,border,stage,Merge.Layer{table,sizes,span},fuel):
  (+tree,same) = snapshot
  %same : Ready.Ready(depth,Merge.Layer{_,sizes,span}) ->
    Laws.Count(~C,~join,~mass,~score,~project,context,cap,depth,allowance,border,stage,Merge.Layer{_,sizes,span},fuel)
  ready => native_step(~C,~join,~mass,~score,~adds,~project,context,cap,depth,allowance,border,stage,tree,sizes,span,fuel,scope,ready)

def Laws.codec_roof_completed_stage_score(C,join,mass,score,adds,project,context,cap,depth,allowance,border,stage,source,fuel,scope,ready):
  Merge.Layer{table,sizes,span} = source
  on_snapshot(~C,~join,~mass,~score,~adds,~project,context,cap,depth,allowance,border,stage,table,sizes,span,fuel,scope,
    U.snapshot(Merge.Slot,table))(ready)
