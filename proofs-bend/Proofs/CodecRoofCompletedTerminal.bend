import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecArrayUpdate.bend as U
import ./CodecRoofGroupsLaws.bend as Fit
import ./CodecRoofLayer.bend as ReadyProof
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofSpanObservation.bend as Span
import ./CodecRoofSpanTotal.bend as SpanProof
import ./CodecRoofSpanTotalLaws.bend as Total
import ./CodecRoofTerminalChoiceMass.bend as ChoiceProof
import ./CodecRoofTerminalChoiceMassLaws.bend as Choice
import ./CodecRoofTerminalMassLaws.bend as Terminal
import ./CodecRoofTerminalObservation.bend as Bin
import ./CodecRoofTerminalSpanMass.bend as TerminalProof
import ./CodecRoofTerminalSpanMassLaws.bend as Native
import ./CodecRoofWholeSource.bend as WholeProof
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofCompletedTerminalLaws.bend as Laws

# Keep the layout symbolic until its depth and allowance are related to the source certificate.
def count_tree(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  pass: Choice.Pass,
  +raw: +List<Upper.Byte>,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+limit: Nat,+initial: Nat,
  table: Array<Digits.Number>,
  +scope: {Nat.is_le(Merge.plan_depth(Choice.layout(pass)),31n) == True{} : Bool},
  ready: Ready.Ready(Merge.plan_depth(Choice.layout(pass)),Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  valid: Choice.Domain(pass),support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Fit.BytesFit(7n,raw),
  known: Terminal.HistogramTotal(~mass,Choice.depth(pass),Choice.index(pass),initial,table)) ->
  Laws.Count(~join,~mass,~project,pass,raw,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,initial,table):
  match pass:
    case Choice.Pass{+layout,+shapes,+cap,+border,+holes,+odd,+read}:
      ((perfect,bounded),padding) = ready
      +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
      +stage : Upper.Stage = Upper.Stage{raw,shapes}
      +column : Whole.Column<Bin.Bin> = Whole.Column{query,cap,stage}
      +opts = Groups.choices(~Groups.representative,raw)
      +pass_before = Choice.source_pass(pass,opts)
      +observed = Native.layer_amount(~mass,~project,pass,opts,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
      +slots = ArrayMass.total(~Merge.Slot,~Span.observed_slot(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Bin.score),~project,query,pass_before),U.build(Merge.Slot,tree))
      +expected = Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~project,~Groups.representative,column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
      -outcome = Merge.scan_layer(~join,~project,layout,raw,shapes,cap,border,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,Merge.Last{table})
      ChoiceProof.total_adjust(~mass,Choice.depth(pass),read,Nat.add(initial,observed),Nat.add(initial,expected),outcome,
        Equal.cong(Nat,Nat,n => Nat.add(initial,n),observed,expected,
          Equal.trans(Nat,observed,slots,expected,
            Total.codec_roof_span_observes_whole(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Bin.score),~project,query,pass_before,
              U.build(Merge.Slot,tree),span,Merge.plan_depth(layout),scope,perfect,bounded,padding),
            Whole.codec_roof_whole_source_score(~Bin.Bin,~mass,~Bin.score,~project,~Groups.representative,query,cap,stage,
              Merge.plan_depth(layout),Choice.allowed_bins(layout),border,U.build(Merge.Slot,tree)))),
        Native.codec_roof_terminal_scan_mass(~join,~mass,~project,~sum,layout,shapes,cap,border,raw,holes,odd,read,fuel,limit,initial,
          Merge.Layer{U.build(Merge.Slot,tree),sizes,span},table,valid,support,upper,fit,known))

def on_snapshot(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +pass: Choice.Pass,+raw: +List<Upper.Byte>,-array: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  +fuel: Nat,+limit: Nat,+initial: Nat,table: Array<Digits.Number>,+scope: {Nat.is_le(Merge.plan_depth(Choice.layout(pass)),31n) == True{} : Bool},
  valid: Choice.Domain(pass),upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Fit.BytesFit(7n,raw),
  known: Terminal.HistogramTotal(~mass,Choice.depth(pass),Choice.index(pass),initial,table),
  snapshot: U.Snapshot(Merge.Slot,array)) ->
  Ready.Ready(Merge.plan_depth(Choice.layout(pass)),Merge.Layer{array,sizes,span}) ->
  Support.LayerSupport(limit,Merge.Layer{array,sizes,span}) ->
    Laws.Count(~join,~mass,~project,pass,raw,Merge.Layer{array,sizes,span},fuel,initial,table):
  (+tree,same) = snapshot
  %same : Ready.Ready(Merge.plan_depth(Choice.layout(pass)),Merge.Layer{_,sizes,span}) ->
    Support.LayerSupport(limit,Merge.Layer{_,sizes,span}) ->
      Laws.Count(~join,~mass,~project,pass,raw,Merge.Layer{_,sizes,span},fuel,initial,table)
  ready => support => count_tree(~join,~mass,~project,~sum,pass,raw,tree,sizes,span,fuel,limit,initial,table,
    scope,ready,valid,support,upper,fit,known)

def Laws.codec_roof_completed_terminal_score(join,mass,project,sum,depth,allowance,shapes,cap,border,raw,wanted,odd,read,fuel,limit,initial,source,table,scope,ready,valid,support,upper,fit,known):
  Merge.Layer{array,sizes,span} = source
  +pass : Choice.Pass = Choice.Pass{Merge.layout_limited(depth,allowance),shapes,cap,border,wanted,odd,read}
  on_snapshot(~join,~mass,~project,~sum,pass,raw,array,sizes,span,fuel,limit,initial,table,scope,
    valid,upper,fit,known,U.snapshot(Merge.Slot,array))(ready,support)
