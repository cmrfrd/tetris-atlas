import Base
import ./CodecRoofSpanWrite.bend as Read
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofTermSelect.bend as SparseProof
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Terms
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

def digit_or_zero(value: Maybe<&2,Digits.Number>) -> Digits.Number:
  Maybe.default(&2,Digits.Number,value,Digits.NumberZero{})

def finish_count(~mass: Digits.Number -> Nat,+cap: Nat,+peak: Merge.Sizes,+holes: Nat,+odd: Bool,-amount: Nat,
  outcome: Merge.Metered,within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  evidence: Terminal.NativeTotal(~mass,Terminal.native_depth(cap),U32.from_nat(Emit.slot(holes,odd)),amount,outcome)) ->
  Sparse.BinMass(~mass,holes,odd,amount,Merge.finish(outcome,cap,peak)):
  match outcome:
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}
    case Merge.Running{_,Merge.More{_}}:
      Empty.absurd(Sparse.BinMass(~mass,holes,odd,amount,Merge.finish(outcome,cap,peak)),evidence)
    case Merge.Running{+remaining,Merge.Last{table}}:
      (_,total) = evidence
      +read = U32.from_nat(Emit.slot(holes,odd))
      -digit = Read.value(Digits.Number,Array.get(Digits.Number,table,read))
      -observed = Sparse.observed(holes,odd,Merge.finish(outcome,cap,peak))
      Equal.trans(Nat,mass(digit_or_zero(observed)),mass(digit),amount,
        Equal.cong(Maybe<&2,Digits.Number>,Nat,entry => mass(digit_or_zero(entry)),observed,Some{digit},
          Sparse.codec_roof_finished_bin_exact(table,cap,remaining,peak,holes,odd,within)),
        total)

def finish_tree(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +holes: Nat,+odd: Bool,+fuel: Nat,+peak: Merge.Sizes,+limit: Nat,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Fit.BytesFit(7n,raw),zero: {mass(Digits.NumberZero{}) == 0n : Nat}) ->
  Laws.FinalCount(~join,~mass,~project,depth,allowance,cap,border,raw,shapes,holes,odd,fuel,peak,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}):
  +layout = Merge.layout_limited(depth,allowance)
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +stage : Upper.Stage = Upper.Stage{raw,shapes}
  +column : Whole.Column<Bin.Bin> = Whole.Column{query,cap,stage}
  +read = U32.from_nat(Emit.slot(holes,odd))
  +height = Terminal.native_depth(cap)
  +initial = mass(Digits.NumberZero{})
  -wanted = Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~project,~Groups.representative,column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -histogram = Array.new(Digits.Number,height,Digits.NumberZero{})
  -outcome = Merge.scan_layer(~join,~project,layout,raw,shapes,cap,border,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,Merge.Last{histogram})
  +geometric = A.le_trans(holes,Terms.max_holes(cap),70n,within,A.min_le_l(70n,cap))
  +capped = A.le_trans(holes,Terms.max_holes(cap),cap,within,A.min_le_r(70n,cap))
  finish_count(~mass,cap,peak,holes,odd,wanted,
    Merge.scan_layer(~join,~project,layout,raw,shapes,cap,border,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,
      Merge.Last{Array.new(Digits.Number,height,Digits.NumberZero{})}),within,
    ChoiceProof.total_adjust(~mass,height,read,Nat.add(initial,wanted),wanted,outcome,
      Equal.cong(Nat,Nat,n => Nat.add(n,wanted),initial,0n,zero),
      Laws.codec_roof_completed_terminal_score(~join,~mass,~project,~sum,depth,allowance,shapes,cap,border,raw,holes,odd,read,fuel,limit,initial,
        Merge.Layer{U.build(Merge.Slot,tree),sizes,span},Array.new(Digits.Number,height,Digits.NumberZero{}),scope,ready,
        Native.codec_roof_terminal_label_in_range(layout,shapes,cap,border,holes,odd,geometric,capped),support,upper,fit,
        Terminal.codec_roof_terminal_histogram_seed(~mass,height,read))))

def finish_snapshot(~join: Merge.CoefficientJoin(),~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +holes: Nat,+odd: Bool,+fuel: Nat,+peak: Merge.Sizes,+limit: Nat,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},fit: Fit.BytesFit(7n,raw),zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  copied: U.Snapshot(Merge.Slot,table)) ->
  Ready.Ready(depth,Merge.Layer{table,sizes,span}) -> Support.LayerSupport(limit,Merge.Layer{table,sizes,span}) ->
    Laws.FinalCount(~join,~mass,~project,depth,allowance,cap,border,raw,shapes,holes,odd,fuel,peak,Merge.Layer{table,sizes,span}):
  (+tree,same) = copied
  %same : Ready.Ready(depth,Merge.Layer{_,sizes,span}) -> Support.LayerSupport(limit,Merge.Layer{_,sizes,span}) ->
    Laws.FinalCount(~join,~mass,~project,depth,allowance,cap,border,raw,shapes,holes,odd,fuel,peak,Merge.Layer{_,sizes,span})
  ready => support => finish_tree(~join,~mass,~project,~sum,depth,allowance,cap,border,raw,shapes,holes,odd,fuel,peak,limit,tree,sizes,span,
    scope,within,ready,support,upper,fit,zero)

def Laws.codec_roof_final_spectrum_score(join,mass,project,sum,depth,allowance,shapes,cap,border,raw,holes,odd,fuel,peak,limit,source,scope,within,ready,support,upper,fit,zero):
  Merge.Layer{table,sizes,span} = source
  finish_snapshot(~join,~mass,~project,~sum,depth,allowance,cap,border,raw,shapes,holes,odd,fuel,peak,limit,table,sizes,span,
    scope,within,upper,fit,zero,U.snapshot(Merge.Slot,table))(ready,support)
