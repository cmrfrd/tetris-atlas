import Base
import ../Tetris/CodecRoofBound.bend as Mask
import ../Tetris/CodecRoofCount.bend as Prefix
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecArrayUpdate.bend as U
import ./CodecRoofDirectStep.bend as StepProof
import ./CodecRoofDirectStepLaws.bend as Step
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofCompletedStage.bend as StageProof
import ./CodecRoofCompletedStageLaws.bend as Stage
import ./CodecRoofCompletedTerminal.bend as FinalProof
import ./CodecRoofCompletedTerminalLaws.bend as Final
import ./CodecRoofGroupMass.bend as GroupProof
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofScanSupportLaws.bend as Scan
import ./CodecRoofSchedule.bend as ScheduleProof
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofWeightedLayerLaws.bend as Weighted
import ./CodecRoofWeightedLayer.bend as WeightedProof
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofSchedulerScoreLaws.bend as Laws
import ./CodecRoofStageBudget.bend as Budget

def adjust(~mass: Digits.Number -> Nat,+holes: Nat,+odd: Bool,-before: Nat,-after: Nat,-spectrum: Merge.Spectrum,
  same: {before == after : Nat},known: Sparse.BinMass(~mass,holes,odd,before,spectrum)) ->
  Sparse.BinMass(~mass,holes,odd,after,spectrum):
  %same : Sparse.BinMass(~mass,holes,odd,_,spectrum)
  known

def continue_count(~mass: Digits.Number -> Nat,~observe: Merge.Layer -> Nat,
  +depth: Nat,+limit: Nat,+holes: Nat,+odd: Bool,-amount: Nat,+peak: Merge.Sizes,outcome: Merge.Metered,
  checked: Ready.ReadyMeter(depth,outcome),supported: Support.MeteredSupport(limit,outcome),
  counted: Group.RunningTotal(~observe,amount,outcome),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  next: @layer: Merge.Layer -> @fuel: Nat -> @sizes: Merge.Sizes -> Ready.Ready(depth,layer) -> Support.LayerSupport(limit,layer) ->
    Sparse.BinMass(~mass,holes,odd,observe(layer),resume(layer,fuel,sizes))) ->
  Sparse.BinMass(~mass,holes,odd,amount,Merge.continue_step(outcome,peak,resume)):
  match outcome:
    case Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,span}}}:
      +width = Merge.max_sizes(peak,sizes)
      adjust(~mass,holes,odd,observe(Merge.Layer{table,sizes,span}),amount,resume(Merge.Layer{table,sizes,span},fuel,width),
        counted,next(Merge.Layer{table,sizes,span},fuel,width,checked,supported))
    case Merge.Running{_,Merge.Last{_}}: Unit{}
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}

def Middle(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,layer: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum) -> Data:
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  Sparse.BinMass(~mass,holes,odd,Step.amount(~mass,~project,~Groups.representative,query,Con{Upper.Stage{raw,shapes},tail},layer),
    Merge.continue_step(Stage.run(~Weights.add,~project,cap,depth,allowance,border,Upper.Stage{raw,shapes},layer,fuel),peak,resume))

def middle_tree(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,+limit: Nat,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+small: {Upper.bytes_bounded(raw) == True{} : Bool},
  +ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  next: @layer: Merge.Layer -> @fuel: Nat -> @sizes: Merge.Sizes -> Ready.Ready(depth,layer) -> Support.LayerSupport(Nat.add(limit,7n),layer) ->
    Sparse.BinMass(~mass,holes,odd,Step.amount(~mass,~project,~Groups.representative,Bin.Bin{cap,border,holes,odd},tail,layer),
      resume(layer,fuel,sizes))) ->
  Middle(~mass,~project,depth,allowance,cap,border,holes,odd,raw,shapes,tail,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,peak,resume):
  +layout = Merge.layout_limited(depth,allowance)
  +stage : Upper.Stage = Upper.Stage{raw,shapes}
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +column : Whole.Column<Bin.Bin> = Whole.Column{query,cap,stage}
  +amount = Step.amount(~mass,~project,~Groups.representative,query,Con{stage,tail},Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  +pulled = Whole.layer_before(~Bin.Bin,~mass,~Model.fixed_score(~project,~Groups.representative,tail),~project,~Groups.representative,
    column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -outcome = Stage.run(~Weights.add,~project,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel)
  continue_count(~mass,~Observe.layer_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~project,~Groups.representative,tail)),query),
    depth,Nat.add(limit,7n),holes,odd,amount,peak,
    Stage.run(~Weights.add,~project,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel),
    Ready.codec_roof_grouped_scan_ready(~Weights.add,~project,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},raw,depth,allowance,shapes,cap,border,
      fuel,Merge.More{Merge.fresh(layout)},scope,Ready.codec_roof_fresh_ready(layout)),
    Scan.codec_roof_grouped_scan_support(~project,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},raw,depth,allowance,shapes,cap,border,
      limit,fuel,Merge.More{Merge.fresh(layout)},scope,Bytes.codec_roof_schedule_bytes_fit(raw,small),support,Support.codec_roof_fresh_support(layout,Nat.add(limit,7n))),
    GroupProof.adjust(~Observe.layer_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~project,~Groups.representative,tail)),query),
      pulled,amount,outcome,
      Step.codec_roof_direct_score_amount(~mass,~project,~Groups.representative,query,stage,tail,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
      Stage.codec_roof_completed_stage_score(~Bin.Bin,~Weights.add,~mass,~Model.fixed_score(~project,~Groups.representative,tail),
        ~WeightedProof.join_adds(~Bin.Bin,~Weights.native_add,~mass,~Model.fixed_score(~project,~Groups.representative,tail),~0n,~merge_sum),~project,query,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,scope,ready)),
    resume,next)

def on_layer(~Claim: Merge.Layer -> Data,
  +depth: Nat,+limit: Nat,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  saved: U.Snapshot(Merge.Slot,table),
  use: @+tree: U.Tree<Merge.Slot> -> @+ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}) ->
    @+support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}) ->
      Claim(Merge.Layer{U.build(Merge.Slot,tree),sizes,span})) ->
  @+ready: Ready.Ready(depth,Merge.Layer{table,sizes,span}) -> @+support: Support.LayerSupport(limit,Merge.Layer{table,sizes,span}) ->
    Claim(Merge.Layer{table,sizes,span}):
  (+tree,same) = saved
  %same : @+ready: Ready.Ready(depth,Merge.Layer{_,sizes,span}) -> @+support: Support.LayerSupport(limit,Merge.Layer{_,sizes,span}) ->
    Claim(Merge.Layer{_,sizes,span})
  ready => support => use(tree,ready,support)

def last_tree(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +limit: Nat,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},small: {Upper.bytes_bounded(raw) == True{} : Bool},
  zero: {mass(Digits.NumberZero{}) == 0n : Nat}) ->
  Laws.Count(~mass,~project,depth,allowance,Bin.Bin{cap,border,holes,odd},[Upper.Stage{raw,shapes}],
    Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,peak):
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +stage : Upper.Stage = Upper.Stage{raw,shapes}
  +column : Whole.Column<Bin.Bin> = Whole.Column{query,cap,stage}
  -before = Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~project,~Groups.representative,column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -after = Step.amount(~mass,~project,~Groups.representative,query,[stage],Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -outcome = Merge.layers(~Merge.scan_layer(~Weights.add,~project),[stage],Merge.layout_limited(depth,allowance),cap,border,
    Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,peak)
  adjust(~mass,holes,odd,before,after,outcome,
    Step.codec_roof_direct_score_amount(~mass,~project,~Groups.representative,query,stage,[],Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    Final.codec_roof_final_spectrum_score(~Weights.add,~mass,~project,~sum,depth,allowance,shapes,cap,border,raw,holes,odd,fuel,peak,limit,
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span},scope,within,ready,support,upper,Bytes.codec_roof_schedule_bytes_fit(raw,small),zero))

def Laws.codec_roof_native_schedule_score(mass,project,sum,merge_sum,depth,allowance,cap,border,holes,odd,stages,limit,source,fuel,peak,scope,within,bounded,fits,ready,support,zero):
  match stages source:
    case Nil{} _: Unit{}
    case Con{Upper.Stage{+raw,+shapes},Nil{}} Merge.Layer{table,+sizes,+span}:
      (+small,_) = bounded
      +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
      on_layer(~(layer => Laws.Count(~mass,~project,depth,allowance,query,stages,layer,fuel,peak)),
        depth,limit,table,sizes,span,U.snapshot(Merge.Slot,table),
        tree => checked => supported => last_tree(~mass,~project,~sum,depth,allowance,cap,border,holes,odd,raw,shapes,limit,tree,sizes,span,fuel,peak,
          scope,within,checked,supported,fits,small,zero))(ready,support)
    case Con{Upper.Stage{+raw,+shapes},Con{+head,+rest}} Merge.Layer{table,+sizes,+span}:
      (+small,+later) = bounded
      +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
      +stage : Upper.Stage = Upper.Stage{raw,shapes}
      +tail : +List<Upper.Stage> = Con{head,rest}
      +layout = Merge.layout_limited(depth,allowance)
      +room = ScheduleProof.after_charge(limit,stage,tail,fits)
      on_layer(~(layer => Laws.Count(~mass,~project,depth,allowance,query,stages,layer,fuel,peak)),
        depth,limit,table,sizes,span,U.snapshot(Merge.Slot,table),
        tree => checked => supported => middle_tree(~mass,~project,~merge_sum,depth,allowance,cap,border,holes,odd,raw,shapes,tail,limit,tree,sizes,span,fuel,peak,
          scope,small,checked,supported,
          layer => budget => width => Merge.layers(~Merge.scan_layer(~Weights.add,~project),tail,layout,cap,border,layer,budget,width),
          layer => budget => width => next_ready => next_support =>
            Laws.codec_roof_native_schedule_score(~mass,~project,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,tail,Nat.add(limit,7n),
              layer,budget,width,scope,within,later,room,next_ready,next_support,zero)))(ready,support)

def seeded_score(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+options: +List<+List<Upper.Byte>>,
  +plans: +List<+List<Game.Shape>>,+fuel: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  +bounded: Bytes.StageFit(Upper.stages(options,plans)),+fits: Budget.Fits(0n,Upper.stages(options,plans)),
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},unit: {mass(Digits.single(1n)) == 1n : Nat}) ->
  Sparse.BinMass(~mass,holes,odd,
    Model.fixed_score(~project,~Groups.representative,Upper.stages(options,plans))(Bin.Bin{cap,border,holes,odd},project(Upper.initial()),0n,False{}),
    Merge.begin(~Merge.scan_layer(~Weights.add,~project),~project,options,
      Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border})):
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +plan = Merge.layout_limited(depth,allowance)
  +key = project(Upper.initial())
  +stages = Upper.stages(options,plans)
  +amount = Step.amount(~mass,~project,~Groups.representative,query,stages,Merge.seeded_layer(plan,key))
  +count = Model.fixed_score(~project,~Groups.representative,stages)(query,key,0n,False{})
  +result = Merge.layers(~Merge.scan_layer(~Weights.add,~project),stages,plan,cap,border,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n})
  adjust(~mass,holes,odd,amount,count,result,
    Weighted.codec_roof_weighted_seed(~Bin.Bin,~mass,~Model.fixed_score(~project,~Groups.representative,stages),query,key,plan,zero,unit),
    Laws.codec_roof_native_schedule_score(~mass,~project,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,stages,0n,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},
      scope,within,bounded,fits,
      Ready.codec_roof_seed_ready(depth,allowance,key,scope),Support.codec_roof_seeded_support(plan,key,0n),zero))

def Laws.codec_roof_native_prefix_score(mass,project,sum,merge_sum,depth,allowance,cap,border,holes,odd,prefix,plans,fuel,scope,within,zero,unit):
  seeded_score(~mass,~project,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,Upper.columns(Upper.masks(10n,prefix)),plans,fuel,
    scope,within,Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,plans),Budget.prefix_budget(prefix,plans),zero,unit)

def Laws.codec_roof_native_masked_score(mass,sum,merge_sum,depth,allowance,cap,border,holes,odd,fixed,ones,zeros,plans,fuel,width,scope,within,zero,unit):
  seeded_score(~mass,~Merge.relaxed_key,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,Mask.columns(fixed,ones,zeros),plans,fuel,
    scope,within,Bytes.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans),Budget.masked_budget(fixed,ones,zeros,plans,width),zero,unit)
