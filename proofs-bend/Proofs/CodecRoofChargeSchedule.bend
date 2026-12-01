import Base
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofBound.bend as Mask
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecArrayUpdate.bend as U
import ./CodecRoofDirectStep.bend as StepProof
import ./CodecRoofDirectStepLaws.bend as Step
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofChargeSpan.bend as StageProof
import ./CodecRoofChargeSpanLaws.bend as Stage
import ./CodecRoofChargeFinal.bend as FinalProof
import ./CodecRoofChargeFinalLaws.bend as Final
import ./CodecRoofGroupMass.bend as GroupProof
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofLayerSupportLaws.bend as Support
import ./CodecRoofChargeSupport.bend as ScanProof
import ./CodecRoofChargeSupportLaws.bend as Scan
import ./CodecRoofSchedule.bend as ScheduleProof
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofWeightedLayerLaws.bend as Weighted
import ./CodecRoofWeightedLayer.bend as WeightedProof
import ./CodecRoofWholeSourceLaws.bend as Whole
import ./CodecRoofSchedulerScore.bend as Plain
import ./CodecRoofChargeReferenceLaws.bend as Reference
import ./CodecRoofChargeScheduleLaws.bend as Laws
import ./CodecRoofStageBudget.bend as Budget

def Middle(~mass: Digits.Number -> Nat,
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,layer: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum) -> Data:
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  Sparse.BinMass(~mass,holes,odd,Step.amount(~mass,~Merge.relaxed_key,~Groups.representative,query,Con{Upper.Stage{raw,shapes},tail},layer),
    Merge.continue_step(Stage.run(cap,depth,allowance,border,Upper.Stage{raw,shapes},layer,fuel),peak,resume))

def middle_tree(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,+limit: Nat,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+small: {Upper.bytes_bounded(raw) == True{} : Bool},
  +ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  next: @layer: Merge.Layer -> @fuel: Nat -> @sizes: Merge.Sizes -> Ready.Ready(depth,layer) -> Support.LayerSupport(Nat.add(limit,7n),layer) ->
    Sparse.BinMass(~mass,holes,odd,Step.amount(~mass,~Merge.relaxed_key,~Groups.representative,Bin.Bin{cap,border,holes,odd},tail,layer),
      resume(layer,fuel,sizes))) ->
  Middle(~mass,depth,allowance,cap,border,holes,odd,raw,shapes,tail,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,peak,resume):
  +layout = Merge.layout_limited(depth,allowance)
  +stage : Upper.Stage = Upper.Stage{raw,shapes}
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +column : Whole.Column<Bin.Bin> = Whole.Column{query,cap,stage}
  +amount = Step.amount(~mass,~Merge.relaxed_key,~Groups.representative,query,Con{stage,tail},Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  +pulled = Whole.layer_before(~Bin.Bin,~mass,~Model.fixed_score(~Merge.relaxed_key,~Groups.representative,tail),~Merge.relaxed_key,~Groups.representative,
    column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -outcome = Stage.run(cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel)
  Plain.continue_count(~mass,~Observe.layer_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~Merge.relaxed_key,~Groups.representative,tail)),query),
    depth,Nat.add(limit,7n),holes,odd,amount,peak,
    Stage.run(cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel),
    Stage.codec_roof_charged_scan_ready(Merge.Layer{U.build(Merge.Slot,tree),sizes,span},raw,depth,allowance,shapes,cap,border,
      fuel,Merge.More{Merge.fresh(layout)},scope,Ready.codec_roof_fresh_ready(layout)),
    Scan.codec_roof_charged_scan_support(Merge.Layer{U.build(Merge.Slot,tree),sizes,span},raw,depth,allowance,shapes,cap,border,
      limit,fuel,Merge.More{Merge.fresh(layout)},scope,Bytes.codec_roof_schedule_bytes_fit(raw,small),support,Support.codec_roof_fresh_support(layout,Nat.add(limit,7n))),
    GroupProof.adjust(~Observe.layer_amount(~Bin.Bin,~Label.measure(~Bin.Bin,~mass,~Model.fixed_score(~Merge.relaxed_key,~Groups.representative,tail)),query),
      pulled,amount,outcome,
      Step.codec_roof_direct_score_amount(~mass,~Merge.relaxed_key,~Groups.representative,query,stage,tail,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
      Stage.codec_roof_charged_completed_stage(~Bin.Bin,~mass,~Model.fixed_score(~Merge.relaxed_key,~Groups.representative,tail),~scales,
        ~WeightedProof.join_adds(~Bin.Bin,~Weights.native_add,~mass,~Model.fixed_score(~Merge.relaxed_key,~Groups.representative,tail),~0n,~merge_sum),query,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,scope,ready)),
    resume,next)

def last_tree(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +limit: Nat,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  support: Support.LayerSupport(limit,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
  upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool},small: {Upper.bytes_bounded(raw) == True{} : Bool},
  zero: {mass(Digits.NumberZero{}) == 0n : Nat}) ->
  Laws.Count(~mass,depth,allowance,Bin.Bin{cap,border,holes,odd},[Upper.Stage{raw,shapes}],
    Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,peak):
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +stage : Upper.Stage = Upper.Stage{raw,shapes}
  +column : Whole.Column<Bin.Bin> = Whole.Column{query,cap,stage}
  -before = Whole.layer_before(~Bin.Bin,~mass,~Bin.score,~Merge.relaxed_key,~Groups.representative,column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -after = Step.amount(~mass,~Merge.relaxed_key,~Groups.representative,query,[stage],Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
  -outcome = Merge.layers(~Merge.scan_charged,[stage],Merge.layout_limited(depth,allowance),cap,border,
    Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,peak)
  Plain.adjust(~mass,holes,odd,before,after,outcome,
    Step.codec_roof_direct_score_amount(~mass,~Merge.relaxed_key,~Groups.representative,query,stage,[],Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    Final.codec_roof_charged_final_spectrum(~mass,~scales,~sum,depth,allowance,shapes,cap,border,raw,holes,odd,fuel,peak,limit,
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span},scope,within,ready,support,upper,Bytes.codec_roof_schedule_bytes_fit(raw,small),zero))

def Laws.codec_roof_charged_schedule_score(mass,scales,sum,merge_sum,depth,allowance,cap,border,holes,odd,stages,limit,source,fuel,peak,scope,within,bounded,fits,ready,support,zero):
  match stages source:
    case Nil{} _: Unit{}
    case Con{Upper.Stage{+raw,+shapes},Nil{}} Merge.Layer{table,+sizes,+span}:
      (+small,_) = bounded
      +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
      Plain.on_layer(~(layer => Laws.Count(~mass,depth,allowance,query,stages,layer,fuel,peak)),
        depth,limit,table,sizes,span,U.snapshot(Merge.Slot,table),
        tree => checked => supported => last_tree(~mass,~scales,~sum,depth,allowance,cap,border,holes,odd,raw,shapes,limit,tree,sizes,span,fuel,peak,
          scope,within,checked,supported,fits,small,zero))(ready,support)
    case Con{Upper.Stage{+raw,+shapes},Con{+head,+rest}} Merge.Layer{table,+sizes,+span}:
      (+small,+later) = bounded
      +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
      +stage : Upper.Stage = Upper.Stage{raw,shapes}
      +tail : +List<Upper.Stage> = Con{head,rest}
      +layout = Merge.layout_limited(depth,allowance)
      +room = ScheduleProof.after_charge(limit,stage,tail,fits)
      Plain.on_layer(~(layer => Laws.Count(~mass,depth,allowance,query,stages,layer,fuel,peak)),
        depth,limit,table,sizes,span,U.snapshot(Merge.Slot,table),
        tree => checked => supported => middle_tree(~mass,~scales,~merge_sum,depth,allowance,cap,border,holes,odd,raw,shapes,tail,limit,tree,sizes,span,fuel,peak,
          scope,small,checked,supported,
          layer => budget => width => Merge.layers(~Merge.scan_charged,tail,layout,cap,border,layer,budget,width),
          layer => budget => width => next_ready => next_support =>
            Laws.codec_roof_charged_schedule_score(~mass,~scales,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,tail,Nat.add(limit,7n),
              layer,budget,width,scope,within,later,room,next_ready,next_support,zero)))(ready,support)

def seeded_score(~mass: Digits.Number -> Nat,~scales: Reference.ExactScale(~mass),
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+holes: Nat,+odd: Bool,+options: +List<+List<Upper.Byte>>,
  +plans: +List<+List<Game.Shape>>,+fuel: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},
  +bounded: Bytes.StageFit(Upper.stages(options,plans)),+fits: Budget.Fits(0n,Upper.stages(options,plans)),
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},unit: {mass(Digits.single(1n)) == 1n : Nat}) ->
  Sparse.BinMass(~mass,holes,odd,
    Model.fixed_score(~Merge.relaxed_key,~Groups.representative,Upper.stages(options,plans))(Bin.Bin{cap,border,holes,odd},Merge.relaxed_key(Upper.initial()),0n,False{}),
    Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,options,
      Merge.layout_limited(depth,allowance),cap,fuel,Frontier.Plan{plans,border})):
  +query : Bin.Bin = Bin.Bin{cap,border,holes,odd}
  +plan = Merge.layout_limited(depth,allowance)
  +key = Merge.relaxed_key(Upper.initial())
  +stages = Upper.stages(options,plans)
  +amount = Step.amount(~mass,~Merge.relaxed_key,~Groups.representative,query,stages,Merge.seeded_layer(plan,key))
  +count = Model.fixed_score(~Merge.relaxed_key,~Groups.representative,stages)(query,key,0n,False{})
  +result = Merge.layers(~Merge.scan_charged,stages,plan,cap,border,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n})
  Plain.adjust(~mass,holes,odd,amount,count,result,
    Weighted.codec_roof_weighted_seed(~Bin.Bin,~mass,~Model.fixed_score(~Merge.relaxed_key,~Groups.representative,stages),query,key,plan,zero,unit),
    Laws.codec_roof_charged_schedule_score(~mass,~scales,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,stages,0n,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},
      scope,within,bounded,fits,
      Ready.codec_roof_seed_ready(depth,allowance,key,scope),Support.codec_roof_seeded_support(plan,key,0n),zero))

def Laws.codec_roof_charged_prefix_score(mass,scales,sum,merge_sum,depth,allowance,cap,border,holes,odd,prefix,plans,fuel,scope,within,zero,unit):
  seeded_score(~mass,~scales,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,Upper.columns(Upper.masks(10n,prefix)),plans,fuel,
    scope,within,Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,plans),Budget.prefix_budget(prefix,plans),zero,unit)

def Laws.codec_roof_charged_masked_score(mass,scales,sum,merge_sum,depth,allowance,cap,border,holes,odd,fixed,ones,zeros,plans,fuel,width,scope,within,zero,unit):
  seeded_score(~mass,~scales,~sum,~merge_sum,depth,allowance,cap,border,holes,odd,Mask.columns(fixed,ones,zeros),plans,fuel,
    scope,within,Bytes.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans),Budget.masked_budget(fixed,ones,zeros,plans,width),zero,unit)
