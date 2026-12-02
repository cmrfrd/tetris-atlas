import Base
import ./CodecRoofFusedTransport.bend as Transport
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecArrayUpdate.bend as View
import ./CodecArrayAll.bend as Arrays
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBinDigits.bend as BinProof
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofBandDigitsLaws.bend as DigitsNormal
import ./CodecRoofChargeDigitsLaws.bend as Laws
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeLimit.bend as LimitProof
import ./CodecRoofChargeLimitLaws.bend as Limit
import ./CodecRoofChargeScanCheck.bend as Check
import ./CodecRoofHistogramDigits.bend as HistogramProof
import ./CodecRoofHistogramDigitsLaws.bend as Histogram
import ./CodecRoofLayerSupportLaws.bend as Layer
import ./CodecRoofLayersSupport.bend as Schedule
import ./CodecRoofLayersSupportLaws.bend as Stage
import ./CodecRoofLowerDigits.bend as LowerProof
import ./CodecRoofLowerDigitsLaws.bend as Lower
import ./CodecRoofScanSupport.bend as State

def factor_fits(+ways: Nat,+_charge: Groups.Charge) -> Data:
  {Nat.is_le(ways,240n) == True{} : Bool}

def bounded_charges(counts: +List<Groups.Counted>,fit: Limit.ChargesFit(240n,counts)) -> Check.Charges(~factor_fits,counts):
  match counts:
    case Nil{}: fit
    case Con{Groups.Counted{_,_},+rest}:
      (first,tail) = fit
      (first,bounded_charges(rest,tail))

def bounded_options(options: +List<Groups.ChargedChoice>,fit: Limit.ChoicesFit(240n,options)) -> Check.Options(~factor_fits,options):
  match options:
    case Nil{}: fit
    case Con{Groups.ChargedChoice{_,_,+counts},+rest}:
      (first,tail) = fit
      (bounded_charges(counts,first),bounded_options(rest,tail))

def scale_at(~radix: Nat,~scale: Laws.Scaled(~radix),+base: Nat,+same: {radix == base : Nat},
  +ways: Nat,+value: Digits.Number,fit: {Nat.is_le(ways,240n) == True{} : Bool},
  ready: DigitsNormal.Normal(base,value)) -> DigitsNormal.Normal(base,Digits.scale_weight(ways,value)):
  LowerProof.at_base(radix,base,Digits.scale_weight(ways,value),same,
    scale(ways,value,fit,LowerProof.at_base(base,radix,value,Equal.sym(Nat,radix,base,same),ready)))

def scale_list_normal(~radix: Nat,~scale: Laws.Scaled(~radix),+base: Nat,+same: {radix == base : Nat},
  +ways: Nat,bins: +List<Weights.Bin>,+fit: {Nat.is_le(ways,240n) == True{} : Bool},
  ready: Bins.Bins(base,bins)) -> Bins.Bins(base,Weights.scale_list(~Digits.scale_weight,ways,bins)):
  match bins:
    case Nil{}: Unit{}
    case Con{Weights.Bin{_,+even,+odd},+rest}:
      ((left,right),later) = ready
      ((scale_at(~radix,~scale,base,same,ways,even,fit,left),scale_at(~radix,~scale,base,same,ways,odd,fit,right)),
        scale_list_normal(~radix,~scale,base,same,ways,rest,fit,later))

def scale_normal(~radix: Nat,~scale: Laws.Scaled(~radix),+base: Nat,+same: {radix == base : Nat},
  +ways: Nat,+bins: +List<Weights.Bin>,fit: {Nat.is_le(ways,240n) == True{} : Bool},
  ready: Bins.Bins(base,bins)) -> Bins.Bins(base,Weights.scale_bins(~Digits.scale_weight,ways,bins)):
  match ways:
    case 1n: ready
    case 0n: scale_list_normal(~radix,~scale,base,same,0n,bins,fit,ready)
    case 2n++k: scale_list_normal(~radix,~scale,base,same,2n+k,bins,fit,ready)

def emit_normal(~radix: Nat,~scale: Laws.Scaled(~radix),~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  fits: Bool,+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+ways: Nat,+charge: Groups.Charge,
  +bins: +List<Weights.Bin>,+base: Nat,+fuel: Nat,target: Merge.Target,
  scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},+same: {base == radix : Nat},small: factor_fits(ways,charge),
  prior: Bins.Bins(base,bins),valid: Histogram.TargetNormal(base,target)) ->
  Histogram.MeteredNormal(base,Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,target)):
  match fits pass charge:
    case False{} _ _: State.exhausted(~Bins.Bins,~Histogram.histogram_digits,base,target)
    case True{} Expand.Pass{+depth,+allowance,+cap,+shapes,+border} Groups.Charge{ceiling,+cost,+odd}:
      +key = Merge.relaxed_step(before,column,ceiling)
      +remaining = Nat.sub(fuel,ways)
      +radix_ok = Equal.sym(Nat,base,radix,same)
      Transport.check(~(+n => aim => Histogram.TargetNormal(n,aim)),~(+n => run => Histogram.MeteredNormal(n,run)),base,
        ways,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,cost,odd,remaining,target,valid,
        aim => ready => HistogramProof.emit_at(~radix,~BinProof.each_at(~radix,~Weights.native_add,~merge),~LowerProof.added_at(~radix,~Digits.add,~add),
          base,radix_ok,aim,depth,allowance,shapes,cap,border,key,
          Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,remaining,scope,ready,
          scale_normal(~radix,~scale,base,radix_ok,ways,bins,small,prior)))

def stage_normal_at(~radix: Nat,~scale: Laws.Scaled(~radix),~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  +base: Nat,+same: {base == radix : Nat},source: Merge.Layer,+options: +List<Upper.Byte>,+depth: Nat,+allowance: Nat,
  +shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,+fuel: Nat,target: Merge.Target,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},fit: {Nat.is_le(List.length(&2,Upper.Byte,options),240n) == True{} : Bool},
  prior: Histogram.LayerNormal(base,source),checked: Histogram.TargetNormal(base,target)) ->
  Histogram.MeteredNormal(base,Merge.scan_charged(Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target)):
  +charged = Groups.charged_choices(Groups.choices(~Groups.representative,options))
  Check.scan_checked(~Bins.Bins,~Histogram.histogram_digits,~(base => base),~(+index => {index == radix : Nat}),~factor_fits,~emit_normal(~radix,~scale,~merge,~add),
    source,options,depth,allowance,shapes,cap,border,base,same,fuel,target,depth_ok,
    bounded_options(charged,Limit.codec_roof_charge_multiplicity_bound(~Groups.representative,options,240n,fit)),prior,checked)

def Laws.codec_roof_charged_stage_digits_normal(radix,scale,merge,add,source,options,depth,allowance,shapes,cap,border,fuel,target,depth_ok,fit,prior,checked):
  stage_normal_at(~radix,~scale,~merge,~add,radix,{==},source,options,depth,allowance,shapes,cap,border,fuel,target,depth_ok,fit,prior,checked)

def restore_layer(+base: Nat,-table: Array<Merge.Slot>,+tree: View.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  same: {table == View.build(Merge.Slot,tree) : Array<Merge.Slot>},prior: Histogram.LayerNormal(base,Merge.Layer{table,sizes,span})) ->
  Histogram.LayerNormal(base,Merge.Layer{View.build(Merge.Slot,tree),sizes,span}):
  Arrays.rewrite_table(~Merge.Slot,~Layer.slot_checked(~Bins.Bins),base,table,View.build(Merge.Slot,tree),same,prior)

def finish_scan(~radix: Nat,~scale: Laws.Scaled(~radix),~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  +base: Nat,+radix_ok: {base == radix : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},fit: {Nat.is_le(List.length(&2,Upper.Byte,options),240n) == True{} : Bool},
  prior: Histogram.LayerNormal(base,Merge.Layer{table,sizes,span}),view: View.Snapshot(Merge.Slot,table)) ->
  Fold.Ready(base,Merge.finish(Merge.scan_charged(Merge.layout_limited(depth,allowance),options,shapes,cap,border,
    Merge.Layer{table,sizes,span},fuel,Stage.terminal_target(cap)),cap,peak)):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Fold.Ready(base,Merge.finish(Merge.scan_charged(plan,options,shapes,cap,border,
    Merge.Layer{_,sizes,span},fuel,Stage.terminal_target(cap)),cap,peak))
  HistogramProof.finish_normal(base,cap,peak,Merge.scan_charged(plan,options,shapes,cap,border,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},fuel,Stage.terminal_target(cap)),
    stage_normal_at(~radix,~scale,~merge,~add,base,radix_ok,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},options,depth,allowance,shapes,cap,border,fuel,
      Stage.terminal_target(cap),scope,fit,restore_layer(base,table,tree,sizes,span,Equal.sym(Array<Merge.Slot>,View.build(Merge.Slot,tree),table,same),prior),
      LowerProof.zeroes(base,Packed.slot_depth(Upper.spectrum_slots(cap)))))

def continue_scan(~radix: Nat,~scale: Laws.Scaled(~radix),~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  +base: Nat,+radix_ok: {base == radix : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},fit: {Nat.is_le(List.length(&2,Upper.Byte,options),240n) == True{} : Bool},
  prior: Histogram.LayerNormal(base,Merge.Layer{table,sizes,span}),view: View.Snapshot(Merge.Slot,table),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  next: @layer: Merge.Layer -> @remaining: Nat -> @width: Merge.Sizes -> Histogram.LayerNormal(base,layer) -> Fold.Ready(base,resume(layer,remaining,width))) ->
  Fold.Ready(base,Merge.continue_step(Merge.scan_charged(Merge.layout_limited(depth,allowance),options,shapes,cap,border,
    Merge.Layer{table,sizes,span},fuel,Merge.More{Merge.fresh(Merge.layout_limited(depth,allowance))}),peak,resume)):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Fold.Ready(base,Merge.continue_step(Merge.scan_charged(plan,options,shapes,cap,border,
    Merge.Layer{_,sizes,span},fuel,Merge.More{Merge.fresh(plan)}),peak,resume))
  Schedule.stopped(~Bins.Bins,~Histogram.histogram_digits,~Fold.Ready,base,base,peak,
    Merge.scan_charged(plan,options,shapes,cap,border,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},fuel,Merge.More{Merge.fresh(plan)}),
    stage_normal_at(~radix,~scale,~merge,~add,base,radix_ok,Merge.Layer{View.build(Merge.Slot,tree),sizes,span},options,depth,allowance,shapes,cap,border,fuel,
      Merge.More{Merge.fresh(plan)},scope,fit,restore_layer(base,table,tree,sizes,span,Equal.sym(Array<Merge.Slot>,View.build(Merge.Slot,tree),table,same),prior),
      Layer.codec_roof_fresh_checked(~Bins.Bins,plan,base)),
    resume,next,remaining => width => Unit{})

def schedule_normal(~radix: Nat,~scale: Laws.Scaled(~radix),~merge: Bins.Each(~radix,~Weights.native_add),~add: Lower.Added(~radix,~Digits.add),
  +base: Nat,+radix_ok: {base == radix : Nat},
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,stages: +List<Upper.Stage>,source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},fit: Limit.StagesFit(240n,stages),prior: Histogram.LayerNormal(base,source)) ->
  Fold.Ready(base,Merge.layers(~Merge.scan_charged,stages,Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak)):
  match stages source:
    case Nil{} _: Unit{}
    case Con{Upper.Stage{+options,+shapes},Nil{}} Merge.Layer{table,+sizes,+span}:
      (bounds,_) = fit
      finish_scan(~radix,~scale,~merge,~add,base,radix_ok,depth,allowance,cap,border,options,shapes,table,sizes,span,fuel,peak,scope,bounds,prior,View.snapshot(Merge.Slot,table))
    case Con{Upper.Stage{+options,+shapes},Con{+head,+rest}} Merge.Layer{table,+sizes,+span}:
      (bounds,tail) = fit
      +suffix : +List<Upper.Stage> = Con{head,rest}
      continue_scan(~radix,~scale,~merge,~add,base,radix_ok,depth,allowance,cap,border,options,shapes,table,sizes,span,fuel,peak,scope,bounds,prior,View.snapshot(Merge.Slot,table),
        layer => remaining => width => Merge.layers(~Merge.scan_charged,suffix,Merge.layout_limited(depth,allowance),cap,border,layer,remaining,width),
        layer => remaining => width => checked => schedule_normal(~radix,~scale,~merge,~add,base,radix_ok,depth,allowance,cap,border,suffix,layer,remaining,width,scope,tail,checked))

def Laws.codec_roof_charged_masked_spectrum_normal(radix,scale,merge,add,base,same,fixed,ones,zeros,depth,allowance,cap,fuel,plans,border,scope,one):
  +key = Merge.relaxed_key(Upper.initial())
  +plan = Merge.layout_limited(depth,allowance)
  +stages = Upper.stages(Bound.columns(fixed,ones,zeros),plans)
  schedule_normal(~radix,~scale,~merge,~add,base,same,depth,allowance,cap,border,stages,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},
    scope,Limit.codec_roof_masked_stage_option_limit(fixed,ones,zeros,plans),
    Layer.codec_roof_seeded_checked(~Bins.Bins,plan,key,base,((one,(0n,{==})),Unit{})))
