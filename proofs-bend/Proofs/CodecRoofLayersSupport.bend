import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecRoofLayerSupport.bend as Support
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofScanSupport.bend as ScanProof
import ./CodecRoofScanSupportLaws.bend as Scan
import ./CodecPacked.bend as Packed
import ./CodecRoofSchedule.bend as ScheduleProof
import ./CodecRoofScheduleLaws.bend as Schedule
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecArrayAll.bend as All
import ./CodecRoofLayersSupportLaws.bend as Laws

def charge(stages: +List<Upper.Stage>) -> Nat:
  Nat.mul(List.length(&2,Upper.Stage,stages),7n)

def Fits(+limit: Nat,+stages: +List<Upper.Stage>) -> Data:
  {Nat.is_le(Nat.add(limit,charge(stages)),70n) == True{} : Bool}

def after_charge(+limit: Nat,+head: Upper.Stage,+rest: +List<Upper.Stage>,fits: Fits(limit,Con{head,rest})) ->
  Fits(Nat.add(limit,7n),rest):
  +later = charge(rest)
  A.le_left(Nat.add(limit,7n+later),Nat.add(Nat.add(limit,7n),later),70n,
    Equal.sym(Nat,Nat.add(Nat.add(limit,7n),later),Nat.add(limit,7n+later),A.add_assoc(limit,7n,later)),fits)

def before_terminal(+limit: Nat,+stage: Upper.Stage,fits: Fits(limit,[stage])) ->
  {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}:
  fits

def stopped(~Claim: Merge.Spectrum -> Data,+limit: Nat,+peak: Merge.Sizes,
  outcome: Merge.Metered,checked: S.MeteredSupport(limit,outcome),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  guarded: @layer: Merge.Layer -> @fuel: Nat -> @sizes: Merge.Sizes -> S.LayerSupport(limit,layer) -> Claim(resume(layer,fuel,sizes)),
  cutoff: @remaining: Nat -> @width: Merge.Sizes -> Claim(Merge.Cutoff{remaining,width})) ->
  Claim(Merge.continue_step(outcome,peak,resume)):
  match outcome:
    case Merge.Running{fuel,Merge.More{Merge.Layer{table,+sizes,span}}}:
      guarded(Merge.Layer{table,sizes,span},fuel,Merge.max_sizes(peak,sizes),checked)
    case Merge.Running{fuel,Merge.Last{_}}: cutoff(fuel,peak)
    case Merge.Full{fuel,width}: cutoff(fuel,Merge.max_sizes(peak,width))
    case Merge.FuelOut{width}: cutoff(0n,Merge.max_sizes(peak,width))

def supported_layer(~project: Upper.Cursor -> Merge.Key,~Claim: Merge.Spectrum -> Data,
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+limit: Nat,+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},small: {Upper.bytes_bounded(raw) == True{} : Bool},
  prior: S.LayerSupport(limit,Merge.Layer{table,sizes,span}),view: U.Snapshot(Merge.Slot,table),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  guarded: @layer: Merge.Layer -> @fuel: Nat -> @width: Merge.Sizes -> S.LayerSupport(Nat.add(limit,7n),layer) -> Claim(resume(layer,fuel,width)),
  cutoff: @remaining: Nat -> @width: Merge.Sizes -> Claim(Merge.Cutoff{remaining,width})) ->
  Claim(Merge.continue_step(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    raw,shapes,cap,border,Merge.Layer{table,sizes,span},fuel,Merge.More{Merge.fresh(Merge.layout_limited(depth,allowance))}),peak,resume)):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Claim(Merge.continue_step(Merge.scan_layer(~Weights.add,~project,plan,
    raw,shapes,cap,border,Merge.Layer{_,sizes,span},fuel,Merge.More{Merge.fresh(plan)}),peak,resume))
  stopped(~Claim,Nat.add(limit,7n),peak,
    Merge.scan_layer(~Weights.add,~project,plan,raw,shapes,cap,border,
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,Merge.More{Merge.fresh(plan)}),
    Scan.codec_roof_grouped_scan_support(~project,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},raw,depth,allowance,
      shapes,cap,border,limit,fuel,Merge.More{Merge.fresh(plan)},depth_ok,Bytes.codec_roof_schedule_bytes_fit(raw,small),
      All.rewrite_table(~Merge.Slot,~S.slot_support,limit,table,U.build(Merge.Slot,tree),
        Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same),prior),
      S.codec_roof_fresh_support(plan,Nat.add(limit,7n))),resume,guarded,cutoff)

def layers_supported(~project: Upper.Cursor -> Merge.Key,~Claim: Merge.Spectrum -> Data,
  ~cutoff: @remaining: Nat -> @width: Merge.Sizes -> Claim(Merge.Cutoff{remaining,width}),
  +schedule: +List<Upper.Stage>,+depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +bounded: Bytes.StageFit(schedule),+fits: Fits(limit,schedule),prior: S.LayerSupport(limit,source),
  final: Laws.FinalStep(~project,~Claim,depth,allowance,cap,border)) ->
  Claim(Merge.layers(~Merge.scan_layer(~Weights.add,~project),schedule,Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak)):
  match schedule source:
    case Nil{} _: cutoff(fuel,peak)
    case Con{Upper.Stage{+raw,+shapes},Nil{}} _:
      (+head,_) = bounded
      final(limit,raw,shapes,source,fuel,peak,head,before_terminal(limit,Upper.Stage{raw,shapes},fits),prior)
    case Con{Upper.Stage{+raw,+shapes},Con{+next,+rest}} Merge.Layer{table,+sizes,+span}:
      (+head,+later) = bounded
      +suffix : +List<Upper.Stage> = Con{next,rest}
      +plan = Merge.layout_limited(depth,allowance)
      +charge_ok = after_charge(limit,Upper.Stage{raw,shapes},suffix,fits)
      supported_layer(~project,~Claim,depth,allowance,cap,border,limit,raw,shapes,table,sizes,span,fuel,peak,
        depth_ok,head,prior,U.snapshot(Merge.Slot,table),
        layer => fuel => width => Merge.layers(~Merge.scan_layer(~Weights.add,~project),suffix,plan,cap,border,layer,fuel,width),
        layer => fuel => width => checked => layers_supported(~project,~Claim,~cutoff,suffix,depth,allowance,cap,border,
          Nat.add(limit,7n),layer,fuel,width,depth_ok,later,charge_ok,checked,final),
        cutoff)

def prefix_budget(+prefix: +List<Bool>,+plans: +List<+List<Game.Shape>>) ->
  Fits(0n,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)):
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)
  Packed.mul_right(List.length(&2,Upper.Stage,stages),10n,7n,Schedule.codec_roof_prefix_stages_bounded(prefix,plans))

def Laws.codec_roof_prefix_scheduler_support(project,Claim,cutoff,prefix,depth,allowance,cap,border,plans,fuel,depth_ok,final):
  +plan = Merge.layout_limited(depth,allowance)
  +key = project(Upper.initial())
  layers_supported(~project,~Claim,~cutoff,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans),
    depth,allowance,cap,border,0n,Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},depth_ok,
    Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,plans),prefix_budget(prefix,plans),
    S.codec_roof_seeded_support(plan,key,0n),final)
