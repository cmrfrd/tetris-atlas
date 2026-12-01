import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecArrayUpdate.bend as U
import ./CodecRoofLayerSupport.bend as Support
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofScanSupport.bend as ScanProof
import ./CodecRoofScanSupportLaws.bend as Scan
import ./CodecRoofSchedule.bend as ScheduleProof
import ./CodecRoofScheduleLaws.bend as Schedule
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecArrayAll.bend as All
import ./CodecRoofLayersSupportLaws.bend as Laws

def before_terminal(+limit: Nat,+stage: Upper.Stage,fits: Schedule.Fits(limit,[stage])) ->
  {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}:
  fits

def stopped(~P: S.BinCheck(),~Q: S.HistogramCheck(),~Claim: @+index: Nat -> Merge.Spectrum -> Type,+index: Nat,+target_index: Nat,+peak: Merge.Sizes,
  outcome: Merge.Metered,checked: S.MeteredChecked(~P,~Q,target_index,outcome),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  guarded: @layer: Merge.Layer -> @fuel: Nat -> @sizes: Merge.Sizes -> S.LayerChecked(~P,target_index,layer) -> Claim(index,resume(layer,fuel,sizes)),
  cutoff: @remaining: Nat -> @width: Merge.Sizes -> Claim(index,Merge.Cutoff{remaining,width})) ->
  Claim(index,Merge.continue_step(outcome,peak,resume)):
  match outcome:
    case Merge.Running{fuel,Merge.More{Merge.Layer{table,+sizes,span}}}:
      guarded(Merge.Layer{table,sizes,span},fuel,Merge.max_sizes(peak,sizes),checked)
    case Merge.Running{fuel,Merge.Last{_}}: cutoff(fuel,peak)
    case Merge.Full{fuel,width}: cutoff(fuel,Merge.max_sizes(peak,width))
    case Merge.FuelOut{width}: cutoff(0n,Merge.max_sizes(peak,width))

def checked_layer(~step_index: Nat -> Nat,~Witness: @+index: Nat -> Data,~P: S.BinCheck(),~Q: S.HistogramCheck(),~project: Upper.Cursor -> Merge.Key,~Claim: @+index: Nat -> Merge.Spectrum -> Type,
  ~advance: Scan.Advance(~step_index,~Witness,~P,~Q,~Weights.add,~project),
  +depth: Nat,+allowance: Nat,+cap: Nat,+border: Frontier.Border,+index: Nat,+witness: Witness(index),+raw: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},small: {Upper.bytes_bounded(raw) == True{} : Bool},
  prior: S.LayerChecked(~P,index,Merge.Layer{table,sizes,span}),view: U.Snapshot(Merge.Slot,table),
  -resume: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  guarded: @layer: Merge.Layer -> @fuel: Nat -> @width: Merge.Sizes -> S.LayerChecked(~P,step_index(index),layer) -> Claim(index,resume(layer,fuel,width)),
  cutoff: @remaining: Nat -> @width: Merge.Sizes -> Claim(index,Merge.Cutoff{remaining,width})) ->
  Claim(index,Merge.continue_step(Merge.scan_layer(~Weights.add,~project,Merge.layout_limited(depth,allowance),
    raw,shapes,cap,border,Merge.Layer{table,sizes,span},fuel,Merge.More{Merge.fresh(Merge.layout_limited(depth,allowance))}),peak,resume)):
  (+tree,+same) = view
  +plan = Merge.layout_limited(depth,allowance)
  %same : Claim(index,Merge.continue_step(Merge.scan_layer(~Weights.add,~project,plan,
    raw,shapes,cap,border,Merge.Layer{_,sizes,span},fuel,Merge.More{Merge.fresh(plan)}),peak,resume))
  stopped(~P,~Q,~Claim,index,step_index(index),peak,
    Merge.scan_layer(~Weights.add,~project,plan,raw,shapes,cap,border,
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,Merge.More{Merge.fresh(plan)}),
    Scan.codec_roof_grouped_scan_checked(~step_index,~Witness,~P,~Q,~Weights.add,~project,~advance,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},raw,depth,allowance,
      shapes,cap,border,index,witness,fuel,Merge.More{Merge.fresh(plan)},depth_ok,Bytes.codec_roof_schedule_bytes_fit(raw,small),
      All.rewrite_table(~Merge.Slot,~S.slot_checked(~P),index,table,U.build(Merge.Slot,tree),
        Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same),prior),
      S.codec_roof_fresh_checked(~P,plan,step_index(index))),resume,guarded,cutoff)

def Laws.codec_roof_schedule_checked(step_index,Witness,Guard,P,Q,project,Claim,advance,move_witness,after_guard,carry_claim,cutoff,schedule,depth,allowance,cap,border,index,witness,source,fuel,peak,depth_ok,bounded,fits,prior,final):
  match schedule source:
    case Nil{} _:
      %Equal.sym(Merge.Spectrum,Merge.layers(~Merge.scan_layer(~Weights.add,~project),[],
        Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak),Merge.Cutoff{fuel,peak},{==}) : Claim(index,_)
      cutoff(index,fuel,peak)
    case Con{Upper.Stage{+raw,+shapes},Nil{}} _:
      (+head,_) = bounded
      +plan = Merge.layout_limited(depth,allowance)
      %Equal.sym(Merge.Spectrum,Merge.layers(~Merge.scan_layer(~Weights.add,~project),[Upper.Stage{raw,shapes}],plan,cap,border,source,fuel,peak),
        Merge.finish(Merge.scan_layer(~Weights.add,~project,plan,raw,shapes,cap,border,source,fuel,Laws.terminal_target(cap)),cap,peak),{==}) :
        Claim(index,_)
      final(index,witness,raw,shapes,source,fuel,peak,head,fits,prior)
    case Con{Upper.Stage{+raw,+shapes},Con{+next,+rest}} Merge.Layer{table,+sizes,+span}:
      (+head,+later) = bounded
      +suffix : +List<Upper.Stage> = Con{next,rest}
      +plan = Merge.layout_limited(depth,allowance)
      +charge_ok = after_guard(index,Upper.Stage{raw,shapes},suffix,fits)
      checked_layer(~step_index,~Witness,~P,~Q,~project,~Claim,~advance,depth,allowance,cap,border,index,witness,raw,shapes,table,sizes,span,fuel,peak,
        depth_ok,head,prior,U.snapshot(Merge.Slot,table),
        layer => fuel => width => Merge.layers(~Merge.scan_layer(~Weights.add,~project),suffix,plan,cap,border,layer,fuel,width),
        layer => fuel => width => checked =>
          carry_claim(index,Merge.layers(~Merge.scan_layer(~Weights.add,~project),suffix,plan,cap,border,layer,fuel,width),
            Laws.codec_roof_schedule_checked(~step_index,~Witness,~Guard,~P,~Q,~project,~Claim,~advance,~move_witness,~after_guard,~carry_claim,~cutoff,
              suffix,depth,allowance,cap,border,step_index(index),move_witness(index,witness),
              layer,fuel,width,depth_ok,later,charge_ok,checked,final)),
        cutoff(index))

def Laws.codec_roof_prefix_scheduler_support(project,Claim,cutoff,prefix,depth,allowance,cap,border,plans,fuel,depth_ok,final):
  +plan = Merge.layout_limited(depth,allowance)
  +key = project(Upper.initial())
  Laws.codec_roof_schedule_checked(~Scan.next_holes,~Scan.no_witness,~Schedule.Fits,~Bounds.HolesAtMost,~S.empty_histogram_check,~project,~(_ => Claim),
    ~ScanProof.advance_support(~project),~(_ => proof => proof),~ScheduleProof.after_charge,~(_ => _ => proof => proof),~(_ => cutoff),
    Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans),
    depth,allowance,cap,border,0n,Unit{},Merge.seeded_layer(plan,key),fuel,Merge.Size{1n,1n},depth_ok,
    Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,plans),ScheduleProof.prefix_budget(prefix,plans),
    S.codec_roof_seeded_support(plan,key,0n),
    limit => _ => raw => shapes => source => fuel => peak => head => fits => prior =>
      final(limit,raw,shapes,source,fuel,peak,head,before_terminal(limit,Upper.Stage{raw,shapes},fits),prior))
