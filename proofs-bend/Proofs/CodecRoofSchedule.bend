import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecPacked.bend as Bound
import ./CodecRoofSpanScan.bend as Proof
import ./CodecRoofSpanScanLaws.bend as Scan
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofLayer.bend as Layer
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecArrayUpdate.bend as U

import ./CodecRoofScheduleLaws.bend as Laws

def stage_same(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  source: Merge.Layer,+fuel: Nat,target: Merge.Target,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},checked: Ready.Ready(depth,source)) ->
  {Laws.full_scan(~join,~project,Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target) ==
    Merge.scan_layer(~join,~project,Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target) : Merge.Metered}:
  Merge.Layer{table,sizes,+span} = source
  ((_,bounds),reads) = checked
  Scan.codec_roof_scan_layer_exact(~join,~project,Merge.layout_limited(depth,allowance),options,shapes,cap,border,table,sizes,span,fuel,target,depth_ok,bounds,reads)

def last_target(cap: Nat) -> Merge.Target:
  Merge.Last{Array.new(Digits.Number,Packed.slot_depth(Upper.spectrum_slots(cap)),Digits.NumberZero{})}

def final_stage(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},checked: Ready.Ready(depth,source)) ->
  Laws.LayersSame(~join,~project,[Upper.Stage{options,shapes}],Merge.layout_limited(depth,allowance),cap,border,source,fuel,peak):
  +layout = Merge.layout_limited(depth,allowance)
  Equal.cong(Merge.Metered,Merge.Spectrum,outcome => Merge.finish(outcome,cap,peak),
    Laws.full_scan(~join,~project,layout,options,shapes,cap,border,source,fuel,last_target(cap)),
    Merge.scan_layer(~join,~project,layout,options,shapes,cap,border,source,fuel,last_target(cap)),
    stage_same(~join,~project,depth,allowance,options,shapes,cap,border,source,fuel,last_target(cap),depth_ok,checked))

def continue_same(+depth: Nat,+peak: Merge.Sizes,
  -whole: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  -span: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  outcome: Merge.Metered,checked: Ready.ReadyMeter(depth,outcome),
  next: @layer: Merge.Layer -> @fuel: Nat -> @width: Merge.Sizes -> Ready.Ready(depth,layer) ->
    {whole(layer,fuel,width) == span(layer,fuel,width) : Merge.Spectrum}) ->
  {Merge.continue_step(outcome,peak,whole) == Merge.continue_step(outcome,peak,span) : Merge.Spectrum}:
  match outcome:
    case Merge.Running{fuel,Merge.More{Merge.Layer{table,+sizes,bounds}}}:
      next(Merge.Layer{table,sizes,bounds},fuel,Merge.max_sizes(peak,sizes),checked)
    case Merge.Running{_,Merge.Last{_}}: {==}
    case Merge.Full{_,_}: {==}
    case Merge.FuelOut{_}: {==}

def MiddleSame(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  -source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,
  -whole: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  -span: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum) -> Data:
  +layout = Merge.layout_limited(depth,allowance)
  {Merge.continue_step(Laws.full_scan(~join,~project,layout,options,shapes,cap,border,source,fuel,Merge.More{Merge.fresh(layout)}),peak,whole) ==
    Merge.continue_step(Merge.scan_layer(~join,~project,layout,options,shapes,cap,border,source,fuel,Merge.More{Merge.fresh(layout)}),peak,span) : Merge.Spectrum}

def middle_tree(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+bounds: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  -whole: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  -span: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  checked: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,bounds}),
  next: @layer: Merge.Layer -> @fuel: Nat -> @width: Merge.Sizes -> Ready.Ready(depth,layer) ->
    {whole(layer,fuel,width) == span(layer,fuel,width) : Merge.Spectrum}) ->
  MiddleSame(~join,~project,depth,allowance,options,shapes,cap,border,Merge.Layer{U.build(Merge.Slot,tree),sizes,bounds},fuel,peak,whole,span):
  +layout = Merge.layout_limited(depth,allowance)
  -source : Merge.Layer = Merge.Layer{U.build(Merge.Slot,tree),sizes,bounds}
  -target : Merge.Target = Merge.More{Merge.fresh(layout)}
  -full = Laws.full_scan(~join,~project,layout,options,shapes,cap,border,source,fuel,target)
  -fast = Merge.scan_layer(~join,~project,layout,options,shapes,cap,border,source,fuel,target)
  Equal.trans(Merge.Spectrum,Merge.continue_step(full,peak,whole),Merge.continue_step(fast,peak,whole),Merge.continue_step(fast,peak,span),
    Equal.cong(Merge.Metered,Merge.Spectrum,outcome => Merge.continue_step(outcome,peak,whole),full,fast,
      stage_same(~join,~project,depth,allowance,options,shapes,cap,border,Merge.Layer{U.build(Merge.Slot,tree),sizes,bounds},fuel,Merge.More{Merge.fresh(layout)},depth_ok,checked)),
    continue_same(depth,peak,whole,span,
      Merge.scan_layer(~join,~project,layout,options,shapes,cap,border,Merge.Layer{U.build(Merge.Slot,tree),sizes,bounds},fuel,Merge.More{Merge.fresh(layout)}),
      Ready.codec_roof_grouped_scan_ready(~join,~project,Merge.Layer{U.build(Merge.Slot,tree),sizes,bounds},options,depth,allowance,shapes,cap,border,fuel,Merge.More{Merge.fresh(layout)},depth_ok,
        Ready.codec_roof_fresh_ready(layout)),
      next))

def middle_snapshot(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+bounds: Merge.Span,+fuel: Nat,+peak: Merge.Sizes,
  -whole: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  -span: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Ready.Ready(depth,Merge.Layer{table,sizes,bounds}),
  saved: U.Snapshot(Merge.Slot,table),
  next: @layer: Merge.Layer -> @fuel: Nat -> @width: Merge.Sizes -> Ready.Ready(depth,layer) ->
    {whole(layer,fuel,width) == span(layer,fuel,width) : Merge.Spectrum}) ->
  MiddleSame(~join,~project,depth,allowance,options,shapes,cap,border,Merge.Layer{table,sizes,bounds},fuel,peak,whole,span):
  (+tree,+view) = saved
  %view : MiddleSame(~join,~project,depth,allowance,options,shapes,cap,border,Merge.Layer{_,sizes,bounds},fuel,peak,whole,span)
  middle_tree(~join,~project,depth,allowance,options,shapes,cap,border,tree,sizes,bounds,fuel,peak,whole,span,depth_ok,
    Layer.replay_ready(depth,table,tree,sizes,bounds,view,checked),next)

def middle_stage(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +depth: Nat,+allowance: Nat,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  source: Merge.Layer,+fuel: Nat,+peak: Merge.Sizes,
  -whole: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  -span: Merge.Layer -> Nat -> Merge.Sizes -> Merge.Spectrum,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Ready.Ready(depth,source),
  next: @layer: Merge.Layer -> @fuel: Nat -> @width: Merge.Sizes -> Ready.Ready(depth,layer) ->
    {whole(layer,fuel,width) == span(layer,fuel,width) : Merge.Spectrum}) ->
  MiddleSame(~join,~project,depth,allowance,options,shapes,cap,border,source,fuel,peak,whole,span):
  Merge.Layer{table,sizes,bounds} = source
  middle_snapshot(~join,~project,depth,allowance,options,shapes,cap,border,table,sizes,bounds,fuel,peak,whole,span,depth_ok,checked,
    U.snapshot(Merge.Slot,table),next)

def Laws.codec_roof_layers_full_scan_exact(join,project,stages,depth,allowance,cap,border,source,fuel,peak,depth_ok,checked):
  match stages:
    case Nil{}: {==}
    case Con{Upper.Stage{+options,+shapes},Nil{}}:
      final_stage(~join,~project,depth,allowance,options,shapes,cap,border,source,fuel,peak,depth_ok,checked)
    case Con{Upper.Stage{+options,+shapes},Con{+head,+rest}}:
      +layout = Merge.layout_limited(depth,allowance)
      middle_stage(~join,~project,depth,allowance,options,shapes,cap,border,source,fuel,peak,
        layer => budget => width => Merge.layers(~Laws.full_scan(~join,~project),Con{head,rest},layout,cap,border,layer,budget,width),
        layer => budget => width => Merge.layers(~Merge.scan_layer(~join,~project),Con{head,rest},layout,cap,border,layer,budget,width),
        depth_ok,checked,layer => budget => width => ready =>
          Laws.codec_roof_layers_full_scan_exact(~join,~project,Con{head,rest},depth,allowance,cap,border,layer,budget,width,depth_ok,ready))

def Laws.codec_roof_begin_full_scan_exact(join,project,schedule,depth,allowance,cap,fuel,compiled,depth_ok):
  Frontier.Plan{checks,border} = compiled
  +key = project(Upper.initial())
  Laws.codec_roof_layers_full_scan_exact(~join,~project,Upper.stages(schedule,checks),depth,allowance,cap,border,
    Merge.seeded_layer(Merge.layout_limited(depth,allowance),key),fuel,Merge.Size{1n,1n},depth_ok,
    Ready.codec_roof_seed_ready(depth,allowance,key,depth_ok))

def query_exact(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  cache: Maybe<&1,Band.Cache>,+schedule: +List<+List<Upper.Byte>>,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  {Merge.query_with(~Laws.full_scan(~join,~project),~project,cache,schedule,Merge.layout_limited(depth,allowance),cap,fuel) ==
   Merge.query_with(~Merge.scan_layer(~join,~project),~project,cache,schedule,Merge.layout_limited(depth,allowance),cap,fuel) : Merge.Report}:
  match cache:
    case None{}: {==}
    case Some{table}:
      +plan = Merge.layout_limited(depth,allowance)
      Equal.cong(Merge.Spectrum,Merge.Report,spectrum => Merge.join_count(spectrum,table,fuel),
        Merge.begin(~Laws.full_scan(~join,~project),~project,schedule,plan,cap,fuel,Frontier.compile()),
        Merge.begin(~Merge.scan_layer(~join,~project),~project,schedule,plan,cap,fuel,Frontier.compile()),
        Laws.codec_roof_begin_full_scan_exact(~join,~project,schedule,depth,allowance,cap,fuel,Frontier.compile(),depth_ok))
def Laws.codec_roof_query_full_scan_exact(project,cache,schedule,depth,allowance,cap,fuel,depth_ok):
  query_exact(~Weights.add,~project,cache,schedule,depth,allowance,cap,fuel,depth_ok)

def take_length(+n: Nat,selected: Upper.Masked,
  len: @+bits: +List<Bool> -> {List.length(&2,Count.Fixed,Upper.masks(n,bits)) == n : Nat}) ->
  {List.length(&2,Count.Fixed,Upper.append_mask(selected,tail => Upper.masks(n,tail))) == 1n+n : Nat}:
  Upper.Masked{_,+rest} = selected
  Equal.cong(Nat,Nat,k => 1n+k,List.length(&2,Count.Fixed,Upper.masks(n,rest)),n,len(rest))

def masks_length(+width: Nat,+bits: +List<Bool>) ->
  {List.length(&2,Count.Fixed,Upper.masks(width,bits)) == width : Nat}:
  match width:
    case 0n: {==}
    case 1n++k: take_length(k,Upper.take(20n,bits),rest => masks_length(k,rest))

def columns_length(+fixed: +List<Count.Fixed>) ->
  {List.length(&2,+List<Upper.Byte>,Upper.columns(fixed)) == List.length(&2,Count.Fixed,fixed) : Nat}:
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{_,_},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,+List<Upper.Byte>,Upper.columns(rest)),List.length(&2,Count.Fixed,rest),columns_length(rest))

def stages_bounded(+raw: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>) ->
  {Nat.is_le(List.length(&2,Upper.Stage,Upper.stages(raw,plans)),List.length(&2,+List<Upper.Byte>,raw)) == True{} : Bool}:
  match raw plans:
    case Nil{} _: {==}
    case Con{_,rest} Nil{}: {==}
    case Con{_,+rest} Con{_,+more}: stages_bounded(rest,more)


def Laws.codec_roof_prefix_stages_bounded(prefix,plans):
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +stages = Upper.stages(columns,plans)
  +count = List.length(&2,+List<Upper.Byte>,columns)
  +fixed_count = List.length(&2,Count.Fixed,fixed)
  +length = Equal.trans(Nat,count,fixed_count,10n,columns_length(fixed),masks_length(10n,prefix))
  A.le_right(List.length(&2,Upper.Stage,stages),count,10n,length,stages_bounded(columns,plans))

def after_charge(+limit: Nat,+head: Upper.Stage,+rest: +List<Upper.Stage>,fits: Laws.Fits(limit,Con{head,rest})) ->
  Laws.Fits(Nat.add(limit,7n),rest):
  +later = Laws.charge(rest)
  A.le_left(Nat.add(limit,7n+later),Nat.add(Nat.add(limit,7n),later),70n,
    Equal.sym(Nat,Nat.add(Nat.add(limit,7n),later),Nat.add(limit,7n+later),A.add_assoc(limit,7n,later)),fits)

def prefix_budget(+prefix: +List<Bool>,+plans: +List<+List<Game.Shape>>) ->
  Laws.Fits(0n,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)):
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)
  Bound.mul_right(List.length(&2,Upper.Stage,stages),10n,7n,Laws.codec_roof_prefix_stages_bounded(prefix,plans))
