import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofLayer.bend as Layer
import ./CodecRoofLayerSupport.bend as Support
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroups.bend as GroupProof
import ./CodecRoofGroupsLaws.bend as G
import ./CodecArrayAll.bend as All
import ./CodecArrayAllLaws.bend as Slots
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofScanSupportLaws.bend as Laws

def move_target(+limit: Nat,-target: Merge.Target,+model: Layer.TargetView,
  same: {Layer.restore(model) == target : Merge.Target}, checked: S.TargetSupport(limit,target)) -> S.TargetSupport(limit,Layer.restore(model)):
  %Equal.sym(Merge.Target,Layer.restore(model),target,same) : S.TargetSupport(limit,_)
  checked

def target_then(step: Merge.Target -> Merge.Metered,-rest: Merge.Metered -> Merge.Metered,
  +limit: Nat,-target: Merge.Target,checked: S.TargetSupport(limit,target), copied: Layer.Snapshot(target),
  transferred: @next: Merge.Target -> S.TargetSupport(limit,next) -> S.MeteredSupport(limit,step(next)),
  resume: @next: Merge.Metered -> S.MeteredSupport(limit,next) -> S.MeteredSupport(limit,rest(next))) ->
  S.MeteredSupport(limit,rest(step(target))):
  (+model,+same) = copied
  %same : S.MeteredSupport(limit,rest(step(_)))
  resume(step(Layer.restore(model)),transferred(Layer.restore(model),move_target(limit,target,model,same,checked)))

def exhausted(+depth: Nat, target: Merge.Target) -> S.MeteredSupport(depth,Merge.depleted(target)):
  match target:
    case Merge.More{Merge.Layer{_,_,_}}: Unit{}
    case Merge.Last{_}: Unit{}

def advance_support(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +byte: Upper.Byte,+before: Upper.Cursor,+column: U32,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,+bins: +List<Weights.Bin>,+fuel: Nat,target: Merge.Target,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},small: G.Small(7n,byte),
  prior: Bounds.HolesAtMost(limit,bins),checked: S.TargetSupport(Nat.add(limit,7n),target),keep: S.Keep(~join)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.advance(~join,~project,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,byte,bins,fuel,target)):
  Upper.Byte{_,holes,cells} = byte
  S.codec_roof_emit_support(~join,target,depth,allowance,limit,shapes,cap,border,project(Upper.with_column(before,column,byte)),
    bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),fuel,depth_ok,small,checked,prior,keep)

def bytes_support(~join: Merge.CoefficientJoin(),~keep: S.Keep(~join),~project: Upper.Cursor -> Merge.Key,
  +raws: +List<Upper.Byte>,+before: Upper.Cursor,+column: U32,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,+bins: +List<Weights.Bin>,state: Merge.Metered,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +byte_bounds: G.BytesFit(7n,raws),+prior: Bounds.HolesAtMost(limit,bins),
  checked: S.MeteredSupport(Nat.add(limit,7n),state)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.expand_bytes(~join,~project,raws,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,bins,state)):
  match raws state:
    case Nil{} Merge.Running{0n,_}: checked
    case Nil{} Merge.Running{1n+_,_}: checked
    case Con{+byte,+rest} Merge.Running{1n++fuel,target}:
      (+small,+later) = byte_bounds
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      target_then((aim => Merge.advance(~join,~project,step,before,column,byte,bins,fuel,aim)),
        (run => Merge.expand_bytes(~join,~project,rest,step,before,column,bins,run)),
        Nat.add(limit,7n),target,checked,Layer.snapshot(target),
        aim => good => advance_support(~join,~project,byte,before,column,depth,allowance,shapes,cap,border,limit,bins,fuel,aim,depth_ok,small,prior,good,keep),
        next => good => bytes_support(~join,~keep,~project,rest,before,column,depth,allowance,shapes,cap,border,limit,bins,next,depth_ok,later,prior,good))
    case _ Merge.Running{0n,target}: exhausted(Nat.add(limit,7n),target)
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}

def skip_support(fits: Bool,+limit: Nat,+fuel: Nat,+charge: Nat,target: Merge.Target,checked: S.TargetSupport(limit,target)) ->
  S.MeteredSupport(limit,Merge.skip(fits,fuel,charge,target)):
  match fits:
    case True{}: checked
    case False{}: exhausted(limit,target)

def choice_support(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+column: U32,+count: Nat,+raws: +List<Upper.Byte>,+before: Upper.Cursor,+depth: Nat,+allowance: Nat,
  +shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,+limit: Nat,+bins: +List<Weights.Bin>,+fuel: Nat,
  target: Merge.Target,depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},byte_bounds: G.BytesFit(7n,raws),
  prior: Bounds.HolesAtMost(limit,bins),checked: S.TargetSupport(Nat.add(limit,7n),target),keep: S.Keep(~join)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.check_choice(~join,~project,blocked,Groups.Choice{column,count,raws},
    Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,bins,fuel,target)):
  match blocked:
    case True{}: skip_support(Nat.is_le(count,fuel),Nat.add(limit,7n),fuel,count,target,checked)
    case False{}:
      bytes_support(~join,~keep,~project,raws,before,column,depth,allowance,shapes,cap,border,limit,bins,Merge.Running{fuel,target},
        depth_ok,byte_bounds,prior,checked)

def expand_support(~join: Merge.CoefficientJoin(),~keep: S.Keep(~join),~project: Upper.Cursor -> Merge.Key,
  +options: +List<Groups.Choice>,+before: Upper.Cursor,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,+bins: +List<Weights.Bin>,state: Merge.Metered,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +groups: G.GroupsFit(7n,options),+prior: Bounds.HolesAtMost(limit,bins),
  checked: S.MeteredSupport(Nat.add(limit,7n),state)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.expand(~join,~project,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,bins,state)):
  match options state:
    case Nil{} _: checked
    case Con{Groups.Choice{+column,+count,+raws},+rest} Merge.Running{+fuel,target}:
      (+here,+later) = groups
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      +choice : Groups.Choice = Groups.Choice{column,count,raws}
      +blocked = Frontier.possible(Upper.with_window(before,column),shapes)
      target_then((aim => Merge.check_choice(~join,~project,blocked,choice,step,before,bins,fuel,aim)),
        (run => Merge.expand(~join,~project,rest,step,before,bins,run)),
        Nat.add(limit,7n),target,checked,Layer.snapshot(target),
        aim => good => choice_support(~join,~project,blocked,column,count,raws,before,depth,allowance,shapes,cap,border,limit,bins,fuel,
          aim,depth_ok,here,prior,good,keep),
        next => good => expand_support(~join,~keep,~project,rest,before,depth,allowance,shapes,cap,border,limit,bins,next,
          depth_ok,later,prior,good))
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}

def slot_support(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +slot: Merge.Slot,+options: +List<Groups.Choice>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,state: Merge.Metered,depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  groups: G.GroupsFit(7n,options),prior: S.slot_support(limit,slot),checked: S.MeteredSupport(Nat.add(limit,7n),state),
  keep: S.Keep(~join)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.from_slot(~join,~project,slot,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},state)):
  match slot:
    case Merge.Open{}: checked
    case Merge.Used{key,bins,_}:
      expand_support(~join,~keep,~project,options,Merge.cursor(key),depth,allowance,shapes,cap,border,limit,bins,state,
        depth_ok,groups,prior,checked)

def TakeSupport(+limit: Nat,result: Array<Merge.Slot> & Merge.Slot) -> Data:
  (table,item) = result
  Sigma<&2,&2,Slots.All(~Merge.Slot,~S.slot_support,limit,table),_ => S.slot_support(limit,item)>

def read_pair(+limit: Nat,+tree: U.Tree<Merge.Slot>,+at: U32,
  +prior: Slots.All(~Merge.Slot,~S.slot_support,limit,U.build(Merge.Slot,tree)),
  found: U.ReadAt(Merge.Slot,U.build(Merge.Slot,tree),Update.extent(Merge.Slot,U.build(Merge.Slot,tree)),at)) ->
  TakeSupport(limit,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at)):
  (+item,(+seen,_)) = found
  %Equal.sym(Array<Merge.Slot> & Merge.Slot,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),(U.build(Merge.Slot,tree),item),seen) :
    TakeSupport(limit,_)
  (prior,Slots.codec_array_all_read(~Merge.Slot,~S.slot_support,U.build(Merge.Slot,tree),limit,at,item,prior,seen))

def take_then(+limit: Nat,-table: Array<Merge.Slot>,+at: U32,-step: (Array<Merge.Slot> & Merge.Slot) -> Merge.Metered,
  prior: Slots.All(~Merge.Slot,~S.slot_support,limit,table),view: U.Snapshot(Merge.Slot,table),
  resume: @read: Array<Merge.Slot> & Merge.Slot -> TakeSupport(limit,read) -> S.MeteredSupport(Nat.add(limit,7n),step(read))) ->
  S.MeteredSupport(Nat.add(limit,7n),step(Array.get(Merge.Slot,table,at))):
  (+tree,+same) = view
  %same : S.MeteredSupport(Nat.add(limit,7n),step(Array.get(Merge.Slot,_,at)))
  +width = Update.extent(Merge.Slot,U.build(Merge.Slot,tree))
  resume(Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),
    read_pair(limit,tree,at,All.rewrite_table(~Merge.Slot,~S.slot_support,limit,table,U.build(Merge.Slot,tree),
      Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,same),prior),
      U.native_read_at_known_size(Merge.Slot,U.build(Merge.Slot,tree),width,at,U.size_matches(Merge.Slot,U.build(Merge.Slot,tree)))))

def traverse_support(~join: Merge.CoefficientJoin(),~keep: S.Keep(~join),~project: Upper.Cursor -> Merge.Key,
  left: Nat,+at: U32,+options: +List<Groups.Choice>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,state: Merge.Metered,input: Array<Merge.Slot> & Merge.Slot,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  +groups: G.GroupsFit(7n,options),+prior: TakeSupport(limit,input),checked: S.MeteredSupport(Nat.add(limit,7n),state)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.traverse(~join,~project,left,at,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},state,input)):
  match left state input:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case 0n Merge.Running{+fuel,target} Tuple{_,+item}:
      (_,bound) = prior
      slot_support(~join,~project,item,options,depth,allowance,shapes,cap,border,limit,Merge.Running{fuel,target},depth_ok,groups,bound,checked,keep)
    case 1n++k Merge.Running{+fuel,target} Tuple{slots,+item}:
      (+table_ok,+item_ok) = prior
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      +next = U32.add(at,1)
      target_then((aim => Merge.from_slot(~join,~project,item,options,step,Merge.Running{fuel,aim})),
        (run => Merge.traverse(~join,~project,k,next,options,step,run,Array.get(Merge.Slot,slots,next))),
        Nat.add(limit,7n),target,checked,Layer.snapshot(target),
        aim => good => slot_support(~join,~project,item,options,depth,allowance,shapes,cap,border,limit,Merge.Running{fuel,aim},depth_ok,groups,item_ok,good,keep),
        run => good => take_then(limit,slots,next,
          input => Merge.traverse(~join,~project,k,next,options,step,run,input),
          table_ok,U.snapshot(Merge.Slot,slots),
          input => read_ok => traverse_support(~join,~keep,~project,k,next,options,depth,allowance,shapes,cap,border,limit,run,input,
            depth_ok,groups,read_ok,good)))

def span_support(~join: Merge.CoefficientJoin(),~keep: S.Keep(~join),~project: Upper.Cursor -> Merge.Key,
  span: Merge.Span,+options: +List<Groups.Choice>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,table: Array<Merge.Slot>,state: Merge.Metered, depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},
  groups: G.GroupsFit(7n,options),prior: Slots.All(~Merge.Slot,~S.slot_support,limit,table),
  checked: S.MeteredSupport(Nat.add(limit,7n),state)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.scan_span(~join,~project,span,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},table,state)):
  match span:
    case Merge.NoneUsed{}: checked
    case Merge.Covered{+start,+finish}:
      +at = U32.from_nat(start)
      +left = Nat.sub(finish,start)
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      take_then(limit,table,at,input => Merge.traverse(~join,~project,left,at,options,step,state,input),prior,U.snapshot(Merge.Slot,table),
        input => read_ok => traverse_support(~join,~keep,~project,left,at,options,depth,allowance,shapes,cap,border,limit,state,input,
          depth_ok,groups,read_ok,checked))

def scan_support(~join: Merge.CoefficientJoin(),~keep: S.Keep(~join),~project: Upper.Cursor -> Merge.Key,
  source: Merge.Layer,+options: +List<Upper.Byte>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +limit: Nat,+fuel: Nat,target: Merge.Target,depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},byte_bounds: G.BytesFit(7n,options),
  prior: S.LayerSupport(limit,source),checked: S.TargetSupport(Nat.add(limit,7n),target)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.scan_layer(~join,~project,Merge.layout_limited(depth,allowance),options,shapes,cap,border,source,fuel,target)):
  Merge.Layer{table,_,span} = source
  span_support(~join,~keep,~project,span,Groups.choices(~Groups.representative,options),depth,allowance,shapes,cap,border,
    limit,table,Merge.Running{fuel,target},depth_ok,G.codec_roof_groups_bound_holes(~Groups.representative,options,7n,byte_bounds),prior,checked)

def native_keep(+limit: Nat,+left: +List<Weights.Bin>,+right: +List<Weights.Bin>,
  a: Bounds.HolesAtMost(limit,left),b: Bounds.HolesAtMost(limit,right)) ->
  Bounds.HolesAtMost(limit,Weights.add(left,right)):
  Bounds.codec_roof_native_merge_holes_bounded(left,right,limit,a,b)

def Laws.codec_roof_grouped_scan_support(project, source, options, depth, allowance, shapes, cap, border, limit, fuel, target, depth_ok, byte_bounds, prior, checked):
  scan_support(~Weights.add,~native_keep,~project,source,options,depth,allowance,shapes,cap,border,limit,fuel,target,depth_ok,byte_bounds,prior,checked)
