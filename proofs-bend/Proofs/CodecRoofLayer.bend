import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofSpanInsert.bend as Impl
import ./CodecRoofSpanWrite.bend as Write
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecArrayAddress.bend as AP
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./Bits.bend as Bits

import ./CodecRoofLayerLaws.bend as Laws

def pack_layer(+depth: Nat,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  certified: Insert.Bounded(depth,Some{Merge.Layer{table,sizes,span}}) &
    Insert.Invariant(table,span,0,Bits.word_range(depth))) -> Laws.Ready(depth,Merge.Layer{table,sizes,span}):
  (meta,reads) = certified
  (meta,reads)

def check_outcome(~join: Merge.CoefficientJoin(),
  +left: Nat,+tree: U.Tree<Merge.Slot>,+span: Merge.Span,+sizes: Merge.Sizes,+at: U32,
  +depth: Nat,+bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, at_ok: Insert.Fits(depth,at),
  within: Span.Within(span,Insert.last_slot(depth)),
  +shape: Addr.AtDepth(Merge.Slot,depth,U.build(Merge.Slot,tree)),
  evidence: Insert.Invariant(U.build(Merge.Slot,tree),span,0,Bits.word_range(depth)),
  outcome: Maybe<&1,Merge.Layer>,
  same: {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}) ==
    outcome : Maybe<&1,Merge.Layer>}) -> Laws.MaybeReady(depth,outcome):
  match outcome:
    case None{}: Unit{}
    case Some{Merge.Layer{table,+count,+bounds}}:
      pack_layer(depth,table,count,bounds,
        Insert.codec_roof_merge_insert_certificate(~join,left,U.build(Merge.Slot,tree),span,sizes,at,depth,bins,key,weights,table,bounds,count,
          depth_ok,at_ok,within,shape,Addr.codec_array_depth_width(Merge.Slot,depth,U.build(Merge.Slot,tree),shape),evidence,same))

def resume_ready(~join: Merge.CoefficientJoin(),
  +left: Nat,-table: Array<Merge.Slot>,+span: Merge.Span,+sizes: Merge.Sizes,+at: U32,
  +depth: Nat,+bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, at_ok: Insert.Fits(depth,at),
  within: Span.Within(span,Insert.last_slot(depth)),
  shape: Addr.AtDepth(Merge.Slot,depth,table),
  evidence: Insert.Invariant(table,span,0,Bits.word_range(depth)),
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  Laws.MaybeReady(depth,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{table,sizes,span})):
  (+tree,+rebuild) = snapshot
  %rebuild : Laws.MaybeReady(depth,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{_,sizes,span}))
  check_outcome(~join,left,tree,span,sizes,at,depth,bins,key,weights,depth_ok,at_ok,within,
    AP.transport_depth(Merge.Slot,depth,U.build(Merge.Slot,tree),table,rebuild,shape),Impl.transfer_evidence(table,tree,span,depth,rebuild,evidence),
    Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),{==})

def insert_ready(~join: Merge.CoefficientJoin(),
  +left: Nat,+depth: Nat,+bins: Nat,+at: U32,+key: Merge.Key,+weights: +List<Weights.Bin>,
  source: Merge.Layer,depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},at_ok: Insert.Fits(depth,at),
  ready: Laws.Ready(depth,source)) -> Laws.MaybeReady(depth,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,source)):
  Merge.Layer{table,+sizes,+span} = source
  ((shape,bounds),reads) = ready
  resume_ready(~join,left,table,span,sizes,at,depth,bins,key,weights,depth_ok,at_ok,bounds,shape,reads,U.snapshot(Merge.Slot,table))

def offer_ready(~join: Merge.CoefficientJoin(),+depth: Nat,+bins: Nat,+key: Merge.Key,+weights: +List<Weights.Bin>,
  source: Merge.Layer,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, ready: Laws.Ready(depth,source)) ->
  Laws.MaybeReady(depth,Merge.offer_with(~join,Merge.layout_limited(depth,bins),key,weights,source)):
  +plan = Merge.layout_limited(depth,bins)
  +at = Merge.seed_slot(plan,key)
  insert_ready(~join,128n,depth,bins,at,key,weights,source,depth_ok,
    Write.natural_bound(depth,bins,at,depth_ok,Layout.codec_roof_merge_seed_in_range(depth,bins,key,depth_ok)),ready)

def placed_ready(+depth: Nat,+fuel: Nat,+prior: Merge.Sizes,result: Maybe<&1,Merge.Layer>,
  checked: Laws.MaybeReady(depth,result)) -> Laws.ReadyMeter(depth,Merge.placed(fuel,prior,result)):
  match result:
    case None{}: Unit{}
    case Some{_}: checked

def replay_ready(+depth: Nat,-table: Array<Merge.Slot>,+tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  rebuild: {U.build(Merge.Slot,tree) == table : Array<Merge.Slot>},
  checked: Laws.Ready(depth,Merge.Layer{table,sizes,span})) -> Laws.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}):
  %Equal.sym(Array<Merge.Slot>,U.build(Merge.Slot,tree),table,rebuild) : Laws.Ready(depth,Merge.Layer{_,sizes,span})
  checked

def ready_shift(~join: Merge.CoefficientJoin(),
  +weights: +List<Weights.Bin>,+depth: Nat,+fuel: Nat,+bins: Nat,+key: Merge.Key,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},checked: Laws.Ready(depth,Merge.Layer{table,sizes,span}),
  snapshot: U.Snapshot(Merge.Slot,table)) ->
  Laws.ReadyMeter(depth,Merge.placed(fuel,sizes,Merge.offer_with(~join,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{table,sizes,span}))):
  (+tree,+rebuild) = snapshot
  %rebuild :
    Laws.ReadyMeter(depth,Merge.placed(fuel,sizes,Merge.offer_with(~join,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{_,sizes,span})))
  placed_ready(depth,fuel,sizes,
    Merge.offer_with(~join,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    offer_ready(~join,depth,bins,key,weights,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},depth_ok,
      replay_ready(depth,table,tree,sizes,span,rebuild,checked)))

def shifted_ready(~join: Merge.CoefficientJoin(),
  +weights: +List<Weights.Bin>,+depth: Nat,+fuel: Nat,+bins: Nat,+key: Merge.Key,
  layer: Merge.Layer,+depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},checked: Laws.Ready(depth,layer)) ->
  Laws.ReadyMeter(depth,Merge.offer_shifted_with(~join,weights,fuel,Merge.layout_limited(depth,bins),key,layer)):
  match weights layer:
    case Nil{} _: checked
    case Con{+weight,+tail} Merge.Layer{table,+sizes,+span}:
      ready_shift(~join,Con{weight,tail},depth,fuel,bins,key,table,sizes,span,depth_ok,checked,U.snapshot(Merge.Slot,table))


def emit_ready(~join: Merge.CoefficientJoin(),
  target: Merge.Target,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +key: Merge.Key,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+fuel: Nat,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Laws.TargetReady(depth,target)) ->
  Laws.ReadyMeter(depth,Merge.emit_with(~join,target,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,holes,odd,fuel)):
  match target:
    case Merge.More{layer}:
      shifted_ready(~join,Weights.shift(bins,holes,odd,cap),depth,fuel,allowance,key,layer,depth_ok,checked)
    case Merge.Last{_}: Unit{}

def advance_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +byte: Upper.Byte,+before: Upper.Cursor,+column: U32,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +bins: +List<Weights.Bin>,+fuel: Nat,target: Merge.Target,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Laws.TargetReady(depth,target)) ->
  Laws.ReadyMeter(depth,Merge.advance_with(~join,~project,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,byte,bins,fuel,target)):
  Upper.Byte{_,holes,cells} = byte
  emit_ready(~join,target,depth,allowance,shapes,cap,border,project(Upper.with_column(before,column,byte)),bins,holes,Nat.is_eq(Nat.mod(cells,2n),1n),fuel,depth_ok,checked)

type TargetView is Data:
  Pending{slots: U.Tree<Merge.Slot>, sizes: Merge.Sizes, span: Merge.Span}
  Final{histogram: U.Tree<Digits.Number>}

def restore(view: TargetView) -> Merge.Target:
  match view:
    case Pending{slots,sizes,span}: Merge.More{Merge.Layer{U.build(Merge.Slot,slots),sizes,span}}
    case Final{histogram}: Merge.Last{U.build(Digits.Number,histogram)}

def Snapshot(-target: Merge.Target) -> Type:
  Sigma<&1,&1,TargetView,model => {restore(model) == target : Merge.Target}>

def more_view(-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span, copied: U.Snapshot(Merge.Slot,table)) ->
  Snapshot(Merge.More{Merge.Layer{table,sizes,span}}):
  (+tree,rebuild) = copied
  (Pending{tree,sizes,span},Equal.cong(Array<Merge.Slot>,Merge.Target,a => Merge.More{Merge.Layer{a,sizes,span}},U.build(Merge.Slot,tree),table,rebuild))

def last_view(-table: Array<Digits.Number>,copied: U.Snapshot(Digits.Number,table)) -> Snapshot(Merge.Last{table}):
  (+tree,rebuild) = copied
  (Final{tree},Equal.cong(Array<Digits.Number>,Merge.Target,a => Merge.Last{a},U.build(Digits.Number,tree),table,rebuild))

def snapshot(target: Merge.Target) -> Snapshot(target):
  match target:
    case Merge.More{Merge.Layer{table,+sizes,+span}}: more_view(table,sizes,span,U.snapshot(Merge.Slot,table))
    case Merge.Last{histogram}: last_view(histogram,U.snapshot(Digits.Number,histogram))

def move_target(+depth: Nat,-target: Merge.Target,+model: TargetView,
  same: {restore(model) == target : Merge.Target}, checked: Laws.TargetReady(depth,target)) -> Laws.TargetReady(depth,restore(model)):
  %Equal.sym(Merge.Target,restore(model),target,same) : Laws.TargetReady(depth,_)
  checked

def target_then(~step: Merge.Target -> Merge.Metered,~rest: Merge.Metered -> Merge.Metered,
  +depth: Nat,-target: Merge.Target,checked: Laws.TargetReady(depth,target), copied: Snapshot(target),
  transferred: @next: Merge.Target -> Laws.TargetReady(depth,next) -> Laws.ReadyMeter(depth,step(next)),
  resume: @next: Merge.Metered -> Laws.ReadyMeter(depth,next) -> Laws.ReadyMeter(depth,rest(next))) ->
  Laws.ReadyMeter(depth,rest(step(target))):
  (+model,+same) = copied
  %same : Laws.ReadyMeter(depth,rest(step(_)))
  resume(step(restore(model)),transferred(restore(model),move_target(depth,target,model,same,checked)))

def exhausted(+depth: Nat, target: Merge.Target) -> Laws.ReadyMeter(depth,Merge.depleted(target)):
  match target:
    case Merge.More{Merge.Layer{_,_,_}}: Unit{}
    case Merge.Last{_}: Unit{}

def bytes_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +raws: +List<Upper.Byte>,+before: Upper.Cursor,+column: U32,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +bins: +List<Weights.Bin>, state: Merge.Metered, +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Laws.ReadyMeter(depth,state)) ->
  Laws.ReadyMeter(depth,Merge.expand_bytes_with(~join,~project,raws,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,bins,state)):
  match raws state:
    case Nil{} Merge.Running{0n,_}: checked
    case Nil{} Merge.Running{1n+k,_}: checked
    case Con{+byte,+rest} Merge.Running{1n++fuel,target}:
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      target_then(~(aim => Merge.advance_with(~join,~project,step,before,column,byte,bins,fuel,aim)),
        ~(run => Merge.expand_bytes_with(~join,~project,rest,step,before,column,bins,run)),
        depth,target,checked,snapshot(target),
        aim => good => advance_ready(~join,~project,byte,before,column,depth,allowance,shapes,cap,border,bins,fuel,aim,depth_ok,good),
        next => good => bytes_ready(~join,~project,rest,before,column,depth,allowance,shapes,cap,border,bins,next,depth_ok,good))
    case _ Merge.Running{0n,target}: exhausted(depth,target)
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}


def skip_ready(fits: Bool,+depth: Nat,+fuel: Nat,+charge: Nat,target: Merge.Target,checked: Laws.TargetReady(depth,target)) ->
  Laws.ReadyMeter(depth,Merge.skip(fits,fuel,charge,target)):
  match fits:
    case True{}: checked
    case False{}: exhausted(depth,target)

def choice_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  blocked: Bool, +choice: Groups.Choice,+before: Upper.Cursor,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +bins: +List<Weights.Bin>,+fuel: Nat,target: Merge.Target, depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Laws.TargetReady(depth,target)) ->
  Laws.ReadyMeter(depth,Merge.check_choice_with(~join,~project,blocked,choice,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,bins,fuel,target)):
  match blocked choice:
    case True{} Groups.Choice{_,count,_}: skip_ready(Nat.is_le(count,fuel),depth,fuel,count,target,checked)
    case False{} Groups.Choice{column,_,raws}:
      bytes_ready(~join,~project,raws,before,column,depth,allowance,shapes,cap,border,bins,Merge.Running{fuel,target},depth_ok,checked)

def expand_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  +options: +List<Groups.Choice>,+before: Upper.Cursor,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  +bins: +List<Weights.Bin>,state: Merge.Metered, +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Laws.ReadyMeter(depth,state)) ->
  Laws.ReadyMeter(depth,Merge.expand_with(~join,~project,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,bins,state)):
  match options state:
    case Nil{} _: checked
    case Con{Groups.Choice{+column,+count,+raws},+rest} Merge.Running{+fuel,target}:
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      +choice : Groups.Choice = Groups.Choice{column,count,raws}
      +blocked = Frontier.possible(Upper.with_window(before,column),shapes)
      target_then(~(aim => Merge.check_choice_with(~join,~project,blocked,choice,step,before,bins,fuel,aim)),
        ~(run => Merge.expand_with(~join,~project,rest,step,before,bins,run)),
        depth,target,checked,snapshot(target),
        aim => good => choice_ready(~join,~project,blocked,choice,before,depth,allowance,shapes,cap,border,bins,fuel,aim,depth_ok,good),
        next => good => expand_ready(~join,~project,rest,before,depth,allowance,shapes,cap,border,bins,next,depth_ok,good))
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}

def slot_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  slot: Merge.Slot,+options: +List<Groups.Choice>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  state: Merge.Metered,depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},checked: Laws.ReadyMeter(depth,state)) ->
  Laws.ReadyMeter(depth,Merge.from_slot_with(~join,~project,slot,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},state)):
  match slot:
    case Merge.Open{}: checked
    case Merge.Used{key,bins,_}: expand_ready(~join,~project,options,Merge.cursor(key),depth,allowance,shapes,cap,border,bins,state,depth_ok,checked)

def traverse_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  left: Nat,+at: U32,+options: +List<Groups.Choice>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  state: Merge.Metered, input: Array<Merge.Slot> & Merge.Slot,
  +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}, checked: Laws.ReadyMeter(depth,state)) ->
  Laws.ReadyMeter(depth,Merge.traverse_with(~join,~project,left,at,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},state,input)):
  match left state input:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case 0n Merge.Running{+fuel,target} Tuple{_,+item}:
      slot_ready(~join,~project,item,options,depth,allowance,shapes,cap,border,Merge.Running{fuel,target},depth_ok,checked)
    case 1n++k Merge.Running{+fuel,target} Tuple{slots,+item}:
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      +next = U32.add(at,1)
      target_then(~(aim => Merge.from_slot_with(~join,~project,item,options,step,Merge.Running{fuel,aim})),
        ~(run => Merge.traverse_with(~join,~project,k,next,options,step,run,Array.get(Merge.Slot,slots,next))),
        depth,target,checked,snapshot(target),
        aim => good => slot_ready(~join,~project,item,options,depth,allowance,shapes,cap,border,Merge.Running{fuel,aim},depth_ok,good),
        run => good => traverse_ready(~join,~project,k,next,options,depth,allowance,shapes,cap,border,run,Array.get(Merge.Slot,slots,next),depth_ok,good))

def span_ready(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key,
  span: Merge.Span,+options: +List<Groups.Choice>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,+cap: Nat,+border: Frontier.Border,
  table: Array<Merge.Slot>,state: Merge.Metered,
  depth_ok: {Nat.is_le(depth,31n) == True{} : Bool},checked: Laws.ReadyMeter(depth,state)) ->
  Laws.ReadyMeter(depth,Merge.scan_span_with(~join,~project,span,options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},table,state)):
  match span:
    case Merge.NoneUsed{}: checked
    case Merge.Covered{+start,+finish}:
      +at = U32.from_nat(start)
      traverse_ready(~join,~project,Nat.sub(finish,start),at,options,depth,allowance,shapes,cap,border,state,Array.get(Merge.Slot,table,at),depth_ok,checked)

def Laws.codec_roof_grouped_scan_ready(join,project,source,options,depth,allowance,shapes,cap,border,fuel,target,depth_ok,checked):
  Merge.Layer{table,_,span} = source
  span_ready(~join,~project,span,Groups.choices(~Groups.representative,options),depth,allowance,shapes,cap,border,table,Merge.Running{fuel,target},depth_ok,checked)

def Laws.codec_roof_fresh_ready(plan):
  Merge.Layout{+depth,+slots,+limit,+allowance,+mask} = plan
  ((Addr.codec_array_allocate_depth(Merge.Slot,depth,Merge.Open{}),Unit{}),
    Insert.codec_roof_span_fresh_certificate(Merge.Layout{depth,slots,limit,allowance,mask},0,Bits.word_range(depth)))

def Laws.codec_roof_seed_ready(depth,allowance,key,depth_ok):
  +plan = Merge.layout_limited(depth,allowance)
  pack_layer(depth,Span.table(Merge.seeded_layer(plan,key)),Merge.Size{1n,1n},Insert.seed_span(plan,key),
    Insert.codec_roof_merge_seed_certificate(depth,allowance,key,depth_ok))
