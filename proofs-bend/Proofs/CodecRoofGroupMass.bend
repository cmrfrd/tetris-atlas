import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecRoofAdvanceMass.bend as Advance
import ./CodecRoofInsertMass.bend as Insert
import ./CodecRoofInsertMassLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofGroupMassLaws.bend as Laws

def adjust(~observe: Merge.Layer -> Nat,+a: Nat,+b: Nat,-state: Merge.Metered,
  same: {a == b : Nat},evidence: Laws.RunningTotal(~observe,a,state)) -> Laws.RunningTotal(~observe,b,state):
  %same : Laws.RunningTotal(~observe,_,state)
  evidence

def count_transfer(~C: Data,~measure: Observe.Measure(~C),+context: C,+base_total: Nat,+delta: Nat,
  -before: Merge.Layer,outcome: Merge.Metered,
  old: {Observe.layer_amount(~C,~measure,context,before) == base_total : Nat},
  change: Observe.MoreDelta(~C,~measure,context,delta,before,outcome)) ->
  Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(base_total,delta),outcome):
  match outcome:
    case Merge.Full{_,_}: Unit{}
    case Merge.FuelOut{_}: Unit{}
    case Merge.Running{_,Merge.Last{_}}: change
    case Merge.Running{_,Merge.More{after}}:
      -value = Observe.layer_amount(~C,~measure,context,after)
      -prior = Observe.layer_amount(~C,~measure,context,before)
      Equal.trans(Nat,value,Nat.add(prior,delta),Nat.add(base_total,delta),change,
        Equal.cong(Nat,Nat,n => Nat.add(n,delta),prior,base_total,old))

def then_layer(~observe: Merge.Layer -> Nat,+initial: Nat,+head: Nat,+tail: Nat,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  step: Merge.Layer -> Merge.Metered,-rest: Merge.Metered -> Merge.Metered,
  initial_ok: {observe(Merge.Layer{table,sizes,span}) == initial : Nat},
  copied: U.Snapshot(Merge.Slot,table),
  check_step: @start: Merge.Layer -> {observe(start) == initial : Nat} -> Laws.RunningTotal(~observe,Nat.add(initial,head),step(start)),
  check_rest: @next: Merge.Metered -> Laws.RunningTotal(~observe,Nat.add(initial,head),next) ->
    Laws.RunningTotal(~observe,Nat.add(Nat.add(initial,head),tail),rest(next))) ->
  Laws.RunningTotal(~observe,Nat.add(initial,Nat.add(head,tail)),rest(step(Merge.Layer{table,sizes,span}))):
  (+tree,+same) = copied
  %same : Laws.RunningTotal(~observe,Nat.add(initial,Nat.add(head,tail)),rest(step(Merge.Layer{_,sizes,span})))
  -copy : Merge.Layer = Merge.Layer{U.build(Merge.Slot,tree),sizes,span}
  -start : Merge.Layer = Merge.Layer{table,sizes,span}
  adjust(~observe,Nat.add(Nat.add(initial,head),tail),Nat.add(initial,Nat.add(head,tail)),
    rest(step(copy)),A.add_assoc(initial,head,tail),
    check_rest(step(Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
      check_step(Merge.Layer{U.build(Merge.Slot,tree),sizes,span},
        Equal.trans(Nat,observe(copy),observe(start),initial,
          Equal.cong(Array<Merge.Slot>,Nat,t => observe(Merge.Layer{t,sizes,span}),U.build(Merge.Slot,tree),table,same),initial_ok))))

def stopped(~observe: Merge.Layer -> Nat,+total: Nat,layer: Merge.Layer) ->
  Laws.RunningTotal(~observe,total,Merge.depleted(Merge.More{layer})):
  Merge.Layer{_,_,_} = layer
  Unit{}

def byte_snapshot(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+depth: Nat,+allowance: Nat,+cap: Nat,+shapes: +List<Game.Shape>,+border: Frontier.Border,
  +before: Upper.Cursor,+column: U32,+byte: Upper.Byte,+bins: +List<Weights.Bin>,+fuel: Nat,+initial: Nat,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  known: {Observe.layer_amount(~C,~measure,context,Merge.Layer{table,sizes,span}) == initial : Nat},copy: U.Snapshot(Merge.Slot,table)) ->
  Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Observe.shifted_amount(~C,~measure,~project,context,cap,before,column,byte,bins)),
    Merge.advance(~join,~project,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},
      before,column,byte,bins,fuel,Merge.More{Merge.Layer{table,sizes,span}})):
  (+tree,+same) = copy
  +change = Observe.shifted_amount(~C,~measure,~project,context,cap,before,column,byte,bins)
  +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
  %same : Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,change),
    Merge.advance(~join,~project,step,
      before,column,byte,bins,fuel,Merge.More{Merge.Layer{_,sizes,span}}))
  -rebuilt : Merge.Layer = Merge.Layer{U.build(Merge.Slot,tree),sizes,span}
  count_transfer(~C,~measure,context,initial,change,rebuilt,
    Merge.advance(~join,~project,step,
      before,column,byte,bins,fuel,Merge.More{Merge.Layer{U.build(Merge.Slot,tree),sizes,span}}),
    Equal.trans(Nat,Observe.layer_amount(~C,~measure,context,rebuilt),Observe.layer_amount(~C,~measure,context,Merge.Layer{table,sizes,span}),initial,
      Equal.cong(Array<Merge.Slot>,Nat,t => Observe.layer_amount(~C,~measure,context,Merge.Layer{t,sizes,span}),
        U.build(Merge.Slot,tree),table,same),known),
    Observe.codec_roof_advance_adds_observation(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,before,column,byte,bins,
      Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel,scope))

def count_byte(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+depth: Nat,+allowance: Nat,+cap: Nat,+shapes: +List<Game.Shape>,+border: Frontier.Border,
  +before: Upper.Cursor,+column: U32,+byte: Upper.Byte,+bins: +List<Weights.Bin>,+fuel: Nat,+initial: Nat,
  start: Merge.Layer,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  known: {Observe.layer_amount(~C,~measure,context,start) == initial : Nat}) ->
  Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Observe.shifted_amount(~C,~measure,~project,context,cap,before,column,byte,bins)),
    Merge.advance(~join,~project,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},
      before,column,byte,bins,fuel,Merge.More{start})):
  Merge.Layer{table,+sizes,+span} = start
  byte_snapshot(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,before,column,byte,bins,fuel,
    initial,table,sizes,span,scope,known,U.snapshot(Merge.Slot,table))

def bytes_count(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+depth: Nat,+allowance: Nat,+cap: Nat,+shapes: +List<Game.Shape>,+border: Frontier.Border,
  +before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,+raw: +List<Upper.Byte>,+initial: Nat,
  run: Merge.Metered,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  known: Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)) ->
  Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Laws.observed_bytes(~C,~measure,~project,context,cap,before,column,raw,bins)),
    Merge.expand_bytes(~join,~project,
      raw,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,bins,run)):
  match raw run:
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case _ Merge.Running{_,Merge.Last{_}}: Empty.absurd(
      Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),
        Nat.add(initial,Laws.observed_bytes(~C,~measure,~project,context,cap,before,column,raw,bins)),
        Merge.expand_bytes(~join,~project,
          raw,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},before,column,bins,run)),known)
    case Nil{} Merge.Running{0n,Merge.More{layer}}:
      Equal.trans(Nat,Observe.layer_amount(~C,~measure,context,layer),initial,Nat.add(initial,0n),known,
        Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)))
    case Nil{} Merge.Running{1n+_,Merge.More{layer}}:
      Equal.trans(Nat,Observe.layer_amount(~C,~measure,context,layer),initial,Nat.add(initial,0n),known,
        Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)))
    case Con{_,_} Merge.Running{0n,Merge.More{layer}}:
      stopped(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Laws.observed_bytes(~C,~measure,~project,context,cap,before,column,raw,bins)),layer)
    case Con{+byte,+rest} Merge.Running{1n++fuel,Merge.More{Merge.Layer{table,+sizes,+span}}}:
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      +head = Observe.shifted_amount(~C,~measure,~project,context,cap,before,column,byte,bins)
      +tail = Laws.observed_bytes(~C,~measure,~project,context,cap,before,column,rest,bins)
      then_layer(~Observe.layer_amount(~C,~measure,context),initial,head,tail,table,sizes,span,
        start => Merge.advance(~join,~project,step,before,column,byte,bins,fuel,Merge.More{start}),
        next => Merge.expand_bytes(~join,~project,rest,step,before,column,bins,next),
        known,U.snapshot(Merge.Slot,table),
        start => proof => count_byte(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,before,column,byte,bins,
          fuel,initial,start,scope,proof),
        next => proof => bytes_count(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,
          before,column,bins,rest,Nat.add(initial,head),next,scope,proof))

def skip_count(~observe: Merge.Layer -> Nat, fits: Bool,+fuel: Nat,+charge: Nat,+initial: Nat,
  layer: Merge.Layer,known: {observe(layer) == initial : Nat}) ->
  Laws.RunningTotal(~observe,Nat.add(initial,0n),Merge.skip(fits,fuel,charge,Merge.More{layer})):
  match fits:
    case True{}: Equal.trans(Nat,observe(layer),initial,Nat.add(initial,0n),known,
      Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)))
    case False{}: stopped(~observe,Nat.add(initial,0n),layer)

def choice_count(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+context: C,+depth: Nat,+allowance: Nat,+cap: Nat,+shapes: +List<Game.Shape>,+border: Frontier.Border,
  +cursor: Upper.Cursor,+column: U32,+charge: Nat,+bins: +List<Weights.Bin>,+raw: +List<Upper.Byte>,+initial: Nat,
  layer: Merge.Layer,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  known: {Observe.layer_amount(~C,~measure,context,layer) == initial : Nat}) ->
  Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Laws.observed_choice(~C,~measure,~project,blocked,context,cap,cursor,column,raw,bins)),
    Merge.check_choice(~join,~project,blocked,Groups.Choice{column,charge,raw},
      Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},cursor,bins,fuel,Merge.More{layer})):
  match blocked:
    case True{}: skip_count(~Observe.layer_amount(~C,~measure,context),Nat.is_le(charge,fuel),fuel,charge,initial,layer,known)
    case False{}:
      bytes_count(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,cursor,column,bins,raw,initial,
        Merge.Running{fuel,Merge.More{layer}},scope,known)

def Laws.codec_roof_grouped_choice_observation(C,join,measure,merge_add,empty,project,context,depth,allowance,cap,shapes,border,cursor,bins,options,initial,run,scope,known):
  match options run:
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case _ Merge.Running{_,Merge.Last{_}}: Empty.absurd(
      Laws.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Laws.observed_groups(~C,~measure,~project,context,cap,cursor,shapes,options,bins)),
        Merge.expand(~join,~project,
          options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},cursor,bins,run)),known)
    case Nil{} Merge.Running{_,Merge.More{layer}}:
      Equal.trans(Nat,Observe.layer_amount(~C,~measure,context,layer),initial,Nat.add(initial,0n),known,
        Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)))
    case Con{Groups.Choice{+column,+charge,+raw},+rest} Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,+span}}}:
      +step : Merge.ScanStep = Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border}
      +choice : Groups.Choice = Groups.Choice{column,charge,raw}
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      +head = Laws.observed_choice(~C,~measure,~project,blocked,context,cap,cursor,column,raw,bins)
      +tail = Laws.observed_groups(~C,~measure,~project,context,cap,cursor,shapes,rest,bins)
      then_layer(~Observe.layer_amount(~C,~measure,context),initial,head,tail,table,sizes,span,
        start => Merge.check_choice(~join,~project,blocked,choice,step,cursor,bins,fuel,Merge.More{start}),
        next => Merge.expand(~join,~project,rest,step,cursor,bins,next),
        known,U.snapshot(Merge.Slot,table),
        start => proof => choice_count(~C,~join,~measure,~merge_add,~empty,~project,blocked,context,depth,allowance,cap,shapes,border,
          cursor,column,charge,bins,raw,initial,start,fuel,scope,proof),
        next => proof => Laws.codec_roof_grouped_choice_observation(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,
          cursor,bins,rest,Nat.add(initial,head),next,scope,proof))

def Laws.codec_roof_grouped_choice_mass(each,mass,project,base,sum,wanted,holes,odd,depth,allowance,cap,shapes,border,cursor,bins,options,initial,run,scope,known):
  Laws.codec_roof_grouped_choice_observation(~Label.Label,~(a => b => Weights.merge_with(~each,a,b,base)),~Label.selected(~mass),
    ~Insert.selected_join(~each,~mass,~base,~sum),~Advance.empty_selected(~mass),~project,Label.Label{wanted,holes,odd},
    depth,allowance,cap,shapes,border,cursor,bins,options,initial,run,scope,known)
