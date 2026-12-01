import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecRoofChargeEmit.bend as EmitProof
import ./CodecRoofChargeEmitLaws.bend as Emit
import ./CodecRoofGroupMass.bend as Transfer
import ./CodecRoofGroupMassLaws.bend as Plain
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofChargeExpandLaws.bend as Laws

def step_total(~C: Data,~measure: Observe.Measure(~C),+context: C,+initial: Nat,+delta: Nat,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,apply: Merge.Layer -> Merge.Metered,
  certify: @layer: Merge.Layer -> Observe.MoreDelta(~C,~measure,context,delta,layer,apply(layer)),
  known: {Observe.layer_amount(~C,~measure,context,Merge.Layer{table,sizes,span}) == initial : Nat},
  view: U.Snapshot(Merge.Slot,table)) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,delta),apply(Merge.Layer{table,sizes,span})):
  (+tree,+same) = view
  %same : Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,delta),apply(Merge.Layer{_,sizes,span}))
  -rebuilt : Merge.Layer = Merge.Layer{U.build(Merge.Slot,tree),sizes,span}
  -start : Merge.Layer = Merge.Layer{table,sizes,span}
  Transfer.count_transfer(~C,~measure,context,initial,delta,rebuilt,
    apply(Merge.Layer{U.build(Merge.Slot,tree),sizes,span}),
    Equal.trans(Nat,Observe.layer_amount(~C,~measure,context,rebuilt),Observe.layer_amount(~C,~measure,context,start),initial,
      Equal.cong(Array<Merge.Slot>,Nat,t => Observe.layer_amount(~C,~measure,context,Merge.Layer{t,sizes,span}),
        U.build(Merge.Slot,tree),table,same),known),
    certify(Merge.Layer{U.build(Merge.Slot,tree),sizes,span}))

def emit_delta(~C: Data,~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~Weights.add,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),+context: C,+pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,
  +ways: Nat,+charge: Groups.Charge,+bins: +List<Weights.Bin>,+fuel: Nat,layer: Merge.Layer,+fits: Bool,
  scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool}) ->
  Observe.MoreDelta(~C,~measure,context,Laws.amount(~C,~measure,context,pass,cursor,column,ways,charge,bins),layer,
    Merge.emit_charge(fits,ways,charge,Laws.step(pass),cursor,column,bins,fuel,Merge.More{layer})):
  Laws.Pass{depth,allowance,cap,shapes,border} = pass
  Emit.codec_roof_emit_charge_adds_observation(~C,~measure,~merge_add,~empty,context,depth,allowance,cap,shapes,border,cursor,column,
    ways,charge,bins,layer,fuel,fits,scope)

def count_charge(~C: Data,~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~Weights.add,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),+context: C,+pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,
  +ways: Nat,+charge: Groups.Charge,+bins: +List<Weights.Bin>,+fuel: Nat,+initial: Nat,layer: Merge.Layer,
  scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool},known: {Observe.layer_amount(~C,~measure,context,layer) == initial : Nat}) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Laws.amount(~C,~measure,context,pass,cursor,column,ways,charge,bins)),
    Merge.emit_charge(Nat.is_le(ways,fuel),ways,charge,Laws.step(pass),cursor,column,bins,fuel,Merge.More{layer})):
  Merge.Layer{table,+sizes,+span} = layer
  +fits = Nat.is_le(ways,fuel)
  step_total(~C,~measure,context,initial,Laws.amount(~C,~measure,context,pass,cursor,column,ways,charge,bins),table,sizes,span,
    start => Merge.emit_charge(fits,ways,charge,Laws.step(pass),cursor,column,bins,fuel,Merge.More{start}),
    start => emit_delta(~C,~measure,~merge_add,~empty,context,pass,cursor,column,ways,charge,bins,fuel,start,fits,scope),
    known,U.snapshot(Merge.Slot,table))

def nothing(~observe: Merge.Layer -> Nat,+initial: Nat,-run: Merge.Metered,
  known: Plain.RunningTotal(~observe,initial,run)) -> Plain.RunningTotal(~observe,Nat.add(initial,0n),run):
  Transfer.adjust(~observe,initial,Nat.add(initial,0n),run,Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)),known)

def charges_count(~C: Data,~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~Weights.add,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),+context: C,+pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,
  +bins: +List<Weights.Bin>,+charges: +List<Groups.Counted>,+initial: Nat,run: Merge.Metered,
  +scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool},
  known: Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Laws.charges_amount(~C,~measure,context,pass,cursor,column,bins,charges)),
    Merge.expand_charges(charges,Laws.step(pass),cursor,column,bins,run)):
  match charges run:
    case Nil{} _: nothing(~Observe.layer_amount(~C,~measure,context),initial,run,known)
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case _ Merge.Running{_,Merge.Last{_}}:
      Empty.absurd(Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),
        Nat.add(initial,Laws.charges_amount(~C,~measure,context,pass,cursor,column,bins,charges)),
        Merge.expand_charges(charges,Laws.step(pass),cursor,column,bins,run)),known)
    case Con{Groups.Counted{+charge,+ways},+rest} Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,+span}}}:
      +head = Laws.amount(~C,~measure,context,pass,cursor,column,ways,charge,bins)
      +tail = Laws.charges_amount(~C,~measure,context,pass,cursor,column,bins,rest)
      Transfer.then_layer(~Observe.layer_amount(~C,~measure,context),initial,head,tail,table,sizes,span,
        start => Merge.emit_charge(Nat.is_le(ways,fuel),ways,charge,Laws.step(pass),cursor,column,bins,fuel,Merge.More{start}),
        next => Merge.expand_charges(rest,Laws.step(pass),cursor,column,bins,next),
        known,U.snapshot(Merge.Slot,table),
        start => proof => count_charge(~C,~measure,~merge_add,~empty,context,pass,cursor,column,ways,charge,bins,fuel,initial,start,scope,proof),
        next => proof => charges_count(~C,~measure,~merge_add,~empty,context,pass,cursor,column,bins,rest,Nat.add(initial,head),next,scope,proof))

def choice_count(~C: Data,~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~Weights.add,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),blocked: Bool,+context: C,+pass: Laws.Pass,+cursor: Upper.Cursor,+column: U32,
  +bins: +List<Weights.Bin>,+charges: +List<Groups.Counted>,+total: Nat,+fuel: Nat,+initial: Nat,layer: Merge.Layer,
  +scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool},known: {Observe.layer_amount(~C,~measure,context,layer) == initial : Nat}) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Laws.choice_amount(~C,~measure,blocked,context,pass,cursor,column,bins,charges)),
    Merge.charged_choice(blocked,Groups.ChargedChoice{column,total,charges},Laws.step(pass),cursor,bins,fuel,Merge.More{layer})):
  match blocked:
    case True{}: Transfer.skip_count(~Observe.layer_amount(~C,~measure,context),Nat.is_le(total,fuel),fuel,total,initial,layer,known)
    case False{}: charges_count(~C,~measure,~merge_add,~empty,context,pass,cursor,column,bins,charges,initial,Merge.Running{fuel,Merge.More{layer}},scope,known)

def Laws.codec_roof_charged_expansion_observation(C,measure,merge_add,empty,context,pass,source,bins,options,initial,run,scope,known):
  match pass options run:
    case _ Nil{} _: nothing(~Observe.layer_amount(~C,~measure,context),initial,run,known)
    case _ _ Merge.Full{_,_}: Unit{}
    case _ _ Merge.FuelOut{_}: Unit{}
    case _ _ Merge.Running{_,Merge.Last{_}}:
      Empty.absurd(Plain.RunningTotal(~Observe.layer_amount(~C,~measure,context),
        Nat.add(initial,Laws.groups_amount(~C,~measure,context,pass,source,bins,options)),
        Merge.expand_charged(options,Laws.step(pass),source,bins,run)),known)
    case Laws.Pass{_,_,_,_,_} Con{Groups.ChargedChoice{+column,+total,+charges},+rest} Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,+span}}}:
      +blocked = Laws.denied(pass,source,column)
      +head = Laws.choice_amount(~C,~measure,blocked,context,pass,source,column,bins,charges)
      +tail = Laws.groups_amount(~C,~measure,context,pass,source,bins,rest)
      Transfer.then_layer(~Observe.layer_amount(~C,~measure,context),initial,head,tail,table,sizes,span,
        start => Merge.charged_choice(blocked,Groups.ChargedChoice{column,total,charges},Laws.step(pass),source,bins,fuel,Merge.More{start}),
        next => Merge.expand_charged(rest,Laws.step(pass),source,bins,next),
        known,U.snapshot(Merge.Slot,table),
        start => proof => choice_count(~C,~measure,~merge_add,~empty,blocked,context,pass,source,column,bins,charges,total,fuel,initial,start,scope,proof),
        next => proof => Laws.codec_roof_charged_expansion_observation(~C,~measure,~merge_add,~empty,context,pass,source,bins,rest,
          Nat.add(initial,head),next,scope,proof))
