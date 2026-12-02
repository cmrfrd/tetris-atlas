import Base
import ./CodecRoofFusedTransport.bend as Transport
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecRoofChargeExpand.bend as ExpandProof
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeReference.bend as ReferenceProof
import ./CodecRoofChargeReferenceLaws.bend as Reference
import ./CodecRoofChargeSpanLaws.bend as Laws
import ./CodecRoofGroupMass.bend as Transfer
import ./CodecRoofGroupMassLaws.bend as Plain
import ./CodecRoofLabelScoreLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanObservation.bend as Source
import ./CodecArrayMassLaws.bend as ArrayMass
import ./CodecRoofLayer.bend as ReadyProof
import ./CodecRoofLayerLaws.bend as Ready
import ./CodecRoofSpanTotal.bend as SpanTotalProof
import ./CodecRoofSpanTotalLaws.bend as SpanTotal
import ./CodecRoofWholeSource.bend as WholeProof
import ./CodecRoofWholeSourceLaws.bend as Whole

def prepared(pass: Source.Pass) -> +List<Groups.ChargedChoice>:
  Groups.charged_choices(Source.options(pass))

def visit(slot: Merge.Slot,+pass: Source.Pass,run: Merge.Metered) -> Merge.Metered:
  Merge.charged_slot(slot,prepared(pass),Source.step(pass),run)

def walk(+pass: Source.Pass,left: Nat,at: U32,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot) -> Merge.Metered:
  Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,prepared(pass),Source.step(pass),run,take)

def slot_amount(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),+context: C,pass: Source.Pass,slot: Merge.Slot) -> Nat:
  Source.observed_slot(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,pass,slot)

def walk_amount(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),+context: C,pass: Source.Pass,
  left: Nat,at: U32,take: Array<Merge.Slot> & Merge.Slot) -> Nat:
  Source.observed_walk(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,pass,left,at,take)

def count_used(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Reference.ExactScale(~mass),
  ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score)),
  +context: C,+pass: Expand.Pass,+stored: Merge.Key,+bins: +List<Weights.Bin>,+options: +List<Groups.Choice>,+initial: Nat,run: Merge.Metered,
  scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  known: Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),initial,run)) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),Nat.add(initial,Reference.plain_amount(~C,~mass,~score,context,pass,Merge.cursor(stored),bins,options)),
    Merge.expand_charged(Groups.charged_choices(options),Expand.step(pass),Merge.cursor(stored),bins,run)):
  +source = Merge.cursor(stored)
  +packed = Groups.charged_choices(options)
  +charged = Expand.groups_amount(~C,~Label.measure(~C,~mass,~score),context,pass,source,bins,packed)
  +plain = Reference.plain_amount(~C,~mass,~score,context,pass,source,bins,options)
  Transfer.adjust(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),Nat.add(initial,charged),Nat.add(initial,plain),
    Merge.expand_charged(packed,Expand.step(pass),source,bins,run),
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),charged,plain,
      Reference.codec_roof_charged_options_exact(~C,~mass,~score,~scales,context,pass,source,bins,options)),
    Expand.codec_roof_charged_expansion_observation(~C,~Label.measure(~C,~mass,~score),~merge_add,~(_ => _ => {==}),
      context,pass,source,bins,packed,initial,run,scope,known))

def count_slot(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Reference.ExactScale(~mass),
  ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score)),
  +context: C,+pass: Source.Pass,+slot: Merge.Slot,+initial: Nat,run: Merge.Metered,
  scope: {Nat.is_le(Source.depth(pass),31n) == True{} : Bool},
  known: Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),initial,run)) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),Nat.add(initial,slot_amount(~C,~mass,~score,context,pass,slot)),visit(slot,pass,run)):
  match pass slot:
    case _ Merge.Open{}: ExpandProof.nothing(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),initial,run,known)
    case Source.Pass{depth,allowance,cap,shapes,border,options} Merge.Used{stored,bins,_}:
      count_used(~C,~mass,~score,~scales,~merge_add,context,Expand.Pass{depth,allowance,cap,shapes,border},
        stored,bins,options,initial,run,scope,known)

def next_slot(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Reference.ExactScale(~mass),
  ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score)),
  +context: C,+pass: Source.Pass,+slot: Merge.Slot,+left: Nat,+at: U32,+fuel: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  scope: {Nat.is_le(Source.depth(pass),31n) == True{} : Bool},
  known: {Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context,Merge.Layer{table,sizes,span}) == initial : Nat},
  source_copy: U.Snapshot(Merge.Slot,source),target_copy: U.Snapshot(Merge.Slot,table),
  resume: @seen: Array<Merge.Slot> & Merge.Slot -> @run: Merge.Metered ->
    Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),Nat.add(initial,slot_amount(~C,~mass,~score,context,pass,slot)),run) ->
    Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),
      Nat.add(Nat.add(initial,slot_amount(~C,~mass,~score,context,pass,slot)),walk_amount(~C,~mass,~score,context,pass,left,at,seen)),
      walk(pass,left,at,run,seen))) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),
    Nat.add(initial,Nat.add(slot_amount(~C,~mass,~score,context,pass,slot),walk_amount(~C,~mass,~score,context,pass,left,at,Array.get(Merge.Slot,source,at)))),
    walk(pass,left,at,visit(slot,pass,Merge.Running{fuel,Merge.More{Merge.Layer{table,sizes,span}}}),Array.get(Merge.Slot,source,at))):
  (+tree,same) = source_copy
  %same : Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),
    Nat.add(initial,Nat.add(slot_amount(~C,~mass,~score,context,pass,slot),walk_amount(~C,~mass,~score,context,pass,left,at,Array.get(Merge.Slot,_,at)))),
    walk(pass,left,at,visit(slot,pass,Merge.Running{fuel,Merge.More{Merge.Layer{table,sizes,span}}}),Array.get(Merge.Slot,_,at)))
  +head = slot_amount(~C,~mass,~score,context,pass,slot)
  +tail = walk_amount(~C,~mass,~score,context,pass,left,at,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at))
  Transfer.then_layer(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),initial,head,tail,table,sizes,span,
    start => visit(slot,pass,Merge.Running{fuel,Merge.More{start}}),
    run => walk(pass,left,at,run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),at)),known,target_copy,
    start => proof => count_slot(~C,~mass,~score,~scales,~merge_add,context,pass,slot,initial,Merge.Running{fuel,Merge.More{start}},scope,proof),
    later => proof => resume(Array.get(Merge.Slot,U.build(Merge.Slot,tree),at),later,proof))

def count_walk(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Reference.ExactScale(~mass),
  ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score)),
  +context: C,+pass: Source.Pass,left: Nat,+at: U32,+initial: Nat,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot,
  +scope: {Nat.is_le(Source.depth(pass),31n) == True{} : Bool},
  known: Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),initial,run)) ->
  Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),Nat.add(initial,walk_amount(~C,~mass,~score,context,pass,left,at,take)),
    walk(pass,left,at,run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case _ Merge.Running{_,Merge.Last{_}} _: Empty.absurd(
      Plain.RunningTotal(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),Nat.add(initial,walk_amount(~C,~mass,~score,context,pass,left,at,take)),
        walk(pass,left,at,run,take)),known)
    case 0n Merge.Running{_,Merge.More{_}} Tuple{_,+slot}:
      count_slot(~C,~mass,~score,~scales,~merge_add,context,pass,slot,initial,run,scope,known)
    case 1n++k Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,+span}}} Tuple{source,+slot}:
      +next = U32.add(at,1)
      +head = slot_amount(~C,~mass,~score,context,pass,slot)
      next_slot(~C,~mass,~score,~scales,~merge_add,context,pass,slot,k,next,fuel,initial,
        source,table,sizes,span,scope,known,U.snapshot(Merge.Slot,source),U.snapshot(Merge.Slot,table),
        seen => later => proof => count_walk(~C,~mass,~score,~scales,~merge_add,context,pass,k,next,Nat.add(initial,head),later,seen,scope,proof))

def Laws.codec_roof_charged_scan_observation(C,mass,score,scales,merge_add,context,depth,allowance,cap,shapes,border,raw,source,target,fuel,initial,scope,known):
  match source:
    case Merge.Layer{_,_,Merge.NoneUsed{}}:
      ExpandProof.nothing(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),initial,Merge.Running{fuel,Merge.More{target}},known)
    case Merge.Layer{array,_,Merge.Covered{+first,last}}:
      +pass : Source.Pass = Source.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)}
      +at = U32.from_nat(first)
      count_walk(~C,~mass,~score,~scales,~merge_add,context,pass,Nat.sub(last,first),at,initial,Merge.Running{fuel,Merge.More{target}},
        Array.get(Merge.Slot,array,at),scope,known)

def stage_from_tree(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Reference.ExactScale(~mass),
  ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score)),
  +context: C,+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,stage: Upper.Stage,
  +tree: U.Tree<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},ready: Ready.Ready(depth,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})) ->
  Laws.StageCount(~C,~mass,~score,context,cap,depth,allowance,border,stage,Merge.Layer{U.build(Merge.Slot,tree),sizes,span},fuel):
  match stage:
    case Upper.Stage{+raw,+shapes}:
      ((perfect,bounded),padding) = ready
      +column : Whole.Column<C> = Whole.Column{context,cap,stage}
      +pass = Whole.pass(~C,~Groups.representative,column,depth,allowance,border)
      +source_amount = Source.observed_span(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,pass,span,U.build(Merge.Slot,tree))
      +slot_amount = ArrayMass.total(~Merge.Slot,~Source.observed_slot(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,pass),U.build(Merge.Slot,tree))
      -source : Merge.Layer = Merge.Layer{U.build(Merge.Slot,tree),sizes,span}
      +expected = Whole.layer_before(~C,~mass,~score,~Merge.relaxed_key,~Groups.representative,column,Merge.Layer{U.build(Merge.Slot,tree),sizes,span})
      -outcome = Laws.run(cap,depth,allowance,border,stage,source,fuel)
      +plan = Merge.layout_limited(depth,allowance)
      Transfer.adjust(~Observe.layer_amount(~C,~Label.measure(~C,~mass,~score),context),source_amount,expected,outcome,
        Equal.trans(Nat,source_amount,slot_amount,expected,
          SpanTotal.codec_roof_span_observes_whole(~C,~Label.measure(~C,~mass,~score),~Merge.relaxed_key,context,pass,
            U.build(Merge.Slot,tree),span,depth,scope,perfect,bounded,padding),
          Whole.codec_roof_whole_source_score(~C,~mass,~score,~Merge.relaxed_key,~Groups.representative,context,cap,stage,
            depth,allowance,border,U.build(Merge.Slot,tree))),
        Laws.codec_roof_charged_scan_observation(~C,~mass,~score,~scales,~merge_add,context,depth,allowance,cap,shapes,border,raw,
          Merge.Layer{U.build(Merge.Slot,tree),sizes,span},Merge.fresh(plan),fuel,0n,scope,
          Observe.codec_roof_fresh_observation_zero(~C,~Label.measure(~C,~mass,~score),context,plan)))

def stage_from_snapshot(~C: Data,~mass: Digits.Number -> Nat,~score: Label.Score(~C),~scales: Reference.ExactScale(~mass),
  ~merge_add: Observe.JoinAdds(~C,~Weights.add,~Label.measure(~C,~mass,~score)),
  +context: C,+cap: Nat,+depth: Nat,+allowance: Nat,+border: Frontier.Border,+stage: Upper.Stage,
  -table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,+fuel: Nat,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},snapshot: U.Snapshot(Merge.Slot,table)) ->
  Ready.Ready(depth,Merge.Layer{table,sizes,span}) ->
  Laws.StageCount(~C,~mass,~score,context,cap,depth,allowance,border,stage,Merge.Layer{table,sizes,span},fuel):
  (+tree,same) = snapshot
  %same : Ready.Ready(depth,Merge.Layer{_,sizes,span}) ->
    Laws.StageCount(~C,~mass,~score,context,cap,depth,allowance,border,stage,Merge.Layer{_,sizes,span},fuel)
  ready => stage_from_tree(~C,~mass,~score,~scales,~merge_add,context,cap,depth,allowance,border,stage,tree,sizes,span,fuel,scope,ready)

def Laws.codec_roof_charged_completed_stage(C,mass,score,scales,merge_add,context,cap,depth,allowance,border,stage,source,fuel,scope,ready):
  Merge.Layer{table,sizes,span} = source
  stage_from_snapshot(~C,~mass,~score,~scales,~merge_add,context,cap,depth,allowance,border,stage,table,sizes,span,fuel,scope,
    U.snapshot(Merge.Slot,table))(ready)

def emit_ready(fits: Bool,+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+ways: Nat,charge: Groups.Charge,
  +bins: +List<Weights.Bin>,+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  checked: Ready.TargetReady(Expand.depth(pass),target)) ->
  Ready.ReadyMeter(Expand.depth(pass),Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,target)):
  match fits pass charge:
    case False{} _ _: ReadyProof.exhausted(Expand.depth(pass),target)
    case True{} Expand.Pass{+depth,+allowance,+cap,+shapes,+border} Groups.Charge{ceiling,+cost,+odd}:
      +key = Merge.relaxed_step(before,column,ceiling)
      +remaining = Nat.sub(fuel,ways)
      Transport.check(~(+n => aim => Ready.TargetReady(n,aim)),~(+n => run => Ready.ReadyMeter(n,run)),depth,
        ways,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,cost,odd,remaining,target,checked,
        aim => ready => ReadyProof.emit_ready(~Weights.add,aim,depth,allowance,shapes,cap,border,key,
          Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,remaining,scope,ready))

def charges_ready(+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,charges: +List<Groups.Counted>,
  run: Merge.Metered,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},checked: Ready.ReadyMeter(Expand.depth(pass),run)) ->
  Ready.ReadyMeter(Expand.depth(pass),Merge.expand_charges(charges,Expand.step(pass),before,column,bins,run)):
  match charges run:
    case Nil{} _: checked
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case Con{Groups.Counted{+charge,+ways},+rest} Merge.Running{+fuel,target}:
      +fits = Nat.is_le(ways,fuel)
      ReadyProof.target_then(
        aim => Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,aim),
        next => Merge.expand_charges(rest,Expand.step(pass),before,column,bins,next),
        Expand.depth(pass),target,checked,ReadyProof.snapshot(target),
        aim => good => emit_ready(fits,pass,before,column,ways,charge,bins,fuel,aim,scope,good),
        next => good => charges_ready(pass,before,column,bins,rest,next,scope,good))

def choice_ready(blocked: Bool,choice: Groups.ChargedChoice,+pass: Expand.Pass,+before: Upper.Cursor,
  +bins: +List<Weights.Bin>,+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  checked: Ready.TargetReady(Expand.depth(pass),target)) ->
  Ready.ReadyMeter(Expand.depth(pass),Merge.charged_choice(blocked,choice,Expand.step(pass),before,bins,fuel,target)):
  match blocked choice:
    case True{} Groups.ChargedChoice{_,+total,_}: ReadyProof.skip_ready(Nat.is_le(total,fuel),Expand.depth(pass),fuel,total,target,checked)
    case False{} Groups.ChargedChoice{column,_,charges}:
      charges_ready(pass,before,column,bins,charges,Merge.Running{fuel,target},scope,checked)

def choices_ready(+pass: Expand.Pass,+before: Upper.Cursor,+bins: +List<Weights.Bin>,options: +List<Groups.ChargedChoice>,
  run: Merge.Metered,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},checked: Ready.ReadyMeter(Expand.depth(pass),run)) ->
  Ready.ReadyMeter(Expand.depth(pass),Merge.expand_charged(options,Expand.step(pass),before,bins,run)):
  match pass options run:
    case _ Nil{} _: checked
    case _ _ Merge.Full{_,_}: Unit{}
    case _ _ Merge.FuelOut{_}: Unit{}
    case Expand.Pass{_,_,_,_,_} Con{Groups.ChargedChoice{+column,+total,+charges},+rest} Merge.Running{+fuel,target}:
      +choice : Groups.ChargedChoice = Groups.ChargedChoice{column,total,charges}
      +blocked = Expand.denied(pass,before,column)
      ReadyProof.target_then(
        aim => Merge.charged_choice(blocked,choice,Expand.step(pass),before,bins,fuel,aim),
        next => Merge.expand_charged(rest,Expand.step(pass),before,bins,next),Expand.depth(pass),target,checked,ReadyProof.snapshot(target),
        aim => good => choice_ready(blocked,choice,pass,before,bins,fuel,aim,scope,good),
        next => good => choices_ready(pass,before,bins,rest,next,scope,good))

def slot_ready(+pass: Expand.Pass,slot: Merge.Slot,+options: +List<Groups.ChargedChoice>,run: Merge.Metered,
  scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},checked: Ready.ReadyMeter(Expand.depth(pass),run)) ->
  Ready.ReadyMeter(Expand.depth(pass),Merge.charged_slot(slot,options,Expand.step(pass),run)):
  match slot:
    case Merge.Open{}: checked
    case Merge.Used{key,bins,_}: choices_ready(pass,Merge.cursor(key),bins,options,run,scope,checked)

def walk_ready(+pass: Expand.Pass,+options: +List<Groups.ChargedChoice>,left: Nat,+at: U32,run: Merge.Metered,
  take: Array<Merge.Slot> & Merge.Slot,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  checked: Ready.ReadyMeter(Expand.depth(pass),run)) ->
  Ready.ReadyMeter(Expand.depth(pass),Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,options,Expand.step(pass),run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case 0n Merge.Running{_,_} Tuple{_,slot}: slot_ready(pass,slot,options,run,scope,checked)
    case 1n++k Merge.Running{+fuel,target} Tuple{source,+slot}:
      +next = U32.add(at,1)
      +step = Expand.step(pass)
      ReadyProof.target_then(
        aim => Merge.charged_slot(slot,options,step,Merge.Running{fuel,aim}),
        after => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,k,next,options,step,after,Array.get(Merge.Slot,source,next)),
        Expand.depth(pass),target,checked,ReadyProof.snapshot(target),
        aim => good => slot_ready(pass,slot,options,Merge.Running{fuel,aim},scope,good),
        after => good => walk_ready(pass,options,k,next,after,Array.get(Merge.Slot,source,next),scope,good))

def Laws.codec_roof_charged_scan_ready(source,raw,depth,allowance,shapes,cap,border,fuel,target,depth_ok,checked):
  match source:
    case Merge.Layer{_,_,Merge.NoneUsed{}}: checked
    case Merge.Layer{array,_,Merge.Covered{+first,last}}:
      +pass : Expand.Pass = Expand.Pass{depth,allowance,cap,shapes,border}
      +at = U32.from_nat(first)
      walk_ready(pass,Groups.charged_choices(Groups.choices(~Groups.representative,raw)),Nat.sub(last,first),at,Merge.Running{fuel,target},
        Array.get(Merge.Slot,array,at),depth_ok,checked)
