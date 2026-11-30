import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecRoofAdvanceMass.bend as Advance
import ./CodecRoofInsertMass.bend as Insert
import ./CodecRoofInsertMassLaws.bend as Label
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofGroupMass.bend as Proof
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofSpanMassLaws.bend as Laws
import ./CodecRoofSpanObservation.bend as Observed

def nothing_added(~observe: Merge.Layer -> Nat,+initial: Nat,-run: Merge.Metered,
  known: Group.RunningTotal(~observe,initial,run)) -> Group.RunningTotal(~observe,Nat.add(initial,0n),run):
  Proof.adjust(~observe,initial,Nat.add(initial,0n),run,Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)),known)

def count_slot(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Observed.Pass,+slot: Merge.Slot,+initial: Nat, run: Merge.Metered,
  scope: {Nat.is_le(Observed.depth(pass),31n) == True{} : Bool}, known: Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)) ->
  Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Observed.observed_slot(~C,~measure,~project,context,pass,slot)),
    Merge.from_slot(~join,~project,slot,Observed.options(pass),Observed.step(pass),run)):
  match pass slot:
    case _ Merge.Open{}: nothing_added(~Observe.layer_amount(~C,~measure,context),initial,run,known)
    case Observed.Pass{+depth,+allowance,+cap,+shapes,+border,+options} Merge.Used{stored,bins,_}:
      Group.codec_roof_grouped_choice_observation(~C,~join,~measure,~merge_add,~empty,~project,context,depth,allowance,cap,shapes,border,
        Merge.cursor(stored),bins,options,initial,run,scope,known)

def with_source(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Observed.Pass,+slot: Merge.Slot,+left: Nat,+next: U32,+fuel: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  scope: {Nat.is_le(Observed.depth(pass),31n) == True{} : Bool},
  known: {Observe.layer_amount(~C,~measure,context,Merge.Layer{table,sizes,span}) == initial : Nat},
  source_copy: U.Snapshot(Merge.Slot,source),target_copy: U.Snapshot(Merge.Slot,table),
  resume: @seen: Array<Merge.Slot> & Merge.Slot -> @run: Merge.Metered ->
    Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Observed.observed_slot(~C,~measure,~project,context,pass,slot)),run) ->
    Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),
      Nat.add(Nat.add(initial,Observed.observed_slot(~C,~measure,~project,context,pass,slot)),Observed.observed_walk(~C,~measure,~project,context,pass,left,next,seen)),
      Merge.traverse(~join,~project,left,next,Observed.options(pass),Observed.step(pass),run,seen))) ->
  Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Nat.add(Observed.observed_slot(~C,~measure,~project,context,pass,slot),Observed.observed_walk(~C,~measure,~project,context,pass,left,next,Array.get(Merge.Slot,source,next)))),
    Merge.traverse(~join,~project,left,next,Observed.options(pass),Observed.step(pass),
      Merge.from_slot(~join,~project,slot,Observed.options(pass),Observed.step(pass),
        Merge.Running{fuel,Merge.More{Merge.Layer{table,sizes,span}}}),Array.get(Merge.Slot,source,next))):
  (+tree,rebuild) = source_copy
  %rebuild : Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),
    Nat.add(initial,Nat.add(Observed.observed_slot(~C,~measure,~project,context,pass,slot),Observed.observed_walk(~C,~measure,~project,context,pass,left,next,Array.get(Merge.Slot,_,next)))),
    Merge.traverse(~join,~project,left,next,Observed.options(pass),Observed.step(pass),
      Merge.from_slot(~join,~project,slot,Observed.options(pass),Observed.step(pass),
        Merge.Running{fuel,Merge.More{Merge.Layer{table,sizes,span}}}),Array.get(Merge.Slot,_,next)))
  +head = Observed.observed_slot(~C,~measure,~project,context,pass,slot)
  +tail = Observed.observed_walk(~C,~measure,~project,context,pass,left,next,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next))
  Proof.then_layer(~Observe.layer_amount(~C,~measure,context),initial,head,tail,table,sizes,span,
    start => Merge.from_slot(~join,~project,slot,Observed.options(pass),Observed.step(pass),
      Merge.Running{fuel,Merge.More{start}}),
    run => Merge.traverse(~join,~project,left,next,Observed.options(pass),Observed.step(pass),run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next)),
    known,target_copy,
    start => good => count_slot(~C,~join,~measure,~merge_add,~empty,~project,context,pass,slot,initial,Merge.Running{fuel,Merge.More{start}},scope,good),
    later => good => resume(Array.get(Merge.Slot,U.build(Merge.Slot,tree),next),later,good))

def count_walk(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Observed.Pass,+left: Nat,+at: U32,+initial: Nat,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot,
  +scope: {Nat.is_le(Observed.depth(pass),31n) == True{} : Bool}, known: Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)) ->
  Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Observed.observed_walk(~C,~measure,~project,context,pass,left,at,take)),
    Merge.traverse(~join,~project,left,at,Observed.options(pass),Observed.step(pass),run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case _ Merge.Running{_,Merge.Last{_}} _: Empty.absurd(
      Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Observed.observed_walk(~C,~measure,~project,context,pass,left,at,take)),
        Merge.traverse(~join,~project,left,at,Observed.options(pass),Observed.step(pass),run,take)),known)
    case 0n Merge.Running{_,Merge.More{_}} Tuple{_,+slot}:
      count_slot(~C,~join,~measure,~merge_add,~empty,~project,context,pass,slot,initial,run,scope,known)
    case 1n++k Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,+span}}} Tuple{source,+slot}:
      +next = U32.add(at,1)
      +head = Observed.observed_slot(~C,~measure,~project,context,pass,slot)
      with_source(~C,~join,~measure,~merge_add,~empty,~project,context,pass,slot,k,next,fuel,initial,
        source,table,sizes,span,scope,known,U.snapshot(Merge.Slot,source),U.snapshot(Merge.Slot,table),
        seen => later => good => count_walk(~C,~join,~measure,~merge_add,~empty,~project,context,pass,k,next,Nat.add(initial,head),later,seen,scope,good))

def count_span(~C: Data,~join: Merge.CoefficientJoin(),~measure: Observe.Measure(~C),~merge_add: Observe.JoinAdds(~C,~join,~measure),
  ~empty: Observe.EmptyZero(~C,~measure),~project: Upper.Cursor -> Merge.Key,
  +context: C,+pass: Observed.Pass,span: Merge.Span,array: Array<Merge.Slot>,+initial: Nat,run: Merge.Metered,
  scope: {Nat.is_le(Observed.depth(pass),31n) == True{} : Bool}, known: Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),initial,run)) ->
  Group.RunningTotal(~Observe.layer_amount(~C,~measure,context),Nat.add(initial,Observed.observed_span(~C,~measure,~project,context,pass,span,array)),
    Merge.scan_span(~join,~project,span,Observed.options(pass),Observed.step(pass),array,run)):
  match span:
    case Merge.NoneUsed{}: nothing_added(~Observe.layer_amount(~C,~measure,context),initial,run,known)
    case Merge.Covered{+first,last}:
      +at = U32.from_nat(first)
      count_walk(~C,~join,~measure,~merge_add,~empty,~project,context,pass,Nat.sub(last,first),at,initial,run,Array.get(Merge.Slot,array,at),scope,known)

def Laws.codec_roof_grouped_scan_observation(C,join,measure,merge_add,empty,project,context,depth,allowance,cap,shapes,border,raw,source,target,fuel,initial,scope,known):
  Merge.Layer{table,_,bounds} = source
  +pass : Observed.Pass = Observed.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)}
  count_span(~C,~join,~measure,~merge_add,~empty,~project,context,pass,bounds,table,initial,
    Merge.Running{fuel,Merge.More{target}},scope,known)

def Laws.codec_roof_grouped_scan_mass(each,mass,project,base,sum,wanted,holes,odd,depth,allowance,cap,shapes,border,raw,source,target,fuel,initial,scope,known):
  Laws.codec_roof_grouped_scan_observation(~Label.Label,~(a => b => Weights.merge_with(~each,a,b,base)),~Label.selected(~mass),
    ~Insert.selected_join(~each,~mass,~base,~sum),~Advance.empty_selected(~mass),~project,Label.Label{wanted,holes,odd},
    depth,allowance,cap,shapes,border,raw,source,target,fuel,initial,scope,known)
