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
import ./CodecRoofAdvanceMassLaws.bend as Mass
import ./CodecRoofGroupMass.bend as Proof
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofSpanMassLaws.bend as Laws

def nothing_added(~observe: Merge.Layer -> Nat,+initial: Nat,-run: Merge.Metered,
  known: Group.RunningTotal(~observe,initial,run)) -> Group.RunningTotal(~observe,Nat.add(initial,0n),run):
  Proof.adjust(~observe,initial,Nat.add(initial,0n),run,Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)),known)

def count_slot(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~project: Upper.Cursor -> Merge.Key,~base: Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+pass: Laws.Pass,+slot: Merge.Slot,+initial: Nat, run: Merge.Metered,
  scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool}, known: Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),initial,run)) ->
  Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),Nat.add(initial,Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot)),
    Merge.from_slot(~(a => b => Weights.merge_with(~each,a,b,base)),~project,slot,Laws.options(pass),Laws.step(pass),run)):
  match pass slot:
    case _ Merge.Open{}: nothing_added(~Mass.layer_mass(~mass,wanted,holes,odd),initial,run,known)
    case Laws.Pass{+depth,+allowance,+cap,+shapes,+border,+options} Merge.Used{stored,bins,_}:
      Group.codec_roof_grouped_choice_mass(~each,~mass,~project,~base,~sum,wanted,holes,odd,depth,allowance,cap,shapes,border,
        Merge.cursor(stored),bins,options,initial,run,scope,known)

def with_source(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~project: Upper.Cursor -> Merge.Key,~base: Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+pass: Laws.Pass,+slot: Merge.Slot,+left: Nat,+next: U32,+fuel: Nat,+initial: Nat,
  -source: Array<Merge.Slot>,-table: Array<Merge.Slot>,+sizes: Merge.Sizes,+span: Merge.Span,
  scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool},
  known: {Mass.layer_mass(~mass,wanted,holes,odd,Merge.Layer{table,sizes,span}) == initial : Nat},
  source_copy: U.Snapshot(Merge.Slot,source),target_copy: U.Snapshot(Merge.Slot,table),
  resume: @seen: Array<Merge.Slot> & Merge.Slot -> @run: Merge.Metered ->
    Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),Nat.add(initial,Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot)),run) ->
    Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),
      Nat.add(Nat.add(initial,Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot)),Laws.amount_walk(~mass,~project,wanted,holes,odd,pass,left,next,seen)),
      Merge.traverse(~(a => b => Weights.merge_with(~each,a,b,base)),~project,left,next,Laws.options(pass),Laws.step(pass),run,seen))) ->
  Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),
    Nat.add(initial,Nat.add(Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot),Laws.amount_walk(~mass,~project,wanted,holes,odd,pass,left,next,Array.get(Merge.Slot,source,next)))),
    Merge.traverse(~(a => b => Weights.merge_with(~each,a,b,base)),~project,left,next,Laws.options(pass),Laws.step(pass),
      Merge.from_slot(~(a => b => Weights.merge_with(~each,a,b,base)),~project,slot,Laws.options(pass),Laws.step(pass),
        Merge.Running{fuel,Merge.More{Merge.Layer{table,sizes,span}}}),Array.get(Merge.Slot,source,next))):
  (+tree,rebuild) = source_copy
  %rebuild : Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),
    Nat.add(initial,Nat.add(Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot),Laws.amount_walk(~mass,~project,wanted,holes,odd,pass,left,next,Array.get(Merge.Slot,_,next)))),
    Merge.traverse(~(a => b => Weights.merge_with(~each,a,b,base)),~project,left,next,Laws.options(pass),Laws.step(pass),
      Merge.from_slot(~(a => b => Weights.merge_with(~each,a,b,base)),~project,slot,Laws.options(pass),Laws.step(pass),
        Merge.Running{fuel,Merge.More{Merge.Layer{table,sizes,span}}}),Array.get(Merge.Slot,_,next)))
  +head = Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot)
  +tail = Laws.amount_walk(~mass,~project,wanted,holes,odd,pass,left,next,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next))
  Proof.then_layer(~Mass.layer_mass(~mass,wanted,holes,odd),initial,head,tail,table,sizes,span,
    start => Merge.from_slot(~(a => b => Weights.merge_with(~each,a,b,base)),~project,slot,Laws.options(pass),Laws.step(pass),
      Merge.Running{fuel,Merge.More{start}}),
    run => Merge.traverse(~(a => b => Weights.merge_with(~each,a,b,base)),~project,left,next,Laws.options(pass),Laws.step(pass),run,Array.get(Merge.Slot,U.build(Merge.Slot,tree),next)),
    known,target_copy,
    start => good => count_slot(~each,~mass,~project,~base,~sum,wanted,holes,odd,pass,slot,initial,Merge.Running{fuel,Merge.More{start}},scope,good),
    later => good => resume(Array.get(Merge.Slot,U.build(Merge.Slot,tree),next),later,good))

def count_walk(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~project: Upper.Cursor -> Merge.Key,~base: Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+pass: Laws.Pass,+left: Nat,+at: U32,+initial: Nat,run: Merge.Metered,take: Array<Merge.Slot> & Merge.Slot,
  +scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool}, known: Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),initial,run)) ->
  Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),Nat.add(initial,Laws.amount_walk(~mass,~project,wanted,holes,odd,pass,left,at,take)),
    Merge.traverse(~(a => b => Weights.merge_with(~each,a,b,base)),~project,left,at,Laws.options(pass),Laws.step(pass),run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case _ Merge.Running{_,Merge.Last{_}} _: Empty.absurd(
      Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),Nat.add(initial,Laws.amount_walk(~mass,~project,wanted,holes,odd,pass,left,at,take)),
        Merge.traverse(~(a => b => Weights.merge_with(~each,a,b,base)),~project,left,at,Laws.options(pass),Laws.step(pass),run,take)),known)
    case 0n Merge.Running{_,Merge.More{_}} Tuple{_,+slot}:
      count_slot(~each,~mass,~project,~base,~sum,wanted,holes,odd,pass,slot,initial,run,scope,known)
    case 1n++k Merge.Running{+fuel,Merge.More{Merge.Layer{table,+sizes,+span}}} Tuple{source,+slot}:
      +next = U32.add(at,1)
      +head = Laws.amount_slot(~mass,~project,wanted,holes,odd,pass,slot)
      with_source(~each,~mass,~project,~base,~sum,wanted,holes,odd,pass,slot,k,next,fuel,initial,
        source,table,sizes,span,scope,known,U.snapshot(Merge.Slot,source),U.snapshot(Merge.Slot,table),
        seen => later => good => count_walk(~each,~mass,~project,~base,~sum,wanted,holes,odd,pass,k,next,Nat.add(initial,head),later,seen,scope,good))

def count_span(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,~mass: Digits.Number -> Nat,
  ~project: Upper.Cursor -> Merge.Key,~base: Nat,
  ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat},
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+pass: Laws.Pass,span: Merge.Span,array: Array<Merge.Slot>,+initial: Nat,run: Merge.Metered,
  scope: {Nat.is_le(Laws.depth(pass),31n) == True{} : Bool}, known: Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),initial,run)) ->
  Group.RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),Nat.add(initial,Laws.amount_span(~mass,~project,wanted,holes,odd,pass,span,array)),
    Merge.scan_span(~(a => b => Weights.merge_with(~each,a,b,base)),~project,span,Laws.options(pass),Laws.step(pass),array,run)):
  match span:
    case Merge.NoneUsed{}: nothing_added(~Mass.layer_mass(~mass,wanted,holes,odd),initial,run,known)
    case Merge.Covered{+first,last}:
      +at = U32.from_nat(first)
      count_walk(~each,~mass,~project,~base,~sum,wanted,holes,odd,pass,Nat.sub(last,first),at,initial,run,Array.get(Merge.Slot,array,at),scope,known)



def Laws.codec_roof_grouped_scan_mass(each,mass,project,base,sum,wanted,holes,odd,depth,allowance,cap,shapes,border,raw,source,target,fuel,initial,scope,known):
  Merge.Layer{table,_,bounds} = source
  +pass : Laws.Pass = Laws.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)}
  count_span(~each,~mass,~project,~base,~sum,wanted,holes,odd,pass,bounds,table,initial,
    Merge.Running{fuel,Merge.More{target}},scope,known)
