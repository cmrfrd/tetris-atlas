import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecArrayUpdate.bend as U
import ./CodecRoofLayer.bend as ReadyProof
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofScanSupport.bend as Scan
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeExpand.bend as ExpandProof

def Charges(~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,counts: +List<Groups.Counted>) -> Data:
  match counts:
    case Nil{}: Unit
    case Con{Groups.Counted{charge,ways},rest}: Sigma<&2,&2,allowed(ways,charge),_ => Charges(~allowed,rest)>

def Options(~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,options: +List<Groups.ChargedChoice>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{Groups.ChargedChoice{_,_,charges},rest}: Sigma<&2,&2,Charges(~allowed,charges),_ => Options(~allowed,rest)>

def EmitChecked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data) -> Type:
  @fits: Bool -> @+pass: Expand.Pass -> @+before: Upper.Cursor -> @+column: U32 -> @+ways: Nat -> @+charge: Groups.Charge ->
  @+bins: +List<Weights.Bin> -> @+limit: Nat -> @+fuel: Nat -> @target: Merge.Target ->
  {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool} -> @+witness: Witness(limit) -> allowed(ways,charge) -> P(limit,bins) -> S.TargetChecked(~P,~Q,after(limit),target) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,target))

def charges_checked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,~emit: EmitChecked(~P,~Q,~after,~Witness,~allowed),
  +pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,charges: +List<Groups.Counted>,
  +limit: Nat,+valid: Witness(limit),run: Merge.Metered,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Charges(~allowed,charges),+prior: P(limit,bins),checked: S.MeteredChecked(~P,~Q,after(limit),run)) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.expand_charges(charges,Expand.step(pass),before,column,bins,run)):
  match charges run:
    case Nil{} _: checked
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case Con{Groups.Counted{+charge,+ways},+rest} Merge.Running{+fuel,target}:
      (first,later) = small
      +fits = Nat.is_le(ways,fuel)
      Scan.target_then(~P,~Q,
        aim => Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,aim),
        next => Merge.expand_charges(rest,Expand.step(pass),before,column,bins,next),
        after(limit),target,checked,ReadyProof.snapshot(target),
        aim => good => emit(fits,pass,before,column,ways,charge,bins,limit,fuel,aim,scope,valid,first,prior,good),
        next => good => charges_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,before,column,bins,rest,limit,valid,next,scope,later,prior,good))

def choice_checked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,~emit: EmitChecked(~P,~Q,~after,~Witness,~allowed),
  blocked: Bool,choice: Groups.ChargedChoice,+pass: Expand.Pass,+before: Upper.Cursor,
  +bins: +List<Weights.Bin>,+limit: Nat,+valid: Witness(limit),+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Options(~allowed,[choice]),prior: P(limit,bins),checked: S.TargetChecked(~P,~Q,after(limit),target)) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.charged_choice(blocked,choice,Expand.step(pass),before,bins,fuel,target)):
  match blocked choice:
    case True{} Groups.ChargedChoice{_,+total,_}:
      Scan.skip_support(~P,~Q,Nat.is_le(total,fuel),after(limit),fuel,total,target,checked)
    case False{} Groups.ChargedChoice{column,_,charges}:
      (first,_) = small
      charges_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,before,column,bins,charges,limit,valid,Merge.Running{fuel,target},scope,first,prior,checked)

def choices_checked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,~emit: EmitChecked(~P,~Q,~after,~Witness,~allowed),
  +pass: Expand.Pass,+before: Upper.Cursor,+bins: +List<Weights.Bin>,options: +List<Groups.ChargedChoice>,
  +limit: Nat,+valid: Witness(limit),run: Merge.Metered,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Options(~allowed,options),+prior: P(limit,bins),checked: S.MeteredChecked(~P,~Q,after(limit),run)) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.expand_charged(options,Expand.step(pass),before,bins,run)):
  match pass options run:
    case _ Nil{} _: checked
    case _ _ Merge.Full{_,_}: Unit{}
    case _ _ Merge.FuelOut{_}: Unit{}
    case Expand.Pass{_,_,_,_,_} Con{Groups.ChargedChoice{+column,+total,+charges},+rest} Merge.Running{+fuel,target}:
      (first,later) = small
      +choice : Groups.ChargedChoice = Groups.ChargedChoice{column,total,charges}
      +blocked = Expand.denied(pass,before,column)
      Scan.target_then(~P,~Q,
        aim => Merge.charged_choice(blocked,choice,Expand.step(pass),before,bins,fuel,aim),
        next => Merge.expand_charged(rest,Expand.step(pass),before,bins,next),after(limit),target,checked,ReadyProof.snapshot(target),
        aim => good => choice_checked(~P,~Q,~after,~Witness,~allowed,~emit,blocked,choice,pass,before,bins,limit,valid,fuel,aim,scope,(first,Unit{}),prior,good),
        next => good => choices_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,before,bins,rest,limit,valid,next,scope,later,prior,good))

def slot_checked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,~emit: EmitChecked(~P,~Q,~after,~Witness,~allowed),
  +pass: Expand.Pass,slot: Merge.Slot,+options: +List<Groups.ChargedChoice>,+limit: Nat,+valid: Witness(limit),run: Merge.Metered,
  scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},small: Options(~allowed,options),
  prior: S.slot_checked(~P,limit,slot),checked: S.MeteredChecked(~P,~Q,after(limit),run)) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.charged_slot(slot,options,Expand.step(pass),run)):
  match slot:
    case Merge.Open{}: checked
    case Merge.Used{key,bins,_}: choices_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,Merge.cursor(key),bins,options,limit,valid,run,scope,small,prior,checked)

def walk_checked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,~emit: EmitChecked(~P,~Q,~after,~Witness,~allowed),
  +pass: Expand.Pass,+options: +List<Groups.ChargedChoice>,left: Nat,+at: U32,+limit: Nat,+valid: Witness(limit),run: Merge.Metered,
  take: Array<Merge.Slot> & Merge.Slot,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  +small: Options(~allowed,options),prior: Scan.TakeChecked(~P,limit,take),checked: S.MeteredChecked(~P,~Q,after(limit),run)) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,options,Expand.step(pass),run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case 0n Merge.Running{_,_} Tuple{_,+slot}:
      (_,bound) = prior
      slot_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,slot,options,limit,valid,run,scope,small,bound,checked)
    case 1n++k Merge.Running{+fuel,target} Tuple{source,+slot}:
      (array_ok,slot_ok) = prior
      +next = U32.add(at,1)
      +step = Expand.step(pass)
      Scan.target_then(~P,~Q,
        aim => Merge.charged_slot(slot,options,step,Merge.Running{fuel,aim}),
        next_run => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,k,next,options,step,next_run,Array.get(Merge.Slot,source,next)),
        after(limit),target,checked,ReadyProof.snapshot(target),
        aim => good => slot_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,slot,options,limit,valid,Merge.Running{fuel,aim},scope,small,slot_ok,good),
        next_run => good => Scan.take_then(~after,~P,~Q,limit,source,next,
          input => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,k,next,options,step,next_run,input),
          array_ok,U.snapshot(Merge.Slot,source),
          input => read_ok => walk_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,options,k,next,limit,valid,next_run,input,scope,small,read_ok,good)))

def scan_checked(~P: S.BinCheck(),~Q: S.HistogramCheck(),~after: Nat -> Nat,~Witness: @+limit: Nat -> Data,
  ~allowed: @+ways: Nat -> @+charge: Groups.Charge -> Data,~emit: EmitChecked(~P,~Q,~after,~Witness,~allowed),
  source: Merge.Layer,+raw: +List<Upper.Byte>,+depth: Nat,+allowance: Nat,+shapes: +List<Game.Shape>,
  +cap: Nat,+border: Frontier.Border,+limit: Nat,+valid: Witness(limit),+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  small: Options(~allowed,Groups.charged_choices(Groups.choices(~Groups.representative,raw))),
  prior: S.LayerChecked(~P,limit,source),checked: S.TargetChecked(~P,~Q,after(limit),target)) ->
  S.MeteredChecked(~P,~Q,after(limit),Merge.scan_charged(Merge.layout_limited(depth,allowance),raw,shapes,cap,border,source,fuel,target)):
  match source:
    case Merge.Layer{_,_,Merge.NoneUsed{}}: checked
    case Merge.Layer{array,_,Merge.Covered{+first,last}}:
      +pass : Expand.Pass = Expand.Pass{depth,allowance,cap,shapes,border}
      +charged = Groups.charged_choices(Groups.choices(~Groups.representative,raw))
      +at = U32.from_nat(first)
      +left = Nat.sub(last,first)
      Scan.take_then(~after,~P,~Q,limit,array,at,
        seen => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,charged,Expand.step(pass),Merge.Running{fuel,target},seen),
        prior,U.snapshot(Merge.Slot,array),
        seen => read_ok => walk_checked(~P,~Q,~after,~Witness,~allowed,~emit,pass,charged,left,at,limit,valid,Merge.Running{fuel,target},seen,scope,small,read_ok,checked))
