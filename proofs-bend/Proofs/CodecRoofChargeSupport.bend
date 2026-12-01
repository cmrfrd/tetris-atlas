import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecArrayUpdate.bend as U
import ./CodecRoofLayer.bend as ReadyProof
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofScanSupport.bend as Scan
import ./CodecRoofScanSupportLaws.bend as Bound
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroupsLaws.bend as Original
import ./CodecRoofChargeEmit.bend as EmitProof
import ./CodecRoofChargeEmitLaws.bend as Emit
import ./CodecRoofChargeExpand.bend as ExpandProof
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeSupportLaws.bend as Laws

def emit_supported(fits: Bool,+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+ways: Nat,+charge: Groups.Charge,
  +bins: +List<Weights.Bin>,+limit: Nat,+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Emit.ChargeCost(7n,charge),prior: Bounds.HolesAtMost(limit,bins),valid: S.TargetSupport(Nat.add(limit,7n),target)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,target)):
  match fits pass charge:
    case False{} _ _: Scan.exhausted(~Bounds.HolesAtMost,~S.empty_histogram_check,Nat.add(limit,7n),target)
    case True{} Expand.Pass{depth,allowance,cap,shapes,border} Groups.Charge{ceiling,cost,odd}:
      S.codec_roof_emit_support(~Weights.add,target,depth,allowance,limit,shapes,cap,border,Merge.relaxed_step(before,column,ceiling),
        Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,Nat.sub(fuel,ways),scope,small,valid,
        Emit.codec_roof_scale_holes_bounded(~Digits.scale_weight,ways,limit,bins,prior),Scan.native_keep)

def charges_supported(+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+bins: +List<Weights.Bin>,charges: +List<Groups.Counted>,
  +limit: Nat,run: Merge.Metered,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Emit.ChargesFit(7n,charges),+prior: Bounds.HolesAtMost(limit,bins),checked: S.MeteredSupport(Nat.add(limit,7n),run)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.expand_charges(charges,Expand.step(pass),before,column,bins,run)):
  match charges run:
    case Nil{} _: checked
    case _ Merge.Full{_,_}: Unit{}
    case _ Merge.FuelOut{_}: Unit{}
    case Con{Groups.Counted{+charge,+ways},+rest} Merge.Running{+fuel,target}:
      (first,later) = small
      +fits = Nat.is_le(ways,fuel)
      Scan.target_then(~Bounds.HolesAtMost,~S.empty_histogram_check,
        aim => Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,aim),
        next => Merge.expand_charges(rest,Expand.step(pass),before,column,bins,next),
        Nat.add(limit,7n),target,checked,ReadyProof.snapshot(target),
        aim => good => emit_supported(fits,pass,before,column,ways,charge,bins,limit,fuel,aim,scope,first,prior,good),
        next => good => charges_supported(pass,before,column,bins,rest,limit,next,scope,later,prior,good))

def choice_supported(blocked: Bool,choice: Groups.ChargedChoice,+pass: Expand.Pass,+before: Upper.Cursor,
  +bins: +List<Weights.Bin>,+limit: Nat,+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Emit.OptionsFit(7n,[choice]),prior: Bounds.HolesAtMost(limit,bins),checked: S.TargetSupport(Nat.add(limit,7n),target)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.charged_choice(blocked,choice,Expand.step(pass),before,bins,fuel,target)):
  match blocked choice:
    case True{} Groups.ChargedChoice{_,+total,_}:
      Scan.skip_support(~Bounds.HolesAtMost,~S.empty_histogram_check,Nat.is_le(total,fuel),Nat.add(limit,7n),fuel,total,target,checked)
    case False{} Groups.ChargedChoice{column,_,charges}:
      (first,_) = small
      charges_supported(pass,before,column,bins,charges,limit,Merge.Running{fuel,target},scope,first,prior,checked)

def choices_supported(+pass: Expand.Pass,+before: Upper.Cursor,+bins: +List<Weights.Bin>,options: +List<Groups.ChargedChoice>,
  +limit: Nat,run: Merge.Metered,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  small: Emit.OptionsFit(7n,options),+prior: Bounds.HolesAtMost(limit,bins),checked: S.MeteredSupport(Nat.add(limit,7n),run)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.expand_charged(options,Expand.step(pass),before,bins,run)):
  match pass options run:
    case _ Nil{} _: checked
    case _ _ Merge.Full{_,_}: Unit{}
    case _ _ Merge.FuelOut{_}: Unit{}
    case Expand.Pass{_,_,_,_,_} Con{Groups.ChargedChoice{+column,+total,+charges},+rest} Merge.Running{+fuel,target}:
      (first,later) = small
      +choice : Groups.ChargedChoice = Groups.ChargedChoice{column,total,charges}
      +blocked = Expand.denied(pass,before,column)
      Scan.target_then(~Bounds.HolesAtMost,~S.empty_histogram_check,
        aim => Merge.charged_choice(blocked,choice,Expand.step(pass),before,bins,fuel,aim),
        next => Merge.expand_charged(rest,Expand.step(pass),before,bins,next),Nat.add(limit,7n),target,checked,ReadyProof.snapshot(target),
        aim => good => choice_supported(blocked,choice,pass,before,bins,limit,fuel,aim,scope,(first,Unit{}),prior,good),
        next => good => choices_supported(pass,before,bins,rest,limit,next,scope,later,prior,good))

def slot_supported(+pass: Expand.Pass,slot: Merge.Slot,+options: +List<Groups.ChargedChoice>,+limit: Nat,run: Merge.Metered,
  scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},small: Emit.OptionsFit(7n,options),
  prior: S.slot_support(limit,slot),checked: S.MeteredSupport(Nat.add(limit,7n),run)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.charged_slot(slot,options,Expand.step(pass),run)):
  match slot:
    case Merge.Open{}: checked
    case Merge.Used{key,bins,_}: choices_supported(pass,Merge.cursor(key),bins,options,limit,run,scope,small,prior,checked)

def walk_supported(+pass: Expand.Pass,+options: +List<Groups.ChargedChoice>,left: Nat,+at: U32,+limit: Nat,run: Merge.Metered,
  take: Array<Merge.Slot> & Merge.Slot,+scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},
  +small: Emit.OptionsFit(7n,options),prior: Scan.TakeSupport(limit,take),checked: S.MeteredSupport(Nat.add(limit,7n),run)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,options,Expand.step(pass),run,take)):
  match left run take:
    case _ Merge.Full{_,_} _: Unit{}
    case _ Merge.FuelOut{_} _: Unit{}
    case 0n Merge.Running{_,_} Tuple{_,+slot}:
      (_,bound) = prior
      slot_supported(pass,slot,options,limit,run,scope,small,bound,checked)
    case 1n++k Merge.Running{+fuel,target} Tuple{source,+slot}:
      (array_ok,slot_ok) = prior
      +next = U32.add(at,1)
      +step = Expand.step(pass)
      Scan.target_then(~Bounds.HolesAtMost,~S.empty_histogram_check,
        aim => Merge.charged_slot(slot,options,step,Merge.Running{fuel,aim}),
        after => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,k,next,options,step,after,Array.get(Merge.Slot,source,next)),
        Nat.add(limit,7n),target,checked,ReadyProof.snapshot(target),
        aim => good => slot_supported(pass,slot,options,limit,Merge.Running{fuel,aim},scope,small,slot_ok,good),
        after => good => Scan.take_then(~Bound.next_holes,~Bounds.HolesAtMost,~S.empty_histogram_check,limit,source,next,
          input => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,k,next,options,step,after,input),
          array_ok,U.snapshot(Merge.Slot,source),
          input => read_ok => walk_supported(pass,options,k,next,limit,after,input,scope,small,read_ok,good)))

def Laws.codec_roof_charged_scan_support(source,raw,depth,allowance,shapes,cap,border,limit,fuel,target,depth_ok,byte_bounds,prior,checked):
  match source:
    case Merge.Layer{_,_,Merge.NoneUsed{}}: checked
    case Merge.Layer{array,_,Merge.Covered{+first,last}}:
      +pass : Expand.Pass = Expand.Pass{depth,allowance,cap,shapes,border}
      +options = Groups.choices(~Groups.representative,raw)
      +charged = Groups.charged_choices(options)
      +small = Emit.codec_roof_charged_options_bound_holes(7n,options,Original.codec_roof_groups_bound_holes(~Groups.representative,raw,7n,byte_bounds))
      +at = U32.from_nat(first)
      +left = Nat.sub(last,first)
      Scan.take_then(~Bound.next_holes,~Bounds.HolesAtMost,~S.empty_histogram_check,limit,array,at,
        seen => Merge.traverse_by(~+List<Groups.ChargedChoice>,~Merge.charged_slot,left,at,charged,Expand.step(pass),Merge.Running{fuel,target},seen),
        prior,U.snapshot(Merge.Slot,array),
        seen => read_ok => walk_supported(pass,charged,left,at,limit,Merge.Running{fuel,target},seen,depth_ok,small,read_ok,checked))
