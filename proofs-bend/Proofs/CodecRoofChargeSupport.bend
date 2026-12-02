import Base
import ./CodecRoofFusedTransport.bend as Transport
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofLayerSupportLaws.bend as S
import ./CodecRoofScanSupport.bend as Scan
import ./CodecRoofScanSupportLaws.bend as Bound
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroupsLaws.bend as Original
import ./CodecRoofChargeEmit.bend as EmitProof
import ./CodecRoofChargeEmitLaws.bend as Emit
import ./CodecRoofChargeExpand.bend as ExpandProof
import ./CodecRoofChargeExpandLaws.bend as Expand
import ./CodecRoofChargeScanCheck.bend as Check
import ./CodecRoofChargeSupportLaws.bend as Laws

def emit_supported(fits: Bool,+pass: Expand.Pass,+before: Upper.Cursor,+column: U32,+ways: Nat,+charge: Groups.Charge,
  +bins: +List<Weights.Bin>,+limit: Nat,+fuel: Nat,target: Merge.Target,scope: {Nat.is_le(Expand.depth(pass),31n) == True{} : Bool},+_valid: Unit,
  small: Emit.ChargeCost(7n,charge),prior: Bounds.HolesAtMost(limit,bins),valid: S.TargetSupport(Nat.add(limit,7n),target)) ->
  S.MeteredSupport(Nat.add(limit,7n),Merge.emit_charge(fits,ways,charge,Expand.step(pass),before,column,bins,fuel,target)):
  match fits pass charge:
    case False{} _ _: Scan.exhausted(~Bounds.HolesAtMost,~S.empty_histogram_check,Nat.add(limit,7n),target)
    case True{} Expand.Pass{+depth,+allowance,+cap,+shapes,+border} Groups.Charge{ceiling,+cost,+odd}:
      +key = Merge.relaxed_step(before,column,ceiling)
      +remaining = Nat.sub(fuel,ways)
      +next_limit = Nat.add(limit,7n)
      Transport.check(~(+n => aim => S.TargetSupport(n,aim)),~(+n => run => S.MeteredSupport(n,run)),next_limit,
        ways,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},key,bins,cost,odd,remaining,target,valid,
        aim => ready => S.codec_roof_emit_support(~Weights.add,aim,depth,allowance,limit,shapes,cap,border,key,
          Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,remaining,scope,small,ready,
          Emit.codec_roof_scale_holes_bounded(~Digits.scale_weight,ways,limit,bins,prior),Scan.native_keep))

def cost_fits(+_ways: Nat,+charge: Groups.Charge) -> Data:
  Emit.ChargeCost(7n,charge)

def use_costs(counts: +List<Groups.Counted>,fit: Emit.ChargesFit(7n,counts)) -> Check.Charges(~cost_fits,counts):
  match counts:
    case Nil{}: fit
    case Con{Groups.Counted{_,_},+rest}:
      (now,later) = fit
      (now,use_costs(rest,later))

def use_options(options: +List<Groups.ChargedChoice>,fit: Emit.OptionsFit(7n,options)) -> Check.Options(~cost_fits,options):
  match options:
    case Nil{}: fit
    case Con{Groups.ChargedChoice{_,_,+counts},+rest}:
      (now,later) = fit
      (use_costs(counts,now),use_options(rest,later))

def Laws.codec_roof_charged_scan_support(source,raw,depth,allowance,shapes,cap,border,limit,fuel,target,depth_ok,byte_bounds,prior,checked):
  +options = Groups.choices(~Groups.representative,raw)
  +charged = Groups.charged_choices(options)
  +small = Emit.codec_roof_charged_options_bound_holes(7n,options,Original.codec_roof_groups_bound_holes(~Groups.representative,raw,7n,byte_bounds))
  Check.scan_checked(~Bounds.HolesAtMost,~S.empty_histogram_check,~Bound.next_holes,~Bound.no_witness,~cost_fits,~emit_supported,
    source,raw,depth,allowance,shapes,cap,border,limit,Unit{},fuel,target,depth_ok,use_options(charged,small),prior,checked)
