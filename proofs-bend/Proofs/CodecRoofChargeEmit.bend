import Base
import ./CodecRoofFusedShift.bend as Fused
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofEmitBounds.bend as BoundsProof
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroups.bend as OriginalProof
import ./CodecRoofGroupsLaws.bend as Original
import ./CodecRoofLayerObservation.bend as ObserveProof
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofTerminalMass.bend as TerminalProof
import ./CodecRoofTerminalMassLaws.bend as Terminal
import ./CodecRoofChargeEmitLaws.bend as Laws

def scale_list_bound(~scale: Nat -> Digits.Number -> Digits.Number,+ways: Nat,+limit: Nat,+bins: +List<Weights.Bin>,
  prior: Bounds.HolesAtMost(limit,bins)) -> Bounds.HolesAtMost(limit,Weights.scale_list(~scale,ways,bins)):
  match bins:
    case Nil{}: prior
    case Con{Weights.Bin{_,_,_},rest}:
      (here,later) = prior
      (here,scale_list_bound(~scale,ways,limit,rest,later))

def Laws.codec_roof_scale_holes_bounded(scale,ways,limit,bins,prior):
  match ways:
    case 1n: prior
    case 0n: scale_list_bound(~scale,0n,limit,bins,prior)
    case 2n+k: scale_list_bound(~scale,2n+k,limit,bins,prior)

def Laws.codec_roof_emit_charge_adds_observation(C,measure,merge_add,empty,context,depth,allowance,cap,shapes,border,cursor,column,ways,charge,bins,layer,fuel,fits,scope):
  match charge layer fits:
    case _ Merge.Layer{_,_,_} False{}: Unit{}
    case Groups.Charge{ceiling,+cost,+odd} _ True{}:
      +key = Merge.relaxed_step(cursor,column,ceiling)
      +remaining = Nat.sub(fuel,ways)
      %Fused.more(ways,Merge.layout_limited(depth,allowance),shapes,cap,border,key,bins,cost,odd,remaining,layer) :
        Observe.MoreDelta(~C,~measure,context,Laws.charged_amount(~C,~measure,context,cap,cursor,column,ways,charge,bins),layer,_)
      ObserveProof.shifted_delta(~C,~Weights.add,~measure,~merge_add,~empty,context,key,depth,allowance,
        Weights.shift(Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,odd,cap),layer,remaining,scope)

def Laws.codec_roof_emit_charge_terminal_total(mass,sum,plan,shapes,cap,border,before,column,ways,charge,bins,fuel,depth,wanted,odd,read,
  initial,table,fits,scope,read_fit,exact,admitted,known):
  match charge fits:
    case _ False{}: Unit{}
    case Groups.Charge{ceiling,+cost,+flip} True{}:
      +key = Merge.relaxed_step(before,column,ceiling)
      %Fused.final(ways,plan,shapes,cap,border,key,bins,cost,flip,Nat.sub(fuel,ways),table) :
        Terminal.NativeTotal(~mass,depth,read,Nat.add(initial,Laws.charge_amount(~mass,cap,border,before,column,ways,charge,bins,wanted,odd)),_)
      Terminal.codec_roof_terminal_bucket_total(~Digits.add,~mass,~sum,Upper.terminal(Merge.cursor(key),cap,border),wanted,odd,
        Weights.scale_bins(~Digits.scale_weight,ways,bins),cost,flip,cap,depth,read,initial,table,scope,read_fit,exact,admitted,known)

def Laws.codec_roof_bounded_terminal_charge_total(mass,sum,plan,shapes,cap,border,before,column,ways,charge,bins,fuel,limit,wanted,odd,read,
  initial,table,fits,read_fit,exact,prior,limit_ok,known):
  Groups.Charge{+ceiling,+cost,+flip} = charge
  +scaled = Weights.scale_bins(~Digits.scale_weight,ways,bins)
  +ready = Laws.codec_roof_scale_holes_bounded(~Digits.scale_weight,ways,limit,bins,prior)
  Laws.codec_roof_emit_charge_terminal_total(~mass,~sum,plan,shapes,cap,border,before,column,ways,Groups.Charge{ceiling,cost,flip},bins,
    fuel,Terminal.native_depth(cap),wanted,odd,read,initial,table,fits,TerminalProof.depth_scope(cap),read_fit,exact,
    Bounds.codec_roof_shift_emit_admitted(scaled,limit,cost,flip,cap,limit_ok,ready),known)

def fit_insert(hit: Bool,+limit: Nat,+old: Groups.Charge,+ways: Nat,+tail: +List<Groups.Counted>,+later: +List<Groups.Counted>,
  here: Laws.ChargeCost(limit,old),ready: Laws.ChargesFit(limit,tail),inserted: Laws.ChargesFit(limit,later)) ->
  Laws.ChargesFit(limit,Groups.count_step(hit,old,ways,tail,_ => later)):
  match hit:
    case True{}: (here,ready)
    case False{}: (here,inserted)

def fit_add(+limit: Nat,+charge: Groups.Charge,+entries: +List<Groups.Counted>,
  +small: Laws.ChargeCost(limit,charge),known: Laws.ChargesFit(limit,entries)) ->
  Laws.ChargesFit(limit,Groups.add_charge(entries,charge)):
  match entries:
    case Nil{}: (small,Unit{})
    case Con{Groups.Counted{+old,+ways},+rest}:
      (here,+later) = known
      fit_insert(Groups.charge_equal(charge,old),limit,old,ways,rest,Groups.add_charge(rest,charge),
        here,later,fit_add(limit,charge,rest,small,later))

def byte_cost(+limit: Nat,+byte: Upper.Byte,small: Original.Small(limit,byte)) -> Laws.ChargeCost(limit,Groups.charge(byte)):
  Upper.Byte{_,_,_} = byte
  small

def fit_charges(+limit: Nat,bytes: +List<Upper.Byte>,ready: Original.BytesFit(limit,bytes)) ->
  Laws.ChargesFit(limit,Groups.count_charges(bytes)):
  match bytes:
    case Nil{}: Unit{}
    case Con{+byte,+rest}:
      (small,later) = ready
      fit_add(limit,Groups.charge(byte),Groups.count_charges(rest),byte_cost(limit,byte,small),fit_charges(limit,rest,later))

def Laws.codec_roof_charged_options_bound_holes(limit,options,ready):
  match options:
    case Nil{}: Unit{}
    case Con{Groups.Choice{_,_,bytes},rest}:
      (here,tail) = ready
      (fit_charges(limit,bytes,here),Laws.codec_roof_charged_options_bound_holes(limit,rest,tail))
