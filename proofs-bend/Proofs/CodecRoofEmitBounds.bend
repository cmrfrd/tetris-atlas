import Base
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecPacked.bend as Pack
import ../Tetris/CodecDigits.bend as Digits
import ./CodecRoofEmit.bend as Proof
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecFactorOrder.bend as Order
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecWide.bend as Wide
import ./CodecPacked.bend as Packed
import ./Arithmetic.bend as A
import ./Equality.bend as Logic
import ./Bits.bend as Bits

import ./CodecRoofEmitBoundsLaws.bend as Laws

def twice(+n: Nat) -> {Nat.mul(2n,1n+n) == 2n+Nat.mul(n,2n) : Nat}:
  Equal.trans(Nat,Nat.mul(2n,1n+n),Nat.mul(1n+n,2n),2n+Nat.mul(n,2n),
    Order.mul_comm(2n,1n+n),{==})

def extent_limit(+cap: Nat) -> {Nat.is_le(Upper.spectrum_slots(cap),142n) == True{} : Bool}:
  Wide.mul_fixed(2n,1n+Nat.min(70n,cap),71n,A.min_le_l(70n,cap))

def Laws.codec_roof_histogram_allocation(cap):
  +slots = Upper.spectrum_slots(cap)
  Addr.codec_histogram_small_allocation(slots,A.le_trans(1n+slots,143n,202n,extent_limit(cap),{==}))

def shifted_bin_fits(+holes: Nat,+cap: Nat,
  geometric: {Nat.is_le(holes,70n) == True{} : Bool}, capped: {Nat.is_le(holes,cap) == True{} : Bool}) ->
  {Nat.is_le(2n+Nat.mul(holes,2n),Bits.word_range(Pack.slot_depth(Upper.spectrum_slots(cap)))) == True{} : Bool}:
  +limit = Nat.min(70n,cap)
  +mass = Nat.mul(holes,2n)
  +maximum = Nat.mul(limit,2n)
  +slots = Upper.spectrum_slots(cap)
  +depth = Pack.slot_depth(slots)
  +width = Bits.word_range(depth)
  +paired = Packed.mul_right(holes,limit,2n,A.min_lower(holes,70n,cap,geometric,capped))
  +bucket_fit = A.le_right(2n+mass,2n+maximum,slots,Equal.sym(Nat,slots,2n+maximum,twice(limit)),paired)
  A.le_trans(2n+mass,slots,width,bucket_fit,Logic.and_right(Nat.is_le(depth,8n),Nat.is_le(slots,width),Laws.codec_roof_histogram_allocation(cap)))

def admissible_head(fits: Bool,+cap: Nat,+new: Nat,+flip: Bool,+even: Digits.Number,+odd: Digits.Number,+tail: +List<Weights.Bin>,
  test: {Nat.is_le(new,cap) == fits : Bool},
  bounded: {Nat.is_le(new,70n) == True{} : Bool},
  rest: Emit.Admitted(Pack.slot_depth(Upper.spectrum_slots(cap)),tail)) ->
  Emit.Admitted(Pack.slot_depth(Upper.spectrum_slots(cap)),Weights.prepend_if(fits,Weights.shift_one(flip,new,even,odd),tail)):
  match fits flip:
    case False{} _: rest
    case True{} False{}: (shifted_bin_fits(new,cap,bounded,test),rest)
    case True{} True{}: (shifted_bin_fits(new,cap,bounded,test),rest)

def Laws.codec_roof_shift_emit_admitted(bins,limit,extra,flip,cap,geometric,prior):
  match bins:
    case Nil{}: Unit{}
    case Con{Weights.Bin{+holes,+even,+odd},+rest}:
      (small,remainder) = prior
      +new = Nat.add(holes,extra)
      admissible_head(Nat.is_le(new,cap),cap,new,flip,even,odd,Weights.shift(rest,extra,flip,cap),{==},
        A.le_trans(new,Nat.add(limit,extra),70n,A.add_right(holes,limit,extra,small),geometric),
        Laws.codec_roof_shift_emit_admitted(rest,limit,extra,flip,cap,geometric,remainder))

def bounded_shift_head(fits: Bool,flip: Bool,+new: Nat,+limit: Nat,+even: Digits.Number,+odd: Digits.Number,+tail: +List<Weights.Bin>,
  head: {Nat.is_le(new,limit) == True{} : Bool},rest: Laws.HolesAtMost(limit,tail)) ->
  Laws.HolesAtMost(limit,Weights.prepend_if(fits,Weights.shift_one(flip,new,even,odd),tail)):
  match fits flip:
    case False{} _: rest
    case True{} False{}: (head,rest)
    case True{} True{}: (head,rest)

def Laws.codec_roof_shift_holes_bounded(bins,limit,extra,flip,cap,prior):
  match bins:
    case Nil{}: Unit{}
    case Con{Weights.Bin{+holes,+even,+odd},+rest}:
      (small,tail) = prior
      +new = Nat.add(holes,extra)
      bounded_shift_head(Nat.is_le(new,cap),flip,new,Nat.add(limit,extra),even,odd,Weights.shift(rest,extra,flip,cap),
        A.add_right(holes,limit,extra,small),Laws.codec_roof_shift_holes_bounded(rest,limit,extra,flip,cap,tail))

def bounded_merge_head(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,order: Cmp,+limit: Nat,+base: Nat,+a: Nat,+b: Nat,
  +even: Digits.Number,+odd: Digits.Number,+other_even: Digits.Number,+other_odd: Digits.Number,
  +less: +List<Weights.Bin>,+both: +List<Weights.Bin>,+greater: +List<Weights.Bin>,
  a_ok: {Nat.is_le(a,limit) == True{} : Bool}, b_ok: {Nat.is_le(b,limit) == True{} : Bool},
  less_ok: Laws.HolesAtMost(limit,less), both_ok: Laws.HolesAtMost(limit,both), greater_ok: Laws.HolesAtMost(limit,greater)) ->
  Laws.HolesAtMost(limit,Weights.merge_head_with(~each,order,base,a,Weights.Bin{a,even,odd},Weights.Bin{b,other_even,other_odd},
    _ => less,_ => both,_ => greater)):
  match order:
    case LT{}: (a_ok,less_ok)
    case EQ{}: (a_ok,both_ok)
    case GT{}: (b_ok,greater_ok)

def merge_bound(~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number,+left: +List<Weights.Bin>,+right: +List<Weights.Bin>,+limit: Nat,+base: Nat,
  +left_ok: Laws.HolesAtMost(limit,left), +right_ok: Laws.HolesAtMost(limit,right)) ->
  Laws.HolesAtMost(limit,Weights.merge_with(~each,left,right,base)):
  match left right:
    case Nil{} Nil{}: Unit{}
    case Nil{} Con{_,_}: right_ok
    case Con{_,_} Nil{}: left_ok
    case Con{Weights.Bin{+a,+even,+odd},+rest} Con{Weights.Bin{+b,+other_even,+other_odd},+tail}:
      (+a_ok,+left_tail) = left_ok
      (+b_ok,+right_tail) = right_ok
      bounded_merge_head(~each,Nat.cmp(a,b),limit,base,a,b,even,odd,other_even,other_odd,
        Weights.merge_with(~each,rest,right,base),Weights.merge_with(~each,rest,tail,base),Weights.merge_with(~each,left,tail,base),
        a_ok,b_ok,merge_bound(~each,rest,right,limit,base,left_tail,right_ok),
        merge_bound(~each,rest,tail,limit,base,left_tail,right_tail),merge_bound(~each,left,tail,limit,base,left_ok,right_tail))

def Laws.codec_roof_merge_holes_bounded(left,right,limit,base,left_ok,right_ok):
  merge_bound(~Digits.add_at, left, right, limit, base, left_ok, right_ok)

def Laws.codec_roof_native_merge_holes_bounded(left,right,limit,left_ok,right_ok):
  merge_bound(~Weights.native_add, left, right, limit, 0n, left_ok, right_ok)
