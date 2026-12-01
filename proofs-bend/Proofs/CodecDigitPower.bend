import Base
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecCapBound.bend as P
import ./CodecDigitPowerLaws.bend as Laws
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecFactorOrder.bend as Order
import ./CodecRoofBandDigits.bend as Normal
import ./CodecRoofDenseBudget.bend as BudgetProof
import ./CodecRoofDenseBudgetLaws.bend as Budget
import ./CodecWide.bend as W

def largest(+quota: Nat,limbs: Nat) -> Digits.Number:
  match limbs:
    case 0n: Digits.NumberZero{}
    case 1n++k: Digits.NumberDigit{1n+quota,largest(quota,k)}

def largest_valid(+quota: Nat,+limbs: Nat) -> Sub.Valid(2n+quota,limbs,largest(quota,limbs)):
  match limbs:
    case 0n: {==}
    case 1n++k:
      Sub.pack_valid(1n+quota,k,1n+quota,largest(quota,k),A.le_refl(quota),largest_valid(quota,k))

def largest_value(+quota: Nat,+limbs: Nat) ->
  {1n+Values.value(2n+quota,largest(quota,limbs)) == Nat.pow(2n+quota,limbs) : Nat}:
  match limbs:
    case 0n: {==}
    case 1n++k:
      +base : Nat = 2n+quota
      +high = Values.value(base,largest(quota,k))
      +shifted = Nat.mul(high,base)
      +limit = Nat.pow(base,k)
      +grown = Nat.mul(base,limit)
      Equal.trans(Nat,1n+Nat.add(shifted,1n+quota),Nat.add(shifted,base),grown,
        Equal.sym(Nat,Nat.add(shifted,base),1n+Nat.add(shifted,1n+quota),A.add_succ(shifted,1n+quota)),
        Equal.trans(Nat,Nat.add(shifted,base),Nat.mul(1n+high,base),grown,A.add_comm(shifted,base),
          Equal.trans(Nat,Nat.mul(1n+high,base),Nat.mul(limit,base),grown,
            Equal.cong(Nat,Nat,x => Nat.mul(x,base),1n+high,limit,largest_value(quota,k)),
            Order.mul_comm(limit,base))))

def fit_positive(+quota_tail: Nat,+limbs: Nat,+room: Nat,+number: Digits.Number,
  normal: Sub.Valid(2n+quota_tail,room,number),
  below: {Nat.is_le(1n+Values.value(2n+quota_tail,number),Nat.pow(2n+quota_tail,limbs)) == True{} : Bool}) ->
  Sub.Valid(2n+quota_tail,limbs,number):
  +base : Nat = 2n+quota_tail
  +limit = largest(quota_tail,limbs)
  +value = Values.value(base,number)
  +maximum = Values.value(base,limit)
  Budget.codec_digits_budget_by_value(1n+quota_tail,limbs,room,number,limit,
    Normal.extend_right(base,room,limbs,number,normal),largest_valid(quota_tail,limbs),
    A.le_right(1n+value,Nat.pow(base,limbs),1n+maximum,
      Equal.sym(Nat,1n+maximum,Nat.pow(base,limbs),largest_value(quota_tail,limbs)),below))


def Laws.codec_digits_fit_below_power(base,limbs,room,number,enough,normal,below):
  match base:
    case 0n: Empty.absurd(Sub.Valid(0n,limbs,number),A.false_true(enough))
    case 1n: Empty.absurd(Sub.Valid(1n,limbs,number),A.false_true(enough))
    case 2n+k: fit_positive(k,limbs,room,number,normal,below)

def one_more_pow(+bits: Nat) ->
  {Nat.is_le(1n+Nat.pow(2n,bits),Nat.pow(2n,1n+bits)) == True{} : Bool}:
  +n = Nat.pow(2n,bits)
  +tail = Nat.add(n,0n)
  +min = W.pow_exponent(0n,bits,2n,A.zero_le(bits),{==})
  A.le_left(Nat.add(n,1n),1n+n,Nat.add(n,tail),
    Equal.trans(Nat,Nat.add(n,1n),1n+tail,1n+n,A.add_succ(n,0n),Equal.cong(Nat,Nat,x => 1n+x,tail,n,A.add_zero(n))),
    A.add_left(n,1n,tail,A.le_right(1n,n,tail,Equal.sym(Nat,tail,n,A.add_zero(n)),min)))

def radix_room(+upper: Nat,+lower: Nat,+high_bits: Nat,+low_bits: Nat,
  high: {Nat.is_le(Nat.pow(2n,high_bits),1n+upper) == True{} : Bool},
  low: {Nat.is_le(Nat.pow(2n,low_bits),1n+lower) == True{} : Bool}) ->
  {Nat.is_le(Nat.pow(2n,Nat.add(high_bits,low_bits)),Digits.radix_at(upper,lower)) == True{} : Bool}:
  +a = Nat.pow(2n,high_bits)
  +b = Nat.pow(2n,low_bits)
  +value = Nat.pow(2n,Nat.add(high_bits,low_bits))
  A.le_left(Nat.mul(a,b),value,Digits.radix_at(upper,lower),
    Equal.sym(Nat,value,Nat.mul(a,b),P.power_add(high_bits,low_bits,2n)),
    P.product_le(a,b,1n+upper,1n+lower,high,low))

def fit(+bits: Nat,+limbs: Nat,+radix: Nat,+bits_per_limb: Nat,
  room: {Nat.is_le(Nat.pow(2n,bits_per_limb),radix) == True{} : Bool},
  width: {Nat.is_le(1n+bits,Nat.mul(limbs,bits_per_limb)) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.pow(2n,bits),Nat.pow(radix,limbs)) == True{} : Bool}:
  +have = Nat.pow(2n,1n+bits)
  +available = Nat.pow(2n,Nat.mul(limbs,bits_per_limb))
  +target = Nat.pow(radix,limbs)
  +lower = Nat.pow(Nat.pow(2n,bits_per_limb),limbs)
  A.le_trans(1n+Nat.pow(2n,bits),have,target,one_more_pow(bits),
    A.le_trans(have,available,target,W.pow_exponent(1n+bits,Nat.mul(limbs,bits_per_limb),2n,width,{==}),
      A.le_left(lower,available,target,P.power_twice(limbs,bits_per_limb,2n),
        W.pow_base(limbs,Nat.pow(2n,bits_per_limb),radix,room))))

def high_room() -> {Nat.is_le(Nat.pow(2n,13n),1n+Digits.upper_quota()) == True{} : Bool}:
  {==}

def low_room() -> {Nat.is_le(Nat.pow(2n,14n),1n+Digits.lower_quota()) == True{} : Bool}:
  {==}

def native_room() ->
  {Nat.is_le(Nat.pow(2n,Nat.add(13n,14n)),Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}:
  radix_room(Digits.upper_quota(),Digits.lower_quota(),13n,14n,high_room(),low_room())

def fit_native(+bits: Nat,enough: {Nat.is_le(1n+bits,Nat.mul(11n,Nat.add(13n,14n))) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.pow(2n,bits),Nat.pow(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n)) == True{} : Bool}:
  fit(bits,11n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Nat.add(13n,14n),native_room(),enough)

def Laws.codec_roof_native_leaf_power_limit():
  fit_native(291n,{==})

def native_positive() ->
  {Nat.is_le(2n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}:
  {==}

def bounded_value(+base: Nat,+limbs: Nat,+number: Digits.Number,+count: Nat,+cap: Nat,
  exact: {Values.value(base,number) == count : Nat},
  within: {Nat.is_le(count,cap) == True{} : Bool},
  limit: {Nat.is_le(1n+cap,Nat.pow(base,limbs)) == True{} : Bool}) ->
  {Nat.is_le(1n+Values.value(base,number),Nat.pow(base,limbs)) == True{} : Bool}:
  +value = Values.value(base,number)
  +big = Nat.pow(base,limbs)
  A.le_left(1n+count,1n+value,big,Equal.cong(Nat,Nat,n => 1n+n,count,value,Equal.sym(Nat,value,count,exact)),
    A.le_trans(1n+count,1n+cap,big,within,limit))

def Laws.codec_roof_native_leaf_digits_fit(room,number,count,normal,exact,within):
  (exact,Laws.codec_digits_fit_below_power(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,room,number,native_positive(),normal,
    bounded_value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,number,count,Nat.pow(2n,291n),
      exact,within,Laws.codec_roof_native_leaf_power_limit())))
