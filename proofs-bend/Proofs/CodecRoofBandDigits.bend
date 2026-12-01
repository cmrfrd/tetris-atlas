import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecDigitAddition.bend as Add
import ./CodecDigits.bend as ValueProof
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitScale.bend as ScaleProof
import ./CodecDigitScaleLaws.bend as Scale
import ./CodecDigitSubtract.bend as Sub
import ./CodecRoofBandDigitsLaws.bend as Laws
import ./CodecWide.bend as Wide

def quota(+lower: Nat,+upper: Nat) -> Nat:
  Nat.add(lower,Nat.mul(upper,1n+lower))

def enough(+lower: Nat,+upper: Nat,room: {Nat.is_le(2048n,Digits.radix_at(upper,lower)) == True{} : Bool}) ->
  {Nat.is_le(1n,quota(lower,upper)) == True{} : Bool}:
  A.le_trans(1n,2047n,quota(lower,upper),{==},room)

def extend_right(+base: Nat,+a: Nat,+b: Nat,+number: Digits.Number,ready: Sub.Valid(base,a,number)) ->
  Sub.Valid(base,Nat.add(a,b),number):
  %A.add_comm(b,a) : Sub.Valid(base,_,number)
  Add.extend_by(b,base,a,number,ready)

def add(+q: Nat,+left: Digits.Number,+right: Digits.Number,ok: {Nat.is_le(1n,q) == True{} : Bool},
  left_ok: Laws.Normal(1n+q,left),right_ok: Laws.Normal(1n+q,right)) ->
  Laws.Normal(1n+q,Digits.add_at(1n+q,left,right)):
  (+a,v) = left_ok
  (+b,w) = right_ok
  +common = Nat.add(a,b)
  (1n+common,Add.add_valid(q,common,left,right,ok,extend_right(1n+q,a,b,left,v),Add.extend_by(a,1n+q,b,right,w)))

def native_call(+left: Digits.Number,+right: Digits.Number) ->
  {Digits.add(left,right) == Digits.add_factored(Digits.upper_quota(),Digits.lower_quota(),left,right) : Digits.Number}:
  {==}

def merge_call(+tag: Nat,+left: Digits.Number,+right: Digits.Number) ->
  {Weights.native_add(tag,left,right) == Digits.add(left,right) : Digits.Number}:
  {==}

def factored_call(+upper: Nat,+lower: Nat,+left: Digits.Number,+right: Digits.Number) ->
  {Digits.add_factored(upper,lower,left,right) == Digits.add_at(Digits.radix_at(upper,lower),left,right) : Digits.Number}:
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: {==}
    case Digits.NumberZero{} Digits.NumberDigit{_,_}: {==}
    case Digits.NumberDigit{_,_} Digits.NumberZero{}: {==}
    case Digits.NumberDigit{_,_} Digits.NumberDigit{_,_}: {==}

def factored_value(+upper: Nat,+lower: Nat,+left: Digits.Number,+right: Digits.Number) ->
  {Values.value(Digits.radix_at(upper,lower),Digits.add_factored(upper,lower,left,right)) ==
    Nat.add(Values.value(Digits.radix_at(upper,lower),left),Values.value(Digits.radix_at(upper,lower),right)) : Nat}:
  %Equal.sym(Digits.Number,Digits.add_factored(upper,lower,left,right),Digits.add_at(Digits.radix_at(upper,lower),left,right),
    factored_call(upper,lower,left,right)) : {Values.value(Digits.radix_at(upper,lower),_) ==
      Nat.add(Values.value(Digits.radix_at(upper,lower),left),Values.value(Digits.radix_at(upper,lower),right)) : Nat}
  Values.codec_digits_add_exact(quota(lower,upper),left,right)

def Laws.codec_roof_native_add_value(left,right):
  %Equal.sym(Digits.Number,Digits.add(left,right),Digits.add_factored(Digits.upper_quota(),Digits.lower_quota(),left,right),
    native_call(left,right)) : {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_) == Nat.add(Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),left),Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),right)) : Nat}
  factored_value(Digits.upper_quota(),Digits.lower_quota(),left,right)

def Laws.codec_roof_native_merge_add_value(tag,left,right):
  %Equal.sym(Digits.Number,Weights.native_add(tag,left,right),Digits.add(left,right),merge_call(tag,left,right)) :
    {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_) == Nat.add(Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),left),Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),right)) : Nat}
  Laws.codec_roof_native_add_value(left,right)

def factored_closed(+upper: Nat,+lower: Nat,+left: Digits.Number,+right: Digits.Number,
  +room: {Nat.is_le(2048n,Digits.radix_at(upper,lower)) == True{} : Bool},
  a: Laws.Normal(Digits.radix_at(upper,lower),left),b: Laws.Normal(Digits.radix_at(upper,lower),right)) ->
  Laws.Normal(Digits.radix_at(upper,lower),Digits.add_factored(upper,lower,left,right)):
  %Equal.sym(Digits.Number,Digits.add_factored(upper,lower,left,right),Digits.add_at(Digits.radix_at(upper,lower),left,right),
    factored_call(upper,lower,left,right)) : Laws.Normal(Digits.radix_at(upper,lower),_)
  add(quota(lower,upper),left,right,enough(lower,upper,room),a,b)

def Laws.codec_roof_native_add_normal(left,right,a,b):
  %Equal.sym(Digits.Number,Digits.add(left,right),Digits.add_factored(Digits.upper_quota(),Digits.lower_quota(),left,right),
    native_call(left,right)) : Laws.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_)
  factored_closed(Digits.upper_quota(),Digits.lower_quota(),left,right,{==},a,b)

def Laws.codec_roof_native_merge_add_normal(tag,left,right,a,b):
  %Equal.sym(Digits.Number,Weights.native_add(tag,left,right),Digits.add(left,right),merge_call(tag,left,right)) :
    Laws.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_)
  Laws.codec_roof_native_add_normal(left,right,a,b)

def scale(+lower: Nat,+upper: Nat,+factor: Nat,+value: Digits.Number,
  fits: {Nat.is_le(factor,Digits.radix_at(upper,lower)) == True{} : Bool},
  ready: Laws.Normal(Digits.radix_at(upper,lower),value)) ->
  Laws.Normal(Digits.radix_at(upper,lower),Digits.scale_weight_at(lower,upper,factor,value)):
  (+fuel,digits) = ready
  (1n+fuel,Scale.codec_digits_scale_weight_canonical(lower,upper,fuel,factor,value,fits,digits))

def mul_at_least_left(n: Nat,+tail: Nat) -> {Nat.is_le(n,Nat.mul(n,1n+tail)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n++k:
      +rest = Nat.mul(k,1n+tail)
      A.le_trans(k,rest,Nat.add(tail,rest),mul_at_least_left(k,tail),Wide.le_right_term(tail,rest))

def quotient_le(parts: Nat & Nat,+factor: Nat,+cut: Nat,same: {Wide.collapse(1n+cut,parts) == factor : Nat}) ->
  {Nat.is_le(Nat.div.go(parts),factor) == True{} : Bool}:
  (+part,+low) = parts
  +times = Nat.mul(part,1n+cut)
  +whole = Wide.join(1n+cut,part,low)
  A.le_right(part,whole,factor,same,A.le_trans(part,times,whole,mul_at_least_left(part,cut),
    A.le_right(times,Nat.add(low,times),whole,A.add_comm(low,times),Wide.le_right_term(low,times))))

def scale_quotient(+lower: Nat,+upper: Nat,+size: Nat,part: Nat,+low: Nat,+value: Digits.Number,
  next: Nat -> Digits.Number,
  check: @+part: Nat -> {Nat.is_le(part,Digits.radix_at(upper,lower)) == True{} : Bool} -> Laws.Normal(Digits.radix_at(upper,lower),next(part)),
  ready: Laws.Normal(Digits.radix_at(upper,lower),value),room: {Nat.is_le(size,Digits.radix_at(upper,lower)) == True{} : Bool},
  ok: {Nat.is_le(1n,quota(lower,upper)) == True{} : Bool},
  quotient_ok: {Nat.is_le(part,Digits.radix_at(upper,lower)) == True{} : Bool},
  low_ok: {Nat.is_le(low,Digits.radix_at(upper,lower)) == True{} : Bool}) ->
  Laws.Normal(Digits.radix_at(upper,lower),Band.scale_chunk_parts(lower,upper,size,part,low,value,next)):
  match part:
    case 0n: scale(lower,upper,low,value,low_ok,ready)
    case 1n++k:
      +a = Digits.scale_weight_at(lower,upper,low,value)
      +high = next(1n+k)
      +b = Digits.scale_weight_at(lower,upper,size,high)
      add(quota(lower,upper),a,b,ok,scale(lower,upper,low,value,low_ok,ready),
        scale(lower,upper,size,high,room,check(1n+k,quotient_ok)))

def scale_parts(+lower: Nat,+upper: Nat,+cut: Nat,parts: Nat & Nat,+value: Digits.Number,
  next: Nat -> Digits.Number,
  check: @+part: Nat -> {Nat.is_le(part,Digits.radix_at(upper,lower)) == True{} : Bool} -> Laws.Normal(Digits.radix_at(upper,lower),next(part)),
  +ready: Laws.Normal(Digits.radix_at(upper,lower),value),+room: {Nat.is_le(1n+cut,Digits.radix_at(upper,lower)) == True{} : Bool},
  +ok: {Nat.is_le(1n,quota(lower,upper)) == True{} : Bool},
  quotient_ok: {Nat.is_le(Nat.div.go(parts),Digits.radix_at(upper,lower)) == True{} : Bool},
  low_ok: {Nat.is_le(Nat.mod.go(parts),cut) == True{} : Bool}) ->
  Laws.Normal(Digits.radix_at(upper,lower),Band.scale_chunk(lower,upper,1n+cut,parts,value,next)):
  (part,+low) = parts
  +base = Digits.radix_at(upper,lower)
  +low_fits = A.le_trans(low,cut,base,low_ok,A.le_trans(cut,1n+cut,base,A.le_step(cut,cut,A.le_refl(cut)),room))
  scale_quotient(lower,upper,1n+cut,part,low,value,next,check,ready,room,ok,quotient_ok,low_fits)

def scale_chunks(+lower: Nat,+upper: Nat,+cut: Nat,chunks: Nat,+factor: Nat,+value: Digits.Number,
  +fits: {Nat.is_le(factor,Digits.radix_at(upper,lower)) == True{} : Bool},
  +ready: Laws.Normal(Digits.radix_at(upper,lower),value),+room: {Nat.is_le(1n+cut,Digits.radix_at(upper,lower)) == True{} : Bool},
  +ok: {Nat.is_le(1n,quota(lower,upper)) == True{} : Bool}) ->
  Laws.Normal(Digits.radix_at(upper,lower),Band.scale_limb_at(lower,upper,cut,chunks,factor,value)):
  match chunks:
    case 0n: scale(lower,upper,factor,value,fits,ready)
    case 1n++k:
      scale_parts(lower,upper,cut,Nat.divmod(factor,1n+cut),value,
        part => Band.scale_limb_at(lower,upper,cut,k,part,value),
        +part => smaller => scale_chunks(lower,upper,cut,k,part,value,smaller,ready,room,ok),
        ready,room,ok,
        A.le_trans(Nat.div(factor,1n+cut),factor,Digits.radix_at(upper,lower),
          quotient_le(Nat.divmod(factor,1n+cut),factor,cut,Wide.division_exact(cut,factor)),fits),
        Wide.division_remainder_fits(cut,factor))

def shift(+q: Nat,+number: Digits.Number,ready: Laws.Normal(1n+q,number)) ->
  Laws.Normal(1n+q,Digits.digit(0n,number)):
  (+fuel,valid) = ready
  (1n+fuel,Sub.pack_valid(q,fuel,0n,number,A.zero_le(q),valid))

def product(+lower: Nat,+upper: Nat,fuel: Nat,left: Digits.Number,+right: Digits.Number,
  +room: {Nat.is_le(2048n,Digits.radix_at(upper,lower)) == True{} : Bool},
  +left_ok: Sub.Valid(Digits.radix_at(upper,lower),fuel,left),+right_ok: Laws.Normal(Digits.radix_at(upper,lower),right)) ->
  Laws.Normal(Digits.radix_at(upper,lower),Band.product_at(lower,upper,left,right)):
  match fuel left:
    case _ Digits.NumberZero{}: (0n,{==})
    case 0n Digits.NumberDigit{_,_}:
      Empty.absurd(Laws.Normal(Digits.radix_at(upper,lower),Band.product_at(lower,upper,left,right)),A.false_true(left_ok))
    case 1n++k Digits.NumberDigit{+low,+high}:
      +q = quota(lower,upper)
      +ok = enough(lower,upper,room)
      +a = Band.scale_limb_at(lower,upper,2047n,3n,low,right)
      +upper_product = Band.product_at(lower,upper,high,right)
      +low_valid = A.le_step(low,q,Add.low_fits(q,k,low,high,left_ok))
      add(q,a,Digits.digit(0n,upper_product),ok,
        scale_chunks(lower,upper,2047n,3n,low,right,low_valid,right_ok,room,ok),
        shift(q,upper_product,product(lower,upper,k,high,right,room,Add.upper_fits(q,k,low,high,left_ok),right_ok)))

def Laws.codec_roof_band_product_normal(lower,upper,left,right,room,left_ok,right_ok):
  (fuel,valid) = left_ok
  product(lower,upper,fuel,left,right,room,valid,right_ok)

def Laws.codec_roof_band_accumulate_normal(lower,upper,prior,left,right,room,prior_ok,left_ok,right_ok):
  match prior:
    case Digits.NumberZero{}: Laws.codec_roof_band_product_normal(lower,upper,left,right,room,left_ok,right_ok)
    case Digits.NumberDigit{+low,+high}:
      add(quota(lower,upper),Digits.NumberDigit{low,high},Band.product_at(lower,upper,left,right),enough(lower,upper,room),prior_ok,
        Laws.codec_roof_band_product_normal(lower,upper,left,right,room,left_ok,right_ok))

def Laws.codec_roof_band_deposit_normal(lower,upper,pass,prior,amount,enough,prior_ok,amount_ok):
  match pass:
    case False{}: prior_ok
    case True{}: add(quota(lower,upper),prior,amount,enough,prior_ok,amount_ok)
