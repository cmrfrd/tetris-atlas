import Base
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecDigitAddition.bend as Add
import ./CodecDigits.bend as DigitProof
import ./CodecDigitsLaws.bend as Numbers
import ./CodecDigitScaleLaws.bend as Laws
import ./CodecDigitSubtract.bend as Sub
import ./CodecWide.bend as Wide

def link_valid(+quota: Nat,+fuel: Nat,+factor_tail: Nat,parts: Nat & Nat,
  next: Nat -> Digits.Number,
  prove: @+carry: Nat -> {Nat.is_le(carry,factor_tail) == True{} : Bool} -> Sub.Valid(1n+quota,1n+fuel,next(carry)),
  carry_ok: {Nat.is_le(Nat.div.go(parts),factor_tail) == True{} : Bool},
  digit_ok: {Nat.is_le(Nat.mod.go(parts),quota) == True{} : Bool}) ->
  Sub.Valid(1n+quota,2n+fuel,Digits.link(parts,next)):
  (+carry,+low) = parts
  Sub.pack_valid(quota,1n+fuel,low,next(carry),digit_ok,prove(carry,carry_ok))

def scale_carry(+quota: Nat,+fuel: Nat,+factor_tail: Nat,+number: Digits.Number,+carry: Nat,
  +factor_ok: {Nat.is_le(factor_tail,quota) == True{} : Bool},
  carry_ok: {Nat.is_le(carry,factor_tail) == True{} : Bool},
  +ready: Sub.Valid(1n+quota,fuel,number)) ->
  Sub.Valid(1n+quota,1n+fuel,Digits.scale_carry(1n+quota,1n+factor_tail,number,carry)):
  match fuel number:
    case n Digits.NumberZero{}:
      Sub.single_valid(quota,n,carry,A.le_trans(carry,factor_tail,quota,carry_ok,factor_ok))
    case 0n Digits.NumberDigit{_,_}:
      Empty.absurd(Sub.Valid(1n+quota,1n,Digits.scale_carry(1n+quota,1n+factor_tail,number,carry)),A.false_true(ready))
    case 1n+k Digits.NumberDigit{+low,+high}:
      +total = Nat.add(Nat.mul(1n+factor_tail,low),carry)
      link_valid(quota,k,factor_tail,Nat.divmod(total,1n+quota),
        incoming => Digits.scale_carry(1n+quota,1n+factor_tail,high,incoming),
        +incoming => safe => scale_carry(quota,k,factor_tail,high,incoming,factor_ok,safe,Add.upper_fits(quota,k,low,high,ready)),
        Numbers.codec_digits_partial_carry_fits(quota,factor_tail,low,carry,Add.low_fits(quota,k,low,high,ready),carry_ok),
        Wide.division_remainder_fits(quota,total))

def Laws.codec_digits_scale_canonical(quota,fuel,factor,number,bound,ready):
  match factor:
    case 0n: Sub.zero_valid(1n+quota,1n+fuel)
    case 1n: Add.extend(1n+quota,fuel,number,ready)
    case 2n+k: scale_carry(quota,fuel,1n+k,number,0n,bound,A.zero_le(1n+k),ready)

def Laws.codec_digits_scale_weight_canonical(lower,upper,fuel,factor,number,bound,ready):
  +base = Digits.radix_at(upper,lower)
  +direct = Digits.scale_at(base,factor,number)
  +weighted = Digits.scale_weight_at(lower,upper,factor,number)
  %Equal.sym(Digits.Number,weighted,direct,Numbers.codec_digits_scale_weight_exact(lower,upper,factor,number)) : Sub.Valid(base,1n+fuel,_)
  Laws.codec_digits_scale_canonical(Nat.add(lower,Nat.mul(upper,1n+lower)),fuel,factor,number,bound,ready)
