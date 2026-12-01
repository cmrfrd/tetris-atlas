import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitSubtract.bend as Sub

# 263. Canonical digits under small-factor multiplication

# Guarantees: scaling a canonical count by a factor at most the radix produces canonical digits using at most one more limb.
# Why it matters: native roof weights and the band multiplier's small chunks can preserve digit validity through each scale.
law codec_digits_scale_canonical:
  for +quota: Nat
  for +fuel: Nat
  for +factor: Nat
  for +number: Digits.Number
  for bound: {Nat.is_le(factor,1n+quota) == True{} : Bool}
  for ready: Sub.Valid(1n+quota,fuel,number)
  Sub.Valid(1n+quota,1n+fuel,Digits.scale_at(1n+quota,factor,number))

# Guarantees: the factored weight operation preserves the same canonical digit bound as direct scaling.
# Why it matters: the production roof-band scatter uses factored arithmetic for the row weights.
law codec_digits_scale_weight_canonical:
  for +lower: Nat
  for +upper: Nat
  for +fuel: Nat
  for +factor: Nat
  for +number: Digits.Number
  for bound: {Nat.is_le(factor,Digits.radix_at(upper,lower)) == True{} : Bool}
  for ready: Sub.Valid(Digits.radix_at(upper,lower),fuel,number)
  Sub.Valid(Digits.radix_at(upper,lower),1n+fuel,Digits.scale_weight_at(lower,upper,factor,number))
