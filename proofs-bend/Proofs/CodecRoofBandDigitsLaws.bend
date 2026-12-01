import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecDigitSubtract.bend as Sub

# 265. Normalized digits in the native band join

def Normal(+base: Nat,+number: Digits.Number) -> Data:
  Sigma<&2,&2,Nat,limbs => Sub.Valid(base,limbs,number)>

# Guarantees: the native chunked band product preserves digit normalization at any radix that can hold a 2048 multiplier.
# Why it matters: the wide product avoids a native single-word multiply of two complete limbs.
law codec_roof_band_product_normal:
  for +lower: Nat
  for +upper: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  for room: {Nat.is_le(2048n,Digits.radix_at(upper,lower)) == True{} : Bool}
  for left_ok: Normal(Digits.radix_at(upper,lower),left)
  for right_ok: Normal(Digits.radix_at(upper,lower),right)
  Normal(Digits.radix_at(upper,lower),Band.product_at(lower,upper,left,right))

# Guarantees: the native band dot-product step preserves normalization of the accumulator.
# Why it matters: exact natural-number values can then be paired with a bound on the public digit representation.
law codec_roof_band_accumulate_normal:
  for +lower: Nat
  for +upper: Nat
  for +prior: Digits.Number
  for +left: Digits.Number
  for +right: Digits.Number
  for +room: {Nat.is_le(2048n,Digits.radix_at(upper,lower)) == True{} : Bool}
  for prior_ok: Normal(Digits.radix_at(upper,lower),prior)
  for left_ok: Normal(Digits.radix_at(upper,lower),left)
  for right_ok: Normal(Digits.radix_at(upper,lower),right)
  Normal(Digits.radix_at(upper,lower),Band.accumulate_at(lower,upper,prior,left,right))

# Guarantees: the guarded deposit used by lower-band summation preserves normalization in both branches.
# Why it matters: entries admitted by the hole and parity checks retain the same digit invariant as entries skipped by those checks.
law codec_roof_band_deposit_normal:
  for +lower: Nat
  for +upper: Nat
  for pass: Bool
  for +prior: Digits.Number
  for +amount: Digits.Number
  for enough: {Nat.is_le(1n,Nat.add(lower,Nat.mul(upper,1n+lower))) == True{} : Bool}
  for prior_ok: Normal(Digits.radix_at(upper,lower),prior)
  for amount_ok: Normal(Digits.radix_at(upper,lower),amount)
  Normal(Digits.radix_at(upper,lower),Count.finish_one_at(pass,lower,upper,amount,prior))
