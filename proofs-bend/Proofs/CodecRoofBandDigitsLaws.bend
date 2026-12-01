import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub

# 265. Native digit arithmetic and band-join normalization

def Normal(+base: Nat,+number: Digits.Number) -> Data:
  Sigma<&2,&2,Nat,limbs => Sub.Valid(base,limbs,number)>

# Guarantees: the configured native digit adder adds exact natural values.
# Why it matters: the lower scatter and terminal histogram can use their actual arithmetic in the count proof.
law codec_roof_native_add_value:
  for +left: Digits.Number
  for +right: Digits.Number
  {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.add(left,right)) == Nat.add(Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),left),Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),right)) : Nat}

# Guarantees: parity-bin addition adds exact natural values regardless of the scheduler tag.
# Why it matters: merging paths preserves the total coefficient of each occupied bin.
law codec_roof_native_merge_add_value:
  for +tag: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Weights.native_add(tag,left,right)) == Nat.add(Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),left),Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),right)) : Nat}

# Guarantees: the configured native digit adder preserves normalization.
# Why it matters: native scatter and histogram destinations preserve the same digit invariant as their inputs.
law codec_roof_native_add_normal:
  for +left: Digits.Number
  for +right: Digits.Number
  for a: Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),left)
  for b: Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),right)
  Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.add(left,right))

# Guarantees: parity-bin addition preserves normalization regardless of the scheduler tag.
# Why it matters: sparse merges can use the actual digit closure law.
law codec_roof_native_merge_add_normal:
  for +tag: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  for a: Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),left)
  for b: Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),right)
  Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Weights.native_add(tag,left,right))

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
