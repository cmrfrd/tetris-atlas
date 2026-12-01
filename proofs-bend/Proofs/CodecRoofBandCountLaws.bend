import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecDigitsLaws.bend as Numbers

# 203. Wide digit arithmetic for the roof band join

def ProductExact(+lower: Nat, +upper: Nat) -> Type:
  @+left: Digits.Number -> @+right: Digits.Number ->
    {Numbers.value(Digits.radix_at(upper, lower), Band.product_at(lower, upper, left, right)) ==
      Nat.mul(Numbers.value(Digits.radix_at(upper, lower), left), Numbers.value(Digits.radix_at(upper, lower), right)) : Nat}

# Guarantees: multiplying wide upper and lower coefficient values gives the exact natural product.
# Why it matters: neither factor must fit in one native word when summing the independent bands.
law codec_roof_band_product_exact:
  for +lower: Nat
  for +upper: Nat
  ProductExact(lower, upper)

# Guarantees: the configured factored multiplier computes the exact natural product at radix 2^37.
# Why it matters: specialized proof callers can use the fixed factors without expanding the unary radix.
law codec_roof_band_product_fixed_exact:
  ProductExact(Digits.lower_quota(), Digits.upper_quota())

def AccumulateExact(+lower: Nat,+upper: Nat) -> Type:
  @+prior: Digits.Number -> @+a: Digits.Number -> @+b: Digits.Number ->
    {Numbers.value(Digits.radix_at(upper,lower),Band.accumulate_at(lower,upper,prior,a,b)) ==
      Nat.add(Numbers.value(Digits.radix_at(upper,lower),prior),
        Nat.mul(Numbers.value(Digits.radix_at(upper,lower),a),Numbers.value(Digits.radix_at(upper,lower),b))) : Nat}

# Guarantees: multiply-and-add at symbolic radix factors has the exact natural result.
# Why it matters: the weighted fold can verify its combined operation without unfolding a fixed large radix.
law codec_roof_band_accumulate_factored_exact:
  for +lower: Nat
  for +upper: Nat
  AccumulateExact(lower,upper)

# Guarantees: the production fold's fixed-factor step adds the exact product to its accumulator.
# Why it matters: this supplies the arithmetic equation of the lower-band fold.
law codec_roof_band_accumulate_fixed_exact:
  AccumulateExact(Digits.lower_quota(),Digits.upper_quota())

def DepositExact(+lower: Nat,+upper: Nat) -> Type:
  @+pass: Bool -> @+prior: Digits.Number -> @+amount: Digits.Number ->
    {Numbers.value(Digits.radix_at(upper,lower),Count.finish_one_at(pass,lower,upper,amount,prior)) ==
      Nat.add(Numbers.value(Digits.radix_at(upper,lower),prior),
        Bool.pick(Nat,pass,Numbers.value(Digits.radix_at(upper,lower),amount),0n)) : Nat}

# Guarantees: a guarded digit deposit adds its value when accepted and preserves the previous sum otherwise.
# Why it matters: the lower weight lookup can sum eligible coefficient cells at any factored radix.
law codec_roof_band_deposit_factored_exact:
  for +lower: Nat
  for +upper: Nat
  DepositExact(lower,upper)

# Guarantees: the production lower weight lookup uses exact guarded deposits at the fixed radix.
# Why it matters: this eliminates the addition premise from the production lower-band sum.
law codec_roof_band_deposit_fixed_exact:
  DepositExact(Digits.lower_quota(),Digits.upper_quota())
