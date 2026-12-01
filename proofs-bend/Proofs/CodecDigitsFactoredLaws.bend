import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Numbers

# 139. Exact addition at a factored digit radix

def AddExact(+base: Nat) -> Type:
  @+left: Digits.Number -> @+right: Digits.Number ->
    {Numbers.value(base,Digits.add_at(base,left,right)) ==
      Nat.add(Numbers.value(base,left),Numbers.value(base,right)) : Nat}

# Guarantees: digit addition at the product of two positive factors adds their represented natural values.
# Why it matters: the proof can unfold positivity while the two factors are still symbolic.
law codec_digits_add_factored_exact:
  for +upper: Nat
  for +lower: Nat
  AddExact(Digits.radix_at(upper,lower))

# Guarantees: the explicit 2^37 radix used by the codec has an exact digit addition law.
# Why it matters: the exact law can be specialized to the fixed factors without expanding the radix as a unary natural.
law codec_digits_add_at_fixed_radix:
  AddExact(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))

def LiftExact(+lower: Nat,+upper: Nat) -> Type:
  @+scalar: Nat ->
    {Numbers.value(Digits.radix_at(upper,lower),Digits.from_nat_at(Digits.radix_at(upper,lower),scalar)) == scalar : Nat}

# Guarantees: at a factored radix scalar lift preserves the exact natural count.
# Why it matters: reference histogram counts enter the wide fold through this operation.
law codec_digits_lift_factored_exact:
  for +lower: Nat
  for +upper: Nat
  LiftExact(lower,upper)

# Guarantees: lifting using the explicit fixed radix preserves every natural count.
# Why it matters: the reference readout can use the checked lift with the production constants.
law codec_digits_lift_at_fixed_radix:
  LiftExact(Digits.lower_quota(),Digits.upper_quota())
