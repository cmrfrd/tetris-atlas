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
