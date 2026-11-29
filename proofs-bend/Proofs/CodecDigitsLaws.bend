import Base
import ../Tetris/CodecDigits.bend as Digits

# 39. Multi-digit codec arithmetic

def value(+base: Nat, number: Digits.Number) -> Nat:
  match number:
    case Digits.NumberZero{}: 0n
    case Digits.NumberDigit{low, high}: Nat.add(Nat.mul(value(base, high), base), low)

# Guarantees: addition of little-endian counts has the same value as natural-number addition.
# Why it matters: the rolling row table can sum counts beyond the native word size.
law codec_digits_add_exact:
  for +quota: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  {value(1n+quota, Digits.add_at(1n+quota, left, right)) ==
    Nat.add(value(1n+quota, left), value(1n+quota, right)) : Nat}

# Guarantees: scaling a little-endian count has the same value as natural-number multiplication.
# Why it matters: each row transition applies its binomial weight without truncating the count to one word.
law codec_digits_scale_exact:
  for +quota: Nat
  for +factor: Nat
  for +number: Digits.Number
  {value(1n+quota, Digits.scale_at(1n+quota, factor, number)) ==
    Nat.mul(factor, value(1n+quota, number)) : Nat}


# Guarantees: lifting a scalar count into the digit representation preserves its value.
# Why it matters: short suffixes can use the native row transfer and return an exact wide count.
law codec_digits_lift_exact:
  for +quota: Nat
  for +scalar: Nat
  {value(1n+quota, Digits.from_nat_at(1n+quota, scalar)) == scalar : Nat}
