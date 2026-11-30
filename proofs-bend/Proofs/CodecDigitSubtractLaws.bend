import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values

# 67. Wide codec digit subtraction

# Guarantees: subtracting a covered operand and a single incoming borrow from bounded digits gives the exact natural-number difference.
# Why it matters: filtered IDs and right-branch selection can subtract large counts without losing value across digits.
law codec_digits_subtract_exact:
  for +quota: Nat
  for +fuel: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  for +carry: Nat
  for +left_ok: {Digits.valid_through_at(1n+quota, fuel, left) == True{} : Bool}
  for +right_ok: {Digits.valid_through_at(1n+quota, fuel, right) == True{} : Bool}
  for +carry_ok: {Nat.is_le(carry, 1n) == True{} : Bool}
  for +fits: {Nat.is_le(Nat.add(Values.value(1n+quota, right), carry), Values.value(1n+quota, left)) == True{} : Bool}
  {Values.value(1n+quota, Digits.subtract_at(1n+quota, left, right, carry)) ==
    Nat.sub(Values.value(1n+quota, left), Nat.add(Values.value(1n+quota, right), carry)) : Nat}

# Guarantees: the result is canonical within the same digit limit as the inputs.
# Why it matters: comparisons and right-branch decoder indices can reuse the digit bounds after subtraction.
law codec_digits_subtract_canonical:
  for +quota: Nat
  for +fuel: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  for +carry: Nat
  for +left_ok: {Digits.valid_through_at(1n+quota, fuel, left) == True{} : Bool}
  for +right_ok: {Digits.valid_through_at(1n+quota, fuel, right) == True{} : Bool}
  for +carry_ok: {Nat.is_le(carry, 1n) == True{} : Bool}
  for +fits: {Nat.is_le(Nat.add(Values.value(1n+quota, right), carry), Values.value(1n+quota, left)) == True{} : Bool}
  {Digits.valid_through_at(1n+quota, fuel, Digits.subtract_at(1n+quota, left, right, carry)) == True{} : Bool}
