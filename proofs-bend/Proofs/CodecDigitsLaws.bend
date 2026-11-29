import Base
import ./CodecWide.bend as Radix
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

# Guarantees: scaling through two digit parts yields exactly the original digit times its factor plus the incoming carry.
# Why it matters: each product can fit a native word even when the combined product is too large.
law codec_digits_partitioned_product_exact:
  for +lower_quota: Nat
  for +upper_quota: Nat
  for +factor: Nat
  for +digit: Nat
  for +carry: Nat
  {Radix.collapse(Nat.mul(1n+upper_quota, 1n+lower_quota),
      Digits.scale_partitioned(1n+lower_quota, 1n+upper_quota, factor, carry, digit)) ==
    Nat.add(Nat.mul(factor, digit), carry) : Nat}

# Guarantees: the two-part product returns the same carry and digit as direct division at the combined base.
# Why it matters: preserving both fields preserves the original digit encoding and the carry for the next digit.
law codec_digits_partitioned_pair_exact:
  for +lower_quota: Nat
  for +upper_quota: Nat
  for +factor: Nat
  for +digit: Nat
  for +carry: Nat
  {Digits.scale_partitioned(1n+lower_quota, 1n+upper_quota, factor, carry, digit) ==
    Nat.divmod(Nat.add(Nat.mul(factor, digit), carry), Nat.mul(1n+upper_quota, 1n+lower_quota)) : Nat & Nat}

# Guarantees: a bounded part times a positive factor plus a smaller carry stays strictly below base times factor.
# Why it matters: the same bound applies to both partial products and to the direct small-factor product.
law codec_digits_partial_product_bounded:
  for +quota: Nat
  for +factor_tail: Nat
  for +digit: Nat
  for +carry: Nat
  for digit_ok: {Nat.is_le(digit, quota) == True{} : Bool}
  for carry_ok: {Nat.is_le(carry, factor_tail) == True{} : Bool}
  {Nat.is_le(1n+Nat.add(Nat.mul(1n+factor_tail, digit), carry), Nat.mul(1n+factor_tail, 1n+quota)) == True{} : Bool}

# Guarantees: the next carry from a bounded digit and smaller incoming carry is smaller than the factor.
# Why it matters: the bound persists through a chain of digit operations.
law codec_digits_partial_carry_fits:
  for +quota: Nat
  for +factor_tail: Nat
  for +digit: Nat
  for +carry: Nat
  for digit_ok: {Nat.is_le(digit, quota) == True{} : Bool}
  for carry_ok: {Nat.is_le(carry, factor_tail) == True{} : Bool}
  {Nat.is_le(Nat.div(Nat.add(Nat.mul(1n+factor_tail, digit), carry), 1n+quota), factor_tail) == True{} : Bool}

# Guarantees: weighting a wide count returns the same digit sequence as exact direct scaling.
# Why it matters: the faster row transfer preserves every wide count and ID in the original representation.
law codec_digits_scale_weight_exact:
  for +lower_quota: Nat
  for +upper_quota: Nat
  for +factor: Nat
  for +number: Digits.Number
  {Digits.scale_weight_at(lower_quota, upper_quota, factor, number) ==
    Digits.scale_at(Nat.mul(1n+upper_quota, 1n+lower_quota), factor, number) : Digits.Number}

def lower_product(base: Nat, factor: Nat, digit: Nat, carry: Nat) -> Nat:
  Nat.add(Nat.mul(factor, Nat.mod(digit, base)), carry)

def upper_product(+base: Nat, +factor: Nat, +digit: Nat, carry: Nat) -> Nat:
  Nat.add(Nat.mul(factor, Nat.div(digit, base)), Nat.div(lower_product(base, factor, digit, carry), base))

# Guarantees: the lower and upper intermediate products fit their separate radix-times-factor bounds, and the outgoing carry fits the input carry bound.
# Why it matters: a normalized limb can be scaled without forming a machine-wide product of the combined radix.
law codec_digits_partitioned_products_fit:
  for +lower_quota: Nat
  for +upper_quota: Nat
  for +factor_tail: Nat
  for +digit: Nat
  for +carry: Nat
  for +digit_ok: {Nat.is_le(digit, Nat.add(lower_quota, Nat.mul(upper_quota, 1n+lower_quota))) == True{} : Bool}
  for +carry_ok: {Nat.is_le(carry, factor_tail) == True{} : Bool}
  {Nat.is_le(1n+lower_product(1n+lower_quota, 1n+factor_tail, digit, carry), Nat.mul(1n+factor_tail, 1n+lower_quota)) == True{} : Bool}
  & ({Nat.is_le(1n+upper_product(1n+lower_quota, 1n+factor_tail, digit, carry), Nat.mul(1n+factor_tail, 1n+upper_quota)) == True{} : Bool}
    & {Nat.is_le(Nat.div.go(Digits.scale_partitioned(1n+lower_quota, 1n+upper_quota, 1n+factor_tail, carry, digit)), factor_tail) == True{} : Bool})

# Guarantees: packed pairs compare by their high parts, with the low part breaking ties.
# Why it matters: bounded low digits cannot reverse the order of unequal high values.
law codec_digits_packed_compare_exact:
  for +quota: Nat
  for +left_high: Nat
  for +right_high: Nat
  for +left_low: Nat
  for +right_low: Nat
  for left_ok: {Nat.is_le(left_low, quota) == True{} : Bool}
  for right_ok: {Nat.is_le(right_low, quota) == True{} : Bool}
  {Digits.low_order(Nat.cmp(left_high, right_high), left_low, right_low) ==
    Nat.cmp(Radix.join(1n+quota, left_high, left_low), Radix.join(1n+quota, right_high, right_low)) : Cmp}

# Guarantees: comparing valid wide numbers gives the same order as comparing their natural values.
# Why it matters: wide decoding can use that order to choose an ID interval.
law codec_digits_compare_exact:
  for +quota: Nat
  for +fuel: Nat
  for +left: Digits.Number
  for +right: Digits.Number
  for +left_ok: {Digits.valid_through_at(1n+quota, fuel, left) == True{} : Bool}
  for +right_ok: {Digits.valid_through_at(1n+quota, fuel, right) == True{} : Bool}
  {Digits.cmp(left, right) == Nat.cmp(value(1n+quota, left), value(1n+quota, right)) : Cmp}

# Guarantees: lifting a scalar count into the digit representation preserves its value.
# Why it matters: short suffixes can use the native row transfer and return an exact wide count.
law codec_digits_lift_exact:
  for +quota: Nat
  for +scalar: Nat
  {value(1n+quota, Digits.from_nat_at(1n+quota, scalar)) == scalar : Nat}
