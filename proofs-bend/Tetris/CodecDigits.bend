# Exact native counts and IDs. Digits are little-endian in base 2^37.
# A row step multiplies by one small binomial factor at a time.
import Base

type Number is Data:
  NumberZero{}
  NumberDigit{low: Nat, high: Number}

def lower_quota() -> Nat:
  16777215n

def upper_quota() -> Nat:
  8191n

def radix_at(upper: Nat, lower: Nat) -> Nat:
  Nat.mul(1n+upper, 1n+lower)

def radix() -> Nat:
  radix_at(upper_quota(), lower_quota())

def single(low: Nat) -> Number:
  match low:
    case 0n: NumberZero{}
    case 1n+k: NumberDigit{1n+k, NumberZero{}}

def digit(low: Nat, high: Number) -> Number:
  match low high:
    case 0n NumberZero{}: NumberZero{}
    case low high: NumberDigit{low, high}

def lift_pair(parts: Nat & Nat) -> Number:
  (high, low) = parts
  digit(low, single(high))

def from_nat_at(base: Nat, value: Nat) -> Number:
  lift_pair(Nat.divmod(value, base))

def from_nat(value: Nat) -> Number:
  from_nat_at(radix(), value)

def is_zero(value: Number) -> Bool:
  match value:
    case NumberZero{}: True{}
    case NumberDigit{low, high}: False{}

def link(parts: Nat & Nat, upper: Nat -> Number) -> Number:
  (carry, low) = parts
  digit(low, upper(carry))

def add_carry(+base: Nat, left: Number, right: Number, carry: Nat) -> Number:
  match left right:
    case NumberZero{} NumberZero{}: single(carry)
    case NumberDigit{low, high} NumberZero{}:
      link(Nat.divmod(Nat.add(low, carry), base), next => add_carry(base, high, NumberZero{}, next))
    case NumberZero{} NumberDigit{low, high}:
      link(Nat.divmod(Nat.add(low, carry), base), next => add_carry(base, NumberZero{}, high, next))
    case NumberDigit{low, high} NumberDigit{other, upper}:
      link(Nat.divmod(Nat.add(Nat.add(low, other), carry), base), next => add_carry(base, high, upper, next))

def add_at(base: Nat, left: Number, right: Number) -> Number:
  match left right:
    case NumberZero{} r: r
    case l NumberZero{}: l
    case NumberDigit{a, high} NumberDigit{b, upper}:
      add_carry(base, NumberDigit{a, high}, NumberDigit{b, upper}, 0n)

# Expose the factor arguments until the nonzero branch needs the radix.
def add_factored(upper: Nat, lower: Nat, left: Number, right: Number) -> Number:
  match left right:
    case NumberZero{} r: r
    case l NumberZero{}: l
    case NumberDigit{a, high} NumberDigit{b, tail}:
      add_carry(radix_at(upper, lower), NumberDigit{a, high}, NumberDigit{b, tail}, 0n)

def add(left: Number, right: Number) -> Number:
  add_factored(upper_quota(),lower_quota(),left,right)

def scale_carry(+base: Nat, +factor: Nat, value: Number, carry: Nat) -> Number:
  match value:
    case NumberZero{}: single(carry)
    case NumberDigit{low, high}:
      link(Nat.divmod(Nat.add(Nat.mul(factor, low), carry), base), next => scale_carry(base, factor, high, next))

def scale_at(base: Nat, factor: Nat, value: Number) -> Number:
  match factor:
    case 0n: NumberZero{}
    case 1n: value
    case 2n+k: scale_carry(base, 2n+k, value, 0n)

def scale(factor: Nat, value: Number) -> Number:
  scale_at(radix(), factor, value)

# The lower and upper bases multiply to the original digit radix.
def join_scaled(+lower_base: Nat, lower: Nat, upper: Nat & Nat) -> Nat & Nat:
  (carry, high) = upper
  (carry, Nat.add(Nat.mul(high, lower_base), lower))

def scale_upper(lower_base: Nat, upper_base: Nat, factor: Nat, high: Nat, lower: Nat & Nat) -> Nat & Nat:
  (carry, low) = lower
  join_scaled(lower_base, low, Nat.divmod(Nat.add(Nat.mul(factor, high), carry), upper_base))

def scale_split(+lower_base: Nat, upper_base: Nat, +factor: Nat, carry: Nat, digit: Nat & Nat) -> Nat & Nat:
  (high, low) = digit
  scale_upper(lower_base, upper_base, factor, high, Nat.divmod(Nat.add(Nat.mul(factor, low), carry), lower_base))

def scale_partitioned(+lower_base: Nat, upper_base: Nat, factor: Nat, carry: Nat, digit: Nat) -> Nat & Nat:
  scale_split(lower_base, upper_base, factor, carry, Nat.divmod(digit, lower_base))

def scale_partitioned_carry(+lower: Nat, +upper: Nat, +factor: Nat, value: Number, carry: Nat) -> Number:
  match value:
    case NumberZero{}: single(carry)
    case NumberDigit{low, high}:
      link(scale_partitioned(lower, upper, factor, carry, low), next => scale_partitioned_carry(lower, upper, factor, high, next))

def scale_weight_by(direct: Bool, lower_quota: Nat, upper_quota: Nat, factor: Nat, value: Number) -> Number:
  match direct:
    case True{}: scale_carry(Nat.mul(1n+upper_quota, 1n+lower_quota), factor, value, 0n)
    case False{}: scale_partitioned_carry(1n+lower_quota, 1n+upper_quota, factor, value, 0n)

def scale_weight_at(lower_quota: Nat, upper_quota: Nat, factor: Nat, value: Number) -> Number:
  match factor:
    case 0n: NumberZero{}
    case 1n: value
    case 2n++k: scale_weight_by(Nat.is_le(2n+k, 2048n), lower_quota, upper_quota, 2n+k, value)

def scale_weight(factor: Nat, value: Number) -> Number:
  # Catalog row weights are at most 2^14.
  scale_weight_at(lower_quota(), upper_quota(), factor, value)

def low_order(above: Cmp, left: Nat, right: Nat) -> Cmp:
  match above:
    case EQ{}: Nat.cmp(left, right)
    case other: other

def cmp(left: Number, right: Number) -> Cmp:
  match left right:
    case NumberZero{} NumberZero{}: EQ{}
    case NumberZero{} NumberDigit{low, high}: LT{}
    case NumberDigit{low, high} NumberZero{}: GT{}
    case NumberDigit{a, left} NumberDigit{b, right}: low_order(cmp(left, right), a, b)

def lt(left: Number, right: Number) -> Bool:
  Cmp.is_lt(cmp(left, right))

def subtract_digit(base: Nat, borrow: Bool, low: Nat, used: Nat, next: Nat -> Number) -> Number:
  match borrow:
    case False{}: digit(Nat.sub(low, used), next(0n))
    case True{}: digit(Nat.sub(Nat.add(base, low), used), next(1n))

def spend(base: Nat, +low: Nat, +used: Nat, next: Nat -> Number) -> Number:
  subtract_digit(base, Nat.is_lt(low, used), low, used, next)

# The operands are canonical and left covers right plus the incoming borrow.
def subtract_at(+base: Nat, left: Number, right: Number, carry: Nat) -> Number:
  match left right:
    case NumberZero{} _: NumberZero{}
    case NumberDigit{low, high} NumberZero{}:
      spend(base, low, carry, next => subtract_at(base, high, NumberZero{}, next))
    case NumberDigit{low, high} NumberDigit{other, upper}:
      spend(base, low, Nat.add(other, carry), next => subtract_at(base, high, upper, next))

def subtract(left: Number, right: Number, carry: Nat) -> Number:
  subtract_at(radix(), left, right, carry)

def digit_valid_at(base: Nat, more: Number, +low: Nat) -> Bool:
  match more:
    case NumberZero{}: Bool.and(Nat.is_lt(0n, low), Nat.is_lt(low, base))
    case NumberDigit{lower, high}: Nat.is_lt(low, base)

def valid_through_at(+base: Nat, fuel: Nat, value: Number) -> Bool:
  match fuel value:
    case _ NumberZero{}: True{}
    case 0n NumberDigit{low, high}: False{}
    case 1n+k NumberDigit{+low, +high}: Bool.and(digit_valid_at(base, high, low), valid_through_at(base, k, high))

def canonical(value: Number) -> Bool:
  valid_through_at(radix(), 11n, value)

def contains_at(base: Nat, +id: Number, capacity: Number) -> Bool:
  Bool.and(valid_through_at(base, 11n, id), lt(id, capacity))

def div_pair(upper: Number, parts: Nat & Nat) -> Number & Nat:
  (low, left) = parts
  (digit(low, upper), left)

def div_ten_limb(low: Nat, above: Number & Nat) -> Number & Nat:
  (high, rem) = above
  div_pair(high, Nat.divmod(Nat.add(Nat.mul(rem, radix()), low), 10n))

def div_ten(value: Number) -> Number & Nat:
  match value:
    case NumberZero{}: (NumberZero{}, 0n)
    case NumberDigit{low, high}: div_ten_limb(low, div_ten(high))

def show_next(prefix: String, step: Number & Nat, next: String -> Number -> String) -> String:
  (rest, digit) = step
  next(SCon{Chr{U32.from_nat(Nat.add(48n, digit))}, prefix}, rest)

def show_digits(fuel: Nat, prefix: String, value: Number) -> String:
  match fuel value:
    case 0n _: prefix
    case _ NumberZero{}: prefix
    case 1n+k NumberDigit{low, high}:
      show_next(prefix, div_ten(NumberDigit{low, high}), p => r => show_digits(k, p, r))

def show(value: Number) -> String:
  match value:
    case NumberZero{}: "0"
    case NumberDigit{low, high}: show_digits(124n, "", NumberDigit{low, high})
