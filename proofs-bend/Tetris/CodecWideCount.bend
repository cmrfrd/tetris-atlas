# Two-limb counts for native Bend. Each low limb uses forty bits.
import Base

type Count is Data:
  Count{high: Nat, low: Nat}

def radix() -> Nat:
  Nat.mul(1048576n, 1048576n)

def value_at(base: Nat, count: Count) -> Nat:
  Count{high, low} = count
  Nat.add(Nat.mul(high, base), low)

def zero() -> Count:
  Count{0n, 0n}

def one() -> Count:
  Count{0n, 1n}

def carry(high: Nat, parts: Nat & Nat) -> Count:
  (extra, low) = parts
  Count{Nat.add(high, extra), low}

def normalized_at(base: Nat, high: Nat, low: Nat) -> Count:
  carry(high, Nat.divmod(low, base))

def lift_at(base: Nat, number: Nat) -> Count:
  normalized_at(base, 0n, number)

def from_nat(n: Nat) -> Count:
  lift_at(radix(), n)

def add_at(base: Nat, left: Count, right: Count) -> Count:
  Count{hi, lo} = left
  Count{other_hi, other_lo} = right
  normalized_at(base, Nat.add(hi, other_hi), Nat.add(lo, other_lo))

def add(left: Count, right: Count) -> Count:
  add_at(radix(), left, right)

def scale_at(base: Nat, +factor: Nat, value: Count) -> Count:
  Count{high, low} = value
  normalized_at(base, Nat.mul(factor, high), Nat.mul(factor, low))

def scale(factor: Nat, value: Count) -> Count:
  scale_at(radix(), factor, value)

def low_order(high: Cmp, left: Nat, right: Nat) -> Cmp:
  match high:
    case LT{}: LT{}
    case GT{}: GT{}
    case EQ{}: Nat.cmp(left, right)

def cmp(left: Count, right: Count) -> Cmp:
  Count{hi, lo} = left
  Count{other_hi, other_lo} = right
  low_order(Nat.cmp(hi, other_hi), lo, other_lo)

def lt(left: Count, right: Count) -> Bool:
  Cmp.is_lt(cmp(left, right))

def is_zero(value: Count) -> Bool:
  Count{high, low} = value
  Bool.and(Nat.is_eq(high, 0n), Nat.is_eq(low, 0n))

def canonical(value: Count) -> Bool:
  Count{high, low} = value
  Nat.is_lt(low, radix())

def subtract_limbs_at(base: Nat, high: Nat, left: Nat, right: Nat, borrow: Bool) -> Count:
  match borrow:
    case False{}: Count{high, Nat.sub(left, right)}
    case True{}: Count{Nat.sub(high, 1n), Nat.sub(Nat.add(base, left), right)}

# The selector calls this after checking that left is at least right.
def difference_at(base: Nat, left: Count, right: Count) -> Count:
  Count{hi, +lo} = left
  Count{other_hi, +other_lo} = right
  subtract_limbs_at(base, Nat.sub(hi, other_hi), lo, other_lo, Nat.is_lt(lo, other_lo))

def difference(left: Count, right: Count) -> Count:
  difference_at(radix(), left, right)

def next_digit(high: Nat, parts: Nat & Nat) -> Count & Nat:
  (low, digit) = parts
  (Count{high, low}, digit)

def divide_ten_tail(low: Nat, high: Nat & Nat) -> Count & Nat:
  (quotient, tail) = high
  next_digit(quotient, Nat.divmod(Nat.add(Nat.mul(tail, radix()), low), 10n))

def divide_ten(value: Count) -> Count & Nat:
  Count{high, low} = value
  divide_ten_tail(low, Nat.divmod(high, 10n))

def show_more(shown: String, empty: Bool, next: String -> String) -> String:
  match empty:
    case True{}: shown
    case False{}: next(shown)

def show_digit(result: Count & Nat, rest: String, again: Count -> String -> String) -> String:
  (+quotient, digit) = result
  show_more(SCon{Chr{U32.from_nat(Nat.add(48n, digit))}, rest}, is_zero(quotient), prefix => again(quotient, prefix))

def show_at(fuel: Nat, value: Count, rest: String) -> String:
  match fuel:
    case 0n: rest
    case 1n+k: show_digit(divide_ten(value), rest, q => prefix => show_at(k, q, prefix))

def show(value: Count) -> String:
  show_at(28n, value, "")

def narrow_if(base: Nat, high: Nat, low: Nat, fits: Bool) -> Maybe<&2, Nat>:
  match fits:
    case False{}: None{}
    case True{}: Some{Nat.add(Nat.mul(high, base), low)}

def narrow_at(+base: Nat, count: Count) -> Maybe<&2, Nat>:
  Count{+high, +low} = count
  narrow_if(base, high, low, Bool.and(Nat.is_lt(high, 256n), Nat.is_lt(low, base)))

def to_native(count: Count) -> Maybe<&2, Nat>:
  narrow_at(radix(), count)
