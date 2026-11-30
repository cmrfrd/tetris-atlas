import Base
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigits.bend as DigitProofs
import ./CodecWide.bend as Wide
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./PotentialCount.bend as Order

def add_limit(+quota: Nat) -> {1n+Nat.add(Nat.add(quota, quota), 1n) == Nat.mul(2n, 1n+quota) : Nat}:
  +sum = Nat.add(quota, quota)
  +base : Nat = 1n+quota
  +pair = Nat.add(base, base)
  +product = Nat.mul(2n, base)
  Equal.trans(Nat, 1n+Nat.add(sum, 1n), 2n+sum, product,
    Equal.cong(Nat, Nat, x => 1n+x, Nat.add(sum, 1n), 1n+sum, Sub.add_one(sum)),
    Equal.trans(Nat, 2n+sum, pair, product,
      Equal.cong(Nat, Nat, x => 1n+x, 1n+sum, Nat.add(quota, 1n+quota),
        Equal.sym(Nat, Nat.add(quota, 1n+quota), 1n+sum, A.add_succ(quota, quota))),
      Equal.sym(Nat, product, pair,
        Equal.trans(Nat, product, Nat.add(Nat.add(base, 0n), Nat.add(base, 0n)), pair,
          Wide.mul_left_sum(1n, 1n, base), Equal.trans(Nat, Nat.add(Nat.add(base, 0n), Nat.add(base, 0n)), Nat.add(base, Nat.add(base, 0n)), pair,
            Equal.cong(Nat, Nat, x => Nat.add(x, Nat.add(base, 0n)), Nat.add(base, 0n), base, A.add_zero(base)),
            Equal.cong(Nat, Nat, x => Nat.add(base, x), Nat.add(base, 0n), base, A.add_zero(base)))))))

def limb_limit(+quota: Nat, +a: Nat, +b: Nat, +carry: Nat, a_ok: {Nat.is_le(a, quota) == True{} : Bool},
  b_ok: {Nat.is_le(b, quota) == True{} : Bool}, carry_ok: {Nat.is_le(carry, 1n) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.add(Nat.add(a, b), carry), Nat.mul(2n, 1n+quota)) == True{} : Bool}:
  +sum = Nat.add(a, b)
  +bound = Nat.add(quota, quota)
  A.le_right(1n+Nat.add(sum, carry), 1n+Nat.add(bound, 1n), Nat.mul(2n, 1n+quota), add_limit(quota),
    Order.add_both(sum, bound, carry, 1n, Order.add_both(a, quota, b, quota, a_ok, b_ok), carry_ok))

def pack_sum(+quota: Nat, +fuel: Nat, parts: Nat & Nat,
  next: Nat -> Digits.Number,
  update: @+carry: Nat -> {Nat.is_le(carry, 1n) == True{} : Bool} -> Sub.Valid(1n+quota, 1n+fuel, next(carry)),
  carry_ok: {Nat.is_le(Nat.div.go(parts), 1n) == True{} : Bool},
  low_ok: {Nat.is_le(Nat.mod.go(parts), quota) == True{} : Bool}) ->
  Sub.Valid(1n+quota, 2n+fuel, Digits.link(parts, next)):
  (+carry, low) = parts
  Sub.pack_valid(quota, 1n+fuel, low, next(carry), low_ok, update(carry, carry_ok))

def carry_limb(+quota: Nat, +fuel: Nat, +total: Nat, allowed: {Nat.is_le(1n+total, Nat.mul(2n, 1n+quota)) == True{} : Bool},
  next: Nat -> Digits.Number,
  update: @+carry: Nat -> {Nat.is_le(carry, 1n) == True{} : Bool} -> Sub.Valid(1n+quota, 1n+fuel, next(carry))) ->
  Sub.Valid(1n+quota, 2n+fuel, Digits.link(Nat.divmod(total, 1n+quota), next)):
  pack_sum(quota, fuel, Nat.divmod(total, 1n+quota), next, update,
    DigitProofs.bounded_quotient(1n+quota, 1n, total, Nat.divmod(total, 1n+quota), Wide.division_exact(quota, total), allowed),
    Wide.division_remainder_fits(quota, total))

def extend(+base: Nat, +fuel: Nat, +number: Digits.Number, +valid: Sub.Valid(base, fuel, number)) ->
  Sub.Valid(base, 1n+fuel, number):
  match fuel number:
    case _ Digits.NumberZero{}: {==}
    case 0n Digits.NumberDigit{_, _}: Empty.absurd(Sub.Valid(base, 1n+fuel, number), A.false_true(valid))
    case 1n+k Digits.NumberDigit{+low, +high}:
      +head_ok = Digits.digit_valid_at(base, high, low)
      +tail_ok = Digits.valid_through_at(base, k, high)
      Policy.and_intro(head_ok, Digits.valid_through_at(base, 1n+k, high), E.and_left(head_ok, tail_ok, valid),
        extend(base, k, high, E.and_right(head_ok, tail_ok, valid)))

def extend_by(+extra: Nat, +base: Nat, +fuel: Nat, +number: Digits.Number, valid: Sub.Valid(base, fuel, number)) ->
  Sub.Valid(base, Nat.add(extra, fuel), number):
  match extra:
    case 0n: valid
    case 1n+k: extend(base, Nat.add(k, fuel), number, extend_by(k, base, fuel, number, valid))

def low_fits(+quota: Nat, +fuel: Nat, +low: Nat, +high: Digits.Number,
  valid: Sub.Valid(1n+quota, 1n+fuel, Digits.NumberDigit{low, high})) -> {Nat.is_le(low, quota) == True{} : Bool}:
  DigitProofs.digit_bounded(quota, low, high,
    E.and_left(Digits.digit_valid_at(1n+quota, high, low), Digits.valid_through_at(1n+quota, fuel, high), valid))

def upper_fits(+quota: Nat, +fuel: Nat, +low: Nat, +high: Digits.Number,
  valid: Sub.Valid(1n+quota, 1n+fuel, Digits.NumberDigit{low, high})) -> Sub.Valid(1n+quota, fuel, high):
  E.and_right(Digits.digit_valid_at(1n+quota, high, low), Digits.valid_through_at(1n+quota, fuel, high), valid)

def add_carry_valid(+quota: Nat, +fuel: Nat, +left: Digits.Number, +right: Digits.Number, +carry: Nat,
  +one_ok: {Nat.is_le(1n, quota) == True{} : Bool}, c_ok: {Nat.is_le(carry, 1n) == True{} : Bool},
  +l_ok: Sub.Valid(1n+quota, fuel, left), +r_ok: Sub.Valid(1n+quota, fuel, right)) ->
  Sub.Valid(1n+quota, 1n+fuel, Digits.add_carry(1n+quota, left, right, carry)):
  match fuel left right:
    case n Digits.NumberZero{} Digits.NumberZero{}:
      Sub.single_valid(quota, n, carry, A.le_trans(carry, 1n, quota, c_ok, one_ok))
    case 0n Digits.NumberDigit{_, _} _:
      Empty.absurd(Sub.Valid(1n+quota, 1n+fuel, Digits.add_carry(1n+quota, left, right, carry)), A.false_true(l_ok))
    case 0n Digits.NumberZero{} Digits.NumberDigit{_, _}:
      Empty.absurd(Sub.Valid(1n+quota, 1n+fuel, Digits.add_carry(1n+quota, left, right, carry)), A.false_true(r_ok))
    case 1n+k Digits.NumberZero{} Digits.NumberDigit{+b, +upper}:
      carry_limb(quota, k, Nat.add(b, carry), limb_limit(quota, 0n, b, carry, A.zero_le(quota), low_fits(quota, k, b, upper, r_ok), c_ok),
        next => Digits.add_carry(1n+quota, Digits.NumberZero{}, upper, next),
        +next => next_ok => add_carry_valid(quota, k, Digits.NumberZero{}, upper, next, one_ok, next_ok,
          Sub.zero_valid(1n+quota, k), upper_fits(quota, k, b, upper, r_ok)))
    case 1n+k Digits.NumberDigit{+a, +high} Digits.NumberZero{}:
      +lhs = Nat.add(a, carry)
      +rhs = Nat.add(Nat.add(a, 0n), carry)
      +same = Equal.cong(Nat, Nat, n => Nat.add(n, carry), Nat.add(a, 0n), a, A.add_zero(a))
      +bound = A.le_left(1n+rhs, 1n+lhs, Nat.mul(2n, 1n+quota), Equal.cong(Nat, Nat, n => 1n+n, rhs, lhs, same),
        limb_limit(quota, a, 0n, carry, low_fits(quota, k, a, high, l_ok), A.zero_le(quota), c_ok))
      carry_limb(quota, k, lhs, bound, next => Digits.add_carry(1n+quota, high, Digits.NumberZero{}, next),
        +next => next_ok => add_carry_valid(quota, k, high, Digits.NumberZero{}, next, one_ok, next_ok,
          upper_fits(quota, k, a, high, l_ok), Sub.zero_valid(1n+quota, k)))
    case 1n+k Digits.NumberDigit{+a, +high} Digits.NumberDigit{+b, +upper}:
      +bound = limb_limit(quota, a, b, carry, low_fits(quota, k, a, high, l_ok), low_fits(quota, k, b, upper, r_ok), c_ok)
      carry_limb(quota, k, Nat.add(Nat.add(a, b), carry), bound,
        next => Digits.add_carry(1n+quota, high, upper, next),
        +next => next_ok => add_carry_valid(quota, k, high, upper, next, one_ok, next_ok,
          upper_fits(quota, k, a, high, l_ok), upper_fits(quota, k, b, upper, r_ok)))

def add_valid(+quota: Nat, +fuel: Nat, +left: Digits.Number, +right: Digits.Number, +one_ok: {Nat.is_le(1n, quota) == True{} : Bool},
  l_ok: Sub.Valid(1n+quota, fuel, left), r_ok: Sub.Valid(1n+quota, fuel, right)) ->
  Sub.Valid(1n+quota, 1n+fuel, Digits.add_at(1n+quota, left, right)):
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: Sub.zero_valid(1n+quota, 1n+fuel)
    case Digits.NumberZero{} Digits.NumberDigit{_, _}: extend(1n+quota, fuel, right, r_ok)
    case Digits.NumberDigit{_, _} Digits.NumberZero{}: extend(1n+quota, fuel, left, l_ok)
    case Digits.NumberDigit{_, _} Digits.NumberDigit{_, _}:
      add_carry_valid(quota, fuel, left, right, 0n, one_ok, {==}, l_ok, r_ok)
