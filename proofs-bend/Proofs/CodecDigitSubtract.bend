import Base
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecDigitSubtractLaws.bend as Laws
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Values
import ./CodecWide.bend as Wide
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./Predecessor.bend as Order

def self_conflict(+n: Nat, above: {Nat.is_le(1n+n, n) == True{} : Bool}) -> Empty:
  match n:
    case 0n: A.false_true(above)
    case 1n+k: self_conflict(k, above)

# An admissible amount cannot be both greater than and at most its budget.
def strict_conflict(+left: Nat, +right: Nat, +strict: {Nat.is_le(1n+left, right) == True{} : Bool},
  at_most: {Nat.is_le(right, left) == True{} : Bool}) -> Empty:
  +chain = A.le_trans(1n+left, right, left, strict, at_most)
  self_conflict(left, chain)

def fits_zero(+n: Nat, fit: {Nat.is_le(n, 0n) == True{} : Bool}) -> {n == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: Empty.absurd({1n+k == 0n : Nat}, A.false_true(fit))

def fits_low(+low: Nat, +used: Nat, plain: {Nat.is_lt(low, used) == False{} : Bool}) ->
  {Nat.is_le(used, low) == True{} : Bool}:
  match low used:
    case _ 0n: A.zero_le(low)
    case 0n 1n+k: Equal.sym(Bool, True{}, False{}, plain)
    case 1n+k 1n+r: fits_low(k, r, plain)

def borrow_unit(borrow: Bool) -> Nat:
  match borrow:
    case False{}: 0n
    case True{}: 1n

def Fits(+quota: Nat, +high: Nat, +other: Nat, +low: Nat, +used: Nat) -> Data:
  {Nat.is_le(Wide.join(1n+quota, other, used), Wide.join(1n+quota, high, low)) == True{} : Bool}

def TailFits(+high: Nat, +other: Nat, +borrow: Bool) -> Data:
  {Nat.is_le(Nat.add(other, borrow_unit(borrow)), high) == True{} : Bool}

def add_one(+n: Nat) -> {Nat.add(n, 1n) == 1n+n : Nat}:
  +middle = {1n+Nat.add(n, 0n) : Nat}
  Equal.trans(Nat, Nat.add(n, 1n), middle, 1n+n, A.add_succ(n, 0n),
    Equal.cong(Nat, Nat, v => 1n+v, Nat.add(n, 0n), n, A.add_zero(n)))

def plain_high(+other: Nat, +high: Nat, fits: {Nat.is_le(other, high) == True{} : Bool}) -> TailFits(high, other, False{}):
  %Equal.sym(Nat, Nat.add(other, 0n), other, A.add_zero(other)) : {Nat.is_le(_, high) == True{} : Bool}
  fits

def borrow_high(+other: Nat, +high: Nat, fits: {Nat.is_le(1n+other, high) == True{} : Bool}) -> TailFits(high, other, True{}):
  %Equal.sym(Nat, Nat.add(other, 1n), 1n+other, add_one(other)) : {Nat.is_le(_, high) == True{} : Bool}
  fits

def equal_high_low(+quota: Nat, +high: Nat, +other: Nat, +low: Nat, +used: Nat,
  equal: {high == other : Nat}, fits: Fits(quota, high, other, low, used)) -> {Nat.is_le(used, low) == True{} : Bool}:
  +base = {1n+quota : Nat}
  +weight = Nat.mul(high, base)
  DigitProofs.cancel_limit(weight, used, low,
    A.le_left(Wide.join(base, other, used), Wide.join(base, high, used), Wide.join(base, high, low),
      Equal.cong(Nat, Nat, n => Wide.join(base, n, used), other, high, Equal.sym(Nat, high, other, equal)), fits))

def tail_fits(+order: Cmp, +borrow: Bool, +quota: Nat, +high: Nat, +other: Nat, +low: Nat, +used: Nat,
  comparison: DigitProofs.comparison_evidence(order, high, other), low_ok: {Nat.is_le(low, quota) == True{} : Bool},
  fits: Fits(quota, high, other, low, used), keep: {Nat.is_lt(low, used) == borrow : Bool}) -> TailFits(high, other, borrow):
  match order borrow:
    case LT{} _:
      +base = {1n+quota : Nat}
      Empty.absurd(TailFits(high, other, borrow),
        strict_conflict(Wide.join(base, high, low), Wide.join(base, other, used),
          DigitProofs.packed_less(quota, high, other, low, used, comparison, low_ok), fits))
    case EQ{} False{}:
      plain_high(other, high, A.le_right(other, other, high, Equal.sym(Nat, high, other, comparison), A.le_refl(other)))
    case EQ{} True{}:
      Empty.absurd(TailFits(high, other, True{}), strict_conflict(low, used,
        A.lt_succ_le(low, used, keep), equal_high_low(quota, high, other, low, used, comparison, fits)))
    case GT{} False{}: plain_high(other, high, A.le_trans(other, 1n+other, high, A.le_step(other, other, A.le_refl(other)), comparison))
    case GT{} True{}: borrow_high(other, high, comparison)

def Addback(+base: Nat, +out: Digits.Number, +used: Nat, +original: Nat) -> Data:
  {Nat.add(Values.value(base, out), used) == original : Nat}

def difference(+base: Nat, +out: Digits.Number, +used: Nat, +original: Nat,
  exact: Addback(base, out, used, original)) -> {Values.value(base, out) == Nat.sub(original, used) : Nat}:
  +value = Values.value(base, out)
  %exact : {value == Nat.sub(_, used) : Nat}
  Equal.sym(Nat, Nat.sub(Nat.add(value, used), used), value, A.subtract_added(value, used))

def sum_digit(+base: Nat, +out_low: Nat, +out_top: Digits.Number, +other: Nat, +used: Nat) ->
  Addback(base, Digits.digit(out_low, out_top), Wide.join(base, other, used),
    Wide.join(base, Nat.add(Values.value(base, out_top), other), Nat.add(out_low, used))):
  +value = Values.value(base, out_top)
  %Equal.sym(Nat, Values.value(base, Digits.digit(out_low, out_top)), Wide.join(base, value, out_low),
    DigitProofs.digit_value(base, out_low, out_top)) :
    {Nat.add(_, Wide.join(base, other, used)) == Wide.join(base, Nat.add(value, other), Nat.add(out_low, used)) : Nat}
  Wide.value_sum(base, value, out_low, other, used)

def plain_join(+base: Nat, +low: Nat, +used: Nat, +high: Nat, +other: Nat, +out: Digits.Number,
  low_fits: {Nat.is_le(used, low) == True{} : Bool}, exact: Addback(base, out, Nat.add(other, 0n), high)) ->
  Addback(base, Digits.digit(Nat.sub(low, used), out), Wide.join(base, other, used), Wide.join(base, high, low)):
  +v = Values.value(base, out)
  +lo = Nat.sub(low, used)
  +from = Nat.add(v, other)
  +restore = Wide.sub_restore(low, used, low_fits)
  Equal.trans(Nat, Nat.add(Values.value(base, Digits.digit(lo, out)), Wide.join(base, other, used)),
    Wide.join(base, from, Nat.add(lo, used)), Wide.join(base, high, low), sum_digit(base, lo, out, other, used),
    Wide.join_congr(base, from, high, Nat.add(lo, used), low,
      Equal.trans(Nat, from, Nat.add(v, Nat.add(other, 0n)), high,
        Equal.cong(Nat, Nat, n => Nat.add(v, n), other, Nat.add(other, 0n), Equal.sym(Nat, Nat.add(other, 0n), other, A.add_zero(other))), exact), restore))

def borrowed_join(+base: Nat, +low: Nat, +used: Nat, +high: Nat, +other: Nat, +out: Digits.Number,
  low_fits: {Nat.is_le(used, base) == True{} : Bool}, exact: Addback(base, out, Nat.add(other, 1n), high)) ->
  Addback(base, Digits.digit(Nat.sub(Nat.add(base, low), used), out), Wide.join(base, other, used), Wide.join(base, high, low)):
  +v = Values.value(base, out)
  +upper = Nat.add(v, other)
  +expanded = Nat.add(base, low)
  +lo = Nat.sub(expanded, used)
  +restore = Wide.sub_restore(expanded, used, A.le_trans(used, base, expanded, low_fits, Wide.le_append(base, low)))
  +first = Nat.add(Values.value(base, Digits.digit(lo, out)), Wide.join(base, other, used))
  +second = Wide.join(base, upper, Nat.add(lo, used))
  +third = Wide.join(base, upper, expanded)
  +fourth = Wide.join(base, 1n+upper, low)
  +goal = Wide.join(base, high, low)
  top = Equal.trans(Nat, 1n+upper, Nat.add(v, 1n+other), high,
    Equal.sym(Nat, Nat.add(v, 1n+other), 1n+upper, A.add_succ(v, other)),
    Equal.trans(Nat, Nat.add(v, 1n+other), Nat.add(v, Nat.add(other, 1n)), high,
      Equal.cong(Nat, Nat, n => Nat.add(v, n), 1n+other, Nat.add(other, 1n), Equal.sym(Nat, Nat.add(other, 1n), 1n+other, add_one(other))), exact))
  Equal.trans(Nat, first, second, goal, sum_digit(base, lo, out, other, used),
    Equal.trans(Nat, second, third, goal,
      Equal.cong(Nat, Nat, n => Wide.join(base, upper, n), Nat.add(lo, used), expanded, restore),
      Equal.trans(Nat, third, fourth, goal, Wide.move_digit(base, upper, low),
        Equal.cong(Nat, Nat, n => Wide.join(base, n, low), 1n+upper, high, top))))

def Valid(+base: Nat, +fuel: Nat, +number: Digits.Number) -> Data:
  {Digits.valid_through_at(base, fuel, number) == True{} : Bool}

def Restored(+base: Nat, +fuel: Nat, +out: Digits.Number, +used: Nat, +original: Nat) -> Type:
  Addback(base, out, used, original) & Valid(base, fuel, out)

def zero_valid(+base: Nat, +fuel: Nat) -> Valid(base, fuel, Digits.NumberZero{}):
  match fuel:
    case 0n: {==}
    case 1n+k: {==}

def pack_valid(+quota: Nat, +fuel: Nat, +low: Nat, +high: Digits.Number,
  room: {Nat.is_le(low, quota) == True{} : Bool}, remaining: Valid(1n+quota, fuel, high)) ->
  Valid(1n+quota, 1n+fuel, Digits.digit(low, high)):
  match low high:
    case 0n Digits.NumberZero{}: {==}
    case 1n+k Digits.NumberZero{}:
      Policy.and_intro(Nat.is_lt(1n+k, 1n+quota), Digits.valid_through_at(1n+quota, fuel, Digits.NumberZero{}),
        Order.le_lt(1n+k, quota, room), remaining)
    case low Digits.NumberDigit{head, tail}:
      Policy.and_intro(Nat.is_lt(low, 1n+quota), Digits.valid_through_at(1n+quota, fuel, Digits.NumberDigit{head, tail}),
        Order.le_lt(low, quota, room), remaining)

def subtract_more(+value: Nat, +less: Nat, +more: Nat, order: {Nat.is_le(less, more) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(value, more), Nat.sub(value, less)) == True{} : Bool}:
  match value less more:
    case 0n _ _: {==}
    case 1n+n 0n _: A.sub_le(1n+n, more)
    case 1n+n 1n+r 0n:
      Empty.absurd({Nat.is_le(1n+n, Nat.sub(n, r)) == True{} : Bool}, A.false_true(order))
    case 1n+n 1n+r 1n+s: subtract_more(n, r, s, order)

def borrowed_low(+quota: Nat, +low: Nat, +used: Nat, more: {Nat.is_lt(low, used) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(Nat.add(1n+quota, low), used), quota) == True{} : Bool}:
  +value = Nat.add(1n+quota, low)
  +out = Nat.sub(value, used)
  +mid = Nat.sub(value, 1n+low)
  +same = Equal.trans(Nat, mid, Nat.sub(Nat.add(quota, 1n+low), 1n+low), quota,
    Equal.cong(Nat, Nat, n => Nat.sub(n, 1n+low), value, Nat.add(quota, 1n+low),
      Equal.sym(Nat, Nat.add(quota, 1n+low), value, A.add_succ(quota, low))),
    A.subtract_added(quota, 1n+low))
  A.le_right(out, mid, quota, same, subtract_more(value, 1n+low, used, A.lt_succ_le(low, used, more)))

def checked_limb(+borrow: Bool, +quota: Nat, +fuel: Nat, +low: Nat, +used: Nat, +high: Nat, +other: Nat,
  +out: Digits.Number, +matches: {Nat.is_lt(low, used) == borrow : Bool},
  low_ok: {Nat.is_le(low, quota) == True{} : Bool}, used_ok: {Nat.is_le(used, 1n+quota) == True{} : Bool},
  child: Restored(1n+quota, fuel, out, Nat.add(other, borrow_unit(borrow)), high)) ->
  Restored(1n+quota, 1n+fuel, Digits.subtract_digit(1n+quota, borrow, low, used, _ => out),
    Wide.join(1n+quota, other, used), Wide.join(1n+quota, high, low)):
  match borrow child:
    case False{} child:
      (exact, valid) = child
      +rest = Nat.sub(low, used)
      (plain_join(1n+quota, low, used, high, other, out, fits_low(low, used, matches), exact),
        pack_valid(quota, fuel, rest, out, A.le_trans(rest, low, quota, A.sub_le(low, used), low_ok), valid))
    case True{} child:
      (exact, valid) = child
      (borrowed_join(1n+quota, low, used, high, other, out, used_ok, exact),
        pack_valid(quota, fuel, Nat.sub(Nat.add(1n+quota, low), used), out, borrowed_low(quota, low, used, matches), valid))

def branch(+borrow: Bool, +quota: Nat, +fuel: Nat, +low: Nat, +used: Nat, +high: Nat, +other: Nat,
  next: Nat -> Digits.Number, +matches: {Nat.is_lt(low, used) == borrow : Bool},
  +low_ok: {Nat.is_le(low, quota) == True{} : Bool}, used_ok: {Nat.is_le(used, 1n+quota) == True{} : Bool},
  fit: Fits(quota, high, other, low, used),
  descend: @+carry: Nat -> {Nat.is_le(carry, 1n) == True{} : Bool} ->
    {Nat.is_le(Nat.add(other, carry), high) == True{} : Bool} -> Restored(1n+quota, fuel, next(carry), Nat.add(other, carry), high)) ->
  Restored(1n+quota, 1n+fuel, Digits.subtract_digit(1n+quota, borrow, low, used, next),
    Wide.join(1n+quota, other, used), Wide.join(1n+quota, high, low)):
  match borrow:
    case False{}:
      checked_limb(False{}, quota, fuel, low, used, high, other, next(0n), matches, low_ok, used_ok,
        descend(0n, {==}, tail_fits(Nat.cmp(high, other), False{}, quota, high, other, low, used,
          DigitProofs.natural_evidence(high, other), low_ok, fit, matches)))
    case True{}:
      checked_limb(True{}, quota, fuel, low, used, high, other, next(1n), matches, low_ok, used_ok,
        descend(1n, {==}, tail_fits(Nat.cmp(high, other), True{}, quota, high, other, low, used,
          DigitProofs.natural_evidence(high, other), low_ok, fit, matches)))

def used_fits(+quota: Nat, +low: Nat, +carry: Nat,
  low_ok: {Nat.is_le(low, quota) == True{} : Bool}, carry_ok: {Nat.is_le(carry, 1n) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(low, carry), 1n+quota) == True{} : Bool}:
  +mid = Nat.add(quota, carry)
  A.le_trans(Nat.add(low, carry), mid, 1n+quota, A.add_right(low, quota, carry, low_ok),
    A.le_right(mid, Nat.add(quota, 1n), 1n+quota, add_one(quota), A.add_left(quota, carry, 1n, carry_ok)))

def restore(+fuel: Nat, +quota: Nat, +left: Digits.Number, +right: Digits.Number, +carry: Nat,
  +left_ok: {Digits.valid_through_at(1n+quota, fuel, left) == True{} : Bool},
  +right_ok: {Digits.valid_through_at(1n+quota, fuel, right) == True{} : Bool},
  +carry_ok: {Nat.is_le(carry, 1n) == True{} : Bool},
  +fits: {Nat.is_le(Nat.add(Values.value(1n+quota, right), carry), Values.value(1n+quota, left)) == True{} : Bool}) ->
  Restored(1n+quota, fuel, Digits.subtract_at(1n+quota, left, right, carry), Nat.add(Values.value(1n+quota, right), carry), Values.value(1n+quota, left)):
  match fuel left right:
    case _ Digits.NumberZero{} _:
      (fits_zero(Nat.add(Values.value(1n+quota, right), carry), fits), zero_valid(1n+quota, fuel))
    case 0n Digits.NumberDigit{_, _} _:
      Empty.absurd(Restored(1n+quota, 0n, Digits.subtract_at(1n+quota, left, right, carry), Nat.add(Values.value(1n+quota, right), carry),
        Values.value(1n+quota, left)), A.false_true(left_ok))
    case 1n++k Digits.NumberDigit{+low, +high} Digits.NumberZero{}:
      +base = {1n+quota : Nat}
      +top = Values.value(base, high)
      +valid = Digits.digit_valid_at(base, high, low)
      +more = Digits.valid_through_at(base, k, high)
      branch(Nat.is_lt(low, carry), quota, k, low, carry, top, 0n, c => Digits.subtract_at(base, high, Digits.NumberZero{}, c),
        {==}, DigitProofs.digit_bounded(quota, low, high, E.and_left(valid, more, left_ok)),
        A.le_trans(carry, 1n, base, carry_ok, A.zero_le(quota)), fits,
        +c => c_ok => inside => restore(k, quota, high, Digits.NumberZero{}, c, E.and_right(valid, more, left_ok), zero_valid(base, k), c_ok, inside))
    case 1n++k Digits.NumberDigit{+low, +high} Digits.NumberDigit{+other, +upper}:
      +base = {1n+quota : Nat}
      +top = Values.value(base, high)
      +right_top = Values.value(base, upper)
      +used = Nat.add(other, carry)
      +left_valid = Digits.digit_valid_at(base, high, low)
      +left_more = Digits.valid_through_at(base, k, high)
      +right_valid = Digits.digit_valid_at(base, upper, other)
      +right_more = Digits.valid_through_at(base, k, upper)
      +order = A.add_assoc(Nat.mul(right_top, base), other, carry)
      %Equal.sym(Nat, Nat.add(Wide.join(base, right_top, other), carry), Wide.join(base, right_top, used), order) :
        Restored(base, 1n+k, Digits.spend(base, low, used, c => Digits.subtract_at(base, high, upper, c)), _, Wide.join(base, top, low))
      branch(Nat.is_lt(low, used), quota, k, low, used, top, right_top, c => Digits.subtract_at(base, high, upper, c), {==},
        DigitProofs.digit_bounded(quota, low, high, E.and_left(left_valid, left_more, left_ok)),
        used_fits(quota, other, carry, DigitProofs.digit_bounded(quota, other, upper, E.and_left(right_valid, right_more, right_ok)), carry_ok),
        A.le_left(Nat.add(Wide.join(base, right_top, other), carry), Wide.join(base, right_top, used), Wide.join(base, top, low), order, fits),
        +c => c_ok => inside => restore(k, quota, high, upper, c, E.and_right(left_valid, left_more, left_ok),
          E.and_right(right_valid, right_more, right_ok), c_ok, inside))

def Laws.codec_digits_subtract_exact(quota, fuel, left, right, carry, left_ok, right_ok, carry_ok, fits):
  +base = {1n+quota : Nat}
  +used = Nat.add(Values.value(base, right), carry)
  +original = Values.value(base, left)
  +out = Digits.subtract_at(base, left, right, carry)
  difference(base, out, used, original, Pair.fst(Addback(base, out, used, original), Valid(base, fuel, out),
    restore(fuel, quota, left, right, carry, left_ok, right_ok, carry_ok, fits)))

def Laws.codec_digits_subtract_canonical(quota, fuel, left, right, carry, left_ok, right_ok, carry_ok, fits):
  +base = {1n+quota : Nat}
  +out = Digits.subtract_at(base, left, right, carry)
  Pair.snd(Addback(base, out, Nat.add(Values.value(base, right), carry), Values.value(base, left)), Valid(base, fuel, out),
    restore(fuel, quota, left, right, carry, left_ok, right_ok, carry_ok, fits))

def single_valid(+quota: Nat, +fuel: Nat, +n: Nat, bound: {Nat.is_le(n, quota) == True{} : Bool}) ->
  Valid(1n+quota, 1n+fuel, Digits.single(n)):
  match n:
    case 0n: {==}
    case 1n+k: pack_valid(quota, fuel, 1n+k, Digits.NumberZero{}, bound, zero_valid(1n+quota, fuel))

def pair_valid(+quota: Nat, +fuel: Nat, parts: Nat & Nat,
  high_ok: {Nat.is_le(Nat.div.go(parts), quota) == True{} : Bool},
  low_ok: {Nat.is_le(Nat.mod.go(parts), quota) == True{} : Bool}) ->
  Valid(1n+quota, 2n+fuel, Digits.lift_pair(parts)):
  (+high, +low) = parts
  pack_valid(quota, 1n+fuel, low, Digits.single(high), low_ok, single_valid(quota, fuel, high, high_ok))

def scalar_valid(+quota: Nat, +fuel: Nat, +count: Nat,
  small: {Nat.is_le(1n+count, Nat.mul(1n+quota, 1n+quota)) == True{} : Bool}) ->
  Valid(1n+quota, 2n+fuel, Digits.from_nat_at(1n+quota, count)):
  +base = {1n+quota : Nat}
  pair_valid(quota, fuel, Nat.divmod(count, base),
    DigitProofs.bounded_quotient(base, quota, count, Nat.divmod(count, base), Wide.division_exact(quota, count), small),
    Wide.division_remainder_fits(quota, count))

def finish_subtraction(+base: Nat, +fuel: Nat, +out: Digits.Number, +used: Nat, +original: Nat,
  verified: Restored(base, fuel, out, used, original)) ->
  {Values.value(base, out) == Nat.sub(original, used) : Nat} & Valid(base, fuel, out):
  (exact, canonical) = verified
  (difference(base, out, used, original, exact), canonical)
