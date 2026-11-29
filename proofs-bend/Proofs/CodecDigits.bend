import Base
import ../Examples/RunCodecRowSweepWide.bend as Native
import ./Arithmetic.bend as N
import ./CodecWide.bend as Wide
import ./CodecConvolution.bend as Conv
import ./Equality.bend as E
import ./CodecFactorOrder.bend as Factor
import ./CodecPacked.bend as PackedOrder
import ./CodecPackedLaws.bend as Packed
import ./PotentialCount.bend as Order
import ./CodecDigitsLaws.bend as Laws
import ../Tetris/CodecDigits.bend as Digits

def single_value(+base: Nat, +low: Nat) -> {Laws.value(base, Digits.single(low)) == low : Nat}:
  match low:
    case 0n: {==}
    case 1n+k: {==}

def digit_value(+base: Nat, +low: Nat, +upper: Digits.Number) ->
  {Laws.value(base, Digits.digit(low, upper)) == Wide.join(base, Laws.value(base, upper), low) : Nat}:
  match low upper:
    case 0n Digits.NumberZero{}: {==}
    case 0n Digits.NumberDigit{lower, top}: {==}
    case 1n+k _: {==}

def join_exact(+base: Nat, +above: Nat, +carry: Nat, +low: Nat, +top: Digits.Number,
  exact: {Laws.value(base, top) == Nat.add(above, carry) : Nat}) ->
  {Laws.value(base, Digits.digit(low, top)) ==
    Nat.add(Nat.mul(above, base), Wide.join(base, carry, low)) : Nat}:
  +head = Nat.mul(above, base)
  +tail = Nat.mul(carry, base)
  +u = Laws.value(base, top)
  +sum = Nat.add(above, carry)
  +produce = Wide.join(base, u, low)
  +replaced = Wide.join(base, sum, low)
  Equal.trans(Nat, Laws.value(base, Digits.digit(low, top)), produce, Nat.add(head, Nat.add(tail, low)),
    digit_value(base, low, top),
    Equal.trans(Nat, produce, replaced, Nat.add(head, Nat.add(tail, low)),
      Equal.cong(Nat, Nat, upper => Wide.join(base, upper, low), u, sum, exact),
      Equal.trans(Nat, replaced, Nat.add(Nat.add(head, tail), low), Nat.add(head, Nat.add(tail, low)),
        Equal.cong(Nat, Nat, x => Nat.add(x, low), Nat.mul(sum, base), Nat.add(head, tail), Wide.mul_left_sum(above, carry, base)),
        N.add_assoc(head, tail, low))))

def link_parts(+base: Nat, +above: Nat, parts: Nat & Nat, next: Nat -> Digits.Number,
  exact: @+carry: Nat -> {Laws.value(base, next(carry)) == Nat.add(above, carry) : Nat}) ->
  {Laws.value(base, Digits.link(parts, next)) ==
    Nat.add(Nat.mul(above, base), Wide.collapse(base, parts)) : Nat}:
  (+carry, low) = parts
  join_exact(base, above, carry, low, next(carry), exact(carry))

def link_exact(+quota: Nat, +limb: Nat, +above: Nat, next: Nat -> Digits.Number,
  exact: @+carry: Nat -> {Laws.value(1n+quota, next(carry)) == Nat.add(above, carry) : Nat}) ->
  {Laws.value(1n+quota, Digits.link(Nat.divmod(limb, 1n+quota), next)) == Nat.add(Nat.mul(above, 1n+quota), limb) : Nat}:
  +base = {1n+quota : Nat}
  %Wide.division_exact(quota, limb) :
    {Laws.value(base, Digits.link(Nat.divmod(limb, base), next)) == Nat.add(Nat.mul(above, base), _) : Nat}
  link_parts(base, above, Nat.divmod(limb, base), next, exact)

def reorder_add(+base: Nat, +a: Nat, +b: Nat, +x: Nat, +y: Nat, +carry: Nat) ->
  {Nat.add(Nat.mul(Nat.add(a, b), base), Nat.add(Nat.add(x, y), carry)) ==
    Nat.add(Nat.add(Wide.join(base, a, x), Wide.join(base, b, y)), carry) : Nat}:
  +left = Nat.mul(a, base)
  +right = Nat.mul(b, base)
  +lo = Nat.add(x, y)
  +hi = Nat.add(left, right)
  +want = Nat.add(Nat.add(left, x), Nat.add(right, y))
  +combined = Nat.mul(Nat.add(a, b), base)
  Equal.trans(Nat, Nat.add(combined, Nat.add(lo, carry)), Nat.add(hi, Nat.add(lo, carry)), Nat.add(want, carry),
    Equal.cong(Nat, Nat, v => Nat.add(v, Nat.add(lo, carry)), combined, hi, Wide.mul_left_sum(a, b, base)),
    Equal.trans(Nat, Nat.add(hi, Nat.add(lo, carry)), Nat.add(Nat.add(hi, lo), carry), Nat.add(want, carry),
      Equal.sym(Nat, Nat.add(Nat.add(hi, lo), carry), Nat.add(hi, Nat.add(lo, carry)), N.add_assoc(hi, lo, carry)),
      Equal.cong(Nat, Nat, v => Nat.add(v, carry), Nat.add(hi, lo), want, N.regroup(left, right, x, y))))

def add_exact(+quota: Nat, +left: Digits.Number, +right: Digits.Number, +carry: Nat) ->
  {Laws.value(1n+quota, Digits.add_carry(1n+quota, left, right, carry)) ==
    Nat.add(Nat.add(Laws.value(1n+quota, left), Laws.value(1n+quota, right)), carry) : Nat}:
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: single_value(1n+quota, carry)
    case Digits.NumberZero{} Digits.NumberDigit{+low, +upper}:
      +base = {1n+quota : Nat}
      +top = Laws.value(base, upper)
      +limb = Nat.add(low, carry)
      +weight = Nat.mul(top, base)
      go : Nat -> Digits.Number = c => Digits.add_carry(base, Digits.NumberZero{}, upper, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(weight, limb),
        Nat.add(Nat.add(weight, low), carry),
        link_exact(quota, limb, top, go, +c => add_exact(quota, Digits.NumberZero{}, upper, c)),
        Equal.sym(Nat, Nat.add(Nat.add(weight, low), carry), Nat.add(weight, limb), N.add_assoc(weight, low, carry)))
    case Digits.NumberDigit{+low, +upper} Digits.NumberZero{}:
      +base = {1n+quota : Nat}
      +top = Laws.value(base, upper)
      +both = Nat.add(top, 0n)
      +weight = Nat.mul(both, base)
      +limb = Nat.add(low, carry)
      go : Nat -> Digits.Number = c => Digits.add_carry(base, upper, Digits.NumberZero{}, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(weight, limb),
        Nat.add(Nat.add(Wide.join(base, top, low), 0n), carry),
        link_exact(quota, limb, both, go, +c => add_exact(quota, upper, Digits.NumberZero{}, c)),
        Equal.trans(Nat, Nat.add(weight, limb), Nat.add(weight, Nat.add(Nat.add(low, 0n), carry)),
          Nat.add(Nat.add(Wide.join(base, top, low), 0n), carry),
          Equal.cong(Nat, Nat, x => Nat.add(weight, Nat.add(x, carry)), low, Nat.add(low, 0n),
            Equal.sym(Nat, Nat.add(low, 0n), low, N.add_zero(low))),
          reorder_add(base, top, 0n, low, 0n, carry)))
    case Digits.NumberDigit{+a, +left} Digits.NumberDigit{+b, +right}:
      +base = {1n+quota : Nat}
      +x = Laws.value(base, left)
      +y = Laws.value(base, right)
      +top = Nat.add(x, y)
      +limb = Nat.add(Nat.add(a, b), carry)
      go : Nat -> Digits.Number = c => Digits.add_carry(base, left, right, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(Nat.mul(top, base), limb),
        Nat.add(Nat.add(Wide.join(base, x, a), Wide.join(base, y, b)), carry),
        link_exact(quota, limb, top, go, +c => add_exact(quota, left, right, c)),
        reorder_add(base, x, y, a, b, carry))

def Laws.codec_digits_add_exact(quota, left, right):
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: {==}
    case Digits.NumberZero{} Digits.NumberDigit{low, high}: {==}
    case Digits.NumberDigit{+low, +high} Digits.NumberZero{}:
      +value = Laws.value(1n+quota, Digits.NumberDigit{low, high})
      Equal.sym(Nat, Nat.add(value, 0n), value, N.add_zero(value))
    case Digits.NumberDigit{+x, +a} Digits.NumberDigit{+y, +b}:
      +base = {1n+quota : Nat}
      +left = {Digits.NumberDigit{x, a} : Digits.Number}
      +right = {Digits.NumberDigit{y, b} : Digits.Number}
      +sum = Nat.add(Laws.value(base, left), Laws.value(base, right))
      Equal.trans(Nat, Laws.value(base, Digits.add_at(base, left, right)), Nat.add(sum, 0n), sum,
        add_exact(quota, left, right, 0n), N.add_zero(sum))

def reorder_scale(+base: Nat, +factor: Nat, +top: Nat, +low: Nat, +carry: Nat) ->
  {Nat.add(Nat.mul(Nat.mul(factor, top), base), Nat.add(Nat.mul(factor, low), carry)) ==
    Nat.add(Nat.mul(factor, Wide.join(base, top, low)), carry) : Nat}:
  +a = Nat.mul(Nat.mul(factor, top), base)
  +x = Nat.mul(factor, Nat.mul(top, base))
  +y = Nat.mul(factor, low)
  +want = Nat.mul(factor, Wide.join(base, top, low))
  Equal.trans(Nat, Nat.add(a, Nat.add(y, carry)), Nat.add(x, Nat.add(y, carry)), Nat.add(want, carry),
    Equal.cong(Nat, Nat, t => Nat.add(t, Nat.add(y, carry)), a, x, Wide.mul_assoc(factor, top, base)),
    Equal.trans(Nat, Nat.add(x, Nat.add(y, carry)), Nat.add(Nat.add(x, y), carry), Nat.add(want, carry),
      Equal.sym(Nat, Nat.add(Nat.add(x, y), carry), Nat.add(x, Nat.add(y, carry)), N.add_assoc(x, y, carry)),
      Equal.cong(Nat, Nat, t => Nat.add(t, carry), Nat.add(x, y), want,
        Equal.sym(Nat, want, Nat.add(x, y), Wide.mul_right_sum(factor, Nat.mul(top, base), low)))))

def scale_exact(+quota: Nat, +factor: Nat, +value: Digits.Number, +carry: Nat) ->
  {Laws.value(1n+quota, Digits.scale_carry(1n+quota, factor, value, carry)) ==
    Nat.add(Nat.mul(factor, Laws.value(1n+quota, value)), carry) : Nat}:
  match value:
    case Digits.NumberZero{}:
      %Equal.sym(Nat, Nat.mul(factor, 0n), 0n, Conv.mul_zero(factor)) : {Laws.value(1n+quota, Digits.single(carry)) == Nat.add(_, carry) : Nat}
      single_value(1n+quota, carry)
    case Digits.NumberDigit{+low, +above}:
      +base = {1n+quota : Nat}
      +top = Laws.value(base, above)
      +scaled = Nat.mul(factor, top)
      +limb = Nat.add(Nat.mul(factor, low), carry)
      go : Nat -> Digits.Number = c => Digits.scale_carry(base, factor, above, c)
      Equal.trans(Nat, Laws.value(base, Digits.link(Nat.divmod(limb, base), go)), Nat.add(Nat.mul(scaled, base), limb),
        Nat.add(Nat.mul(factor, Wide.join(base, top, low)), carry),
        link_exact(quota, limb, scaled, go, +c => scale_exact(quota, factor, above, c)),
        reorder_scale(base, factor, top, low, carry))

def Laws.codec_digits_scale_exact(quota, factor, number):
  match factor:
    case 0n: {==}
    case 1n:
      +value = Laws.value(1n+quota, number)
      Equal.sym(Nat, Nat.add(value, 0n), value, N.add_zero(value))
    case 2n++k:
      +base = {1n+quota : Nat}
      +scaled = Nat.mul(2n+k, Laws.value(base, number))
      Equal.trans(Nat, Laws.value(base, Digits.scale_at(base, 2n+k, number)), Nat.add(scaled, 0n), scaled,
        scale_exact(quota, 2n+k, number, 0n), N.add_zero(scaled))

def joined_parts(+lower_base: Nat, +upper_base: Nat, +lower: Nat, upper: Nat & Nat) ->
  {Wide.collapse(Nat.mul(upper_base, lower_base), Digits.join_scaled(lower_base, lower, upper)) ==
    Wide.join(lower_base, Wide.collapse(upper_base, upper), lower) : Nat}:
  (+carry, +high) = upper
  +big = Nat.mul(carry, upper_base)
  +a = Nat.mul(big, lower_base)
  +b = Nat.mul(high, lower_base)
  +want = Wide.join(lower_base, Wide.join(upper_base, carry, high), lower)
  %Wide.mul_assoc(carry, upper_base, lower_base) : {Nat.add(_, Nat.add(b, lower)) == want : Nat}
  %N.add_assoc(a, b, lower) : {_ == want : Nat}
  %Wide.mul_left_sum(big, high, lower_base) : {Nat.add(_, lower) == want : Nat}
  {==}

def exact_join(+base: Nat, +product: Nat, +carry: Nat, +low: Nat) ->
  {Wide.join(base, Nat.add(product, carry), low) == Nat.add(Nat.mul(product, base), Wide.join(base, carry, low)) : Nat}:
  %N.add_assoc(Nat.mul(product, base), Nat.mul(carry, base), low) : {Wide.join(base, Nat.add(product, carry), low) == _ : Nat}
  %Wide.mul_left_sum(product, carry, base) : {Wide.join(base, Nat.add(product, carry), low) == Nat.add(_, low) : Nat}
  {==}

def checked_upper(+lower_base: Nat, +upper_quota: Nat, +factor: Nat, +high: Nat, lower: Nat & Nat) ->
  {Wide.collapse(Nat.mul(1n+upper_quota, lower_base), Digits.scale_upper(lower_base, 1n+upper_quota, factor, high, lower)) ==
    Nat.add(Nat.mul(Nat.mul(factor, high), lower_base), Wide.collapse(lower_base, lower)) : Nat}:
  (+carry, +low) = lower
  +base = {1n+upper_quota : Nat}
  +product = Nat.mul(factor, high)
  +sum = Nat.add(product, carry)
  +collapse = Wide.collapse(base, Nat.divmod(sum, base))
  +result = Wide.collapse(Nat.mul(base, lower_base), Digits.scale_upper(lower_base, base, factor, high, (carry, low)))
  +target = Nat.add(Nat.mul(product, lower_base), Wide.join(lower_base, carry, low))
  Equal.trans(Nat, result, Wide.join(lower_base, collapse, low), target, joined_parts(lower_base, base, low, Nat.divmod(sum, base)),
    Equal.trans(Nat, Wide.join(lower_base, collapse, low), Wide.join(lower_base, sum, low), target,
      Equal.cong(Nat, Nat, high => Wide.join(lower_base, high, low), collapse, sum, Wide.division_exact(upper_quota, sum)),
      exact_join(lower_base, product, carry, low)))

def checked_split(+lower_quota: Nat, +upper_quota: Nat, +factor: Nat, +carry: Nat, digit: Nat & Nat) ->
  {Wide.collapse(Nat.mul(1n+upper_quota, 1n+lower_quota),
      Digits.scale_split(1n+lower_quota, 1n+upper_quota, factor, carry, digit)) ==
    Nat.add(Nat.mul(factor, Wide.collapse(1n+lower_quota, digit)), carry) : Nat}:
  (+high, +low) = digit
  +a = {1n+lower_quota : Nat}
  +b = {1n+upper_quota : Nat}
  +sum = Nat.add(Nat.mul(factor, low), carry)
  +result = Wide.collapse(Nat.mul(b, a), Digits.scale_split(a, b, factor, carry, (high, low)))
  +value = Nat.add(Nat.mul(Nat.mul(factor, high), a), sum)
  first = checked_upper(a, upper_quota, factor, high, Nat.divmod(sum, a))
  Equal.trans(Nat, result, value, Nat.add(Nat.mul(factor, Wide.join(a, high, low)), carry),
    Equal.trans(Nat, result, Nat.add(Nat.mul(Nat.mul(factor, high), a), Wide.collapse(a, Nat.divmod(sum, a))), value,
      first, Equal.cong(Nat, Nat, n => Nat.add(Nat.mul(Nat.mul(factor, high), a), n),
        Wide.collapse(a, Nat.divmod(sum, a)), sum, Wide.division_exact(lower_quota, sum))),
    reorder_scale(a, factor, high, low, carry))

def Laws.codec_digits_partitioned_product_exact(lower_quota, upper_quota, factor, digit, carry):
  +a = {1n+lower_quota : Nat}
  +b = {1n+upper_quota : Nat}
  +joined = Wide.collapse(a, Nat.divmod(digit, a))
  Equal.trans(Nat, Wide.collapse(Nat.mul(b, a), Digits.scale_partitioned(a, b, factor, carry, digit)),
    Nat.add(Nat.mul(factor, joined), carry), Nat.add(Nat.mul(factor, digit), carry),
    checked_split(lower_quota, upper_quota, factor, carry, Nat.divmod(digit, a)),
    Equal.cong(Nat, Nat, n => Nat.add(Nat.mul(factor, n), carry), joined, digit, Wide.division_exact(lower_quota, digit)))

def combined_quota(+lower: Nat, upper: Nat) -> Nat:
  Nat.add(lower, Nat.mul(upper, 1n+lower))

def joined_bound(+lower_quota: Nat, +upper_quota: Nat, +low: Nat, +high: Nat,
  low_ok: {Nat.is_le(low, lower_quota) == True{} : Bool}, high_ok: {Nat.is_le(high, upper_quota) == True{} : Bool}) ->
  {Nat.is_le(Wide.join(1n+lower_quota, high, low), combined_quota(lower_quota, upper_quota)) == True{} : Bool}:
  +base = {1n+lower_quota : Nat}
  +max_high = Nat.mul(upper_quota, base)
  %N.add_comm(max_high, lower_quota) : {Nat.is_le(Wide.join(base, high, low), _) == True{} : Bool}
  Order.add_both(Nat.mul(high, base), max_high, low, lower_quota, PackedOrder.mul_right(high, upper_quota, base, high_ok), low_ok)

def joined_offset_fits(+lower_quota: Nat, +upper_quota: Nat, +low: Nat, upper: Nat & Nat,
  low_ok: {Nat.is_le(low, lower_quota) == True{} : Bool}, high_ok: {Nat.is_le(Nat.mod.go(upper), upper_quota) == True{} : Bool}) ->
  {Nat.is_le(Nat.mod.go(Digits.join_scaled(1n+lower_quota, low, upper)), combined_quota(lower_quota, upper_quota)) == True{} : Bool}:
  (carry, high) = upper
  joined_bound(lower_quota, upper_quota, low, high, low_ok, high_ok)

def upper_offset_fits(+lower_quota: Nat, +upper_quota: Nat, +factor: Nat, +high: Nat, lower: Nat & Nat,
  low_ok: {Nat.is_le(Nat.mod.go(lower), lower_quota) == True{} : Bool}) ->
  {Nat.is_le(Nat.mod.go(Digits.scale_upper(1n+lower_quota, 1n+upper_quota, factor, high, lower)),
    combined_quota(lower_quota, upper_quota)) == True{} : Bool}:
  (+carry, low) = lower
  +sum = Nat.add(Nat.mul(factor, high), carry)
  joined_offset_fits(lower_quota, upper_quota, low, Nat.divmod(sum, 1n+upper_quota), low_ok,
    Wide.division_remainder_fits(upper_quota, sum))

def split_offset_fits(+lower_quota: Nat, +upper_quota: Nat, +factor: Nat, +carry: Nat, digit: Nat & Nat) ->
  {Nat.is_le(Nat.mod.go(Digits.scale_split(1n+lower_quota, 1n+upper_quota, factor, carry, digit)),
    combined_quota(lower_quota, upper_quota)) == True{} : Bool}:
  (high, +low) = digit
  +sum = Nat.add(Nat.mul(factor, low), carry)
  upper_offset_fits(lower_quota, upper_quota, factor, high, Nat.divmod(sum, 1n+lower_quota),
    Wide.division_remainder_fits(lower_quota, sum))

def split_repacked(+quota: Nat, parts: Nat & Nat, fits: {Nat.is_le(Nat.mod.go(parts), quota) == True{} : Bool}) ->
  {Nat.divmod(Wide.collapse(1n+quota, parts), 1n+quota) == parts : Nat & Nat}:
  (high, low) = parts
  Packed.codec_packed_links_exact(quota, low, high, fits)

def Laws.codec_digits_partitioned_pair_exact(lower_quota, upper_quota, factor, digit, carry):
  +a = {1n+lower_quota : Nat}
  +b = {1n+upper_quota : Nat}
  +base = Nat.mul(b, a)
  +sum = Nat.add(Nat.mul(factor, digit), carry)
  +value = Wide.collapse(base, Digits.scale_partitioned(a, b, factor, carry, digit))
  Equal.trans(Nat & Nat, Digits.scale_partitioned(a, b, factor, carry, digit), Nat.divmod(value, base), Nat.divmod(sum, base),
    Equal.sym(Nat & Nat, Nat.divmod(value, base), Digits.scale_partitioned(a, b, factor, carry, digit),
      split_repacked(combined_quota(lower_quota, upper_quota), Digits.scale_partitioned(a, b, factor, carry, digit),
        split_offset_fits(lower_quota, upper_quota, factor, carry, Nat.divmod(digit, a)))),
    Equal.cong(Nat, Nat & Nat, n => Nat.divmod(n, base), value, sum,
      Laws.codec_digits_partitioned_product_exact(lower_quota, upper_quota, factor, digit, carry)))

def expand_digit_limit(+factor: Nat, +quota: Nat) ->
  {Nat.add(Nat.mul(factor, quota), factor) == Nat.mul(factor, 1n+quota) : Nat}:
  +product = Nat.mul(factor, quota)
  +unit = Nat.mul(factor, 1n)
  +limit = Nat.mul(factor, 1n+quota)
  Equal.trans(Nat, Nat.add(product, factor), Nat.add(factor, product), limit, N.add_comm(product, factor),
    Equal.trans(Nat, Nat.add(factor, product), Nat.add(unit, product), limit,
      Equal.cong(Nat, Nat, n => Nat.add(n, product), factor, unit, Equal.sym(Nat, unit, factor, Factor.mul_one(factor))),
      Equal.sym(Nat, limit, Nat.add(unit, product), Wide.mul_right_sum(factor, 1n, quota))))

def Laws.codec_digits_partial_product_bounded(quota, factor_tail, digit, carry, digit_ok, carry_ok):
  +factor = {1n+factor_tail : Nat}
  +product = Nat.mul(factor, digit)
  +limit = Nat.mul(factor, quota)
  %expand_digit_limit(factor, quota) : {Nat.is_le(1n+Nat.add(product, carry), _) == True{} : Bool}
  %N.add_succ(product, carry) : {Nat.is_le(_, Nat.add(limit, factor)) == True{} : Bool}
  Order.add_both(product, limit, 1n+carry, factor, Wide.mul_fixed(factor, digit, quota, digit_ok), carry_ok)

def cancel_limit(+base: Nat, +x: Nat, +y: Nat, bound: {Nat.is_le(Nat.add(base, x), Nat.add(base, y)) == True{} : Bool}) ->
  {Nat.is_le(x, y) == True{} : Bool}:
  match base:
    case 0n: bound
    case 1n+k: cancel_limit(k, x, y, bound)

def strip_quotient(+base: Nat, +q: Nat, +r: Nat, +limit: Nat,
  fits: {Nat.is_le(1n+Wide.join(base, 1n+q, r), Nat.add(base, limit)) == True{} : Bool}) ->
  {Nat.is_le(1n+Wide.join(base, q, r), limit) == True{} : Bool}:
  +product = Nat.mul(q, base)
  +joined = Nat.add(product, r)
  +before = {1n+Wide.join(base, 1n+q, r) : Nat}
  +after = Nat.add(base, 1n+joined)
  related = Equal.trans(Nat, before, 1n+Nat.add(base, joined), after,
    Equal.cong(Nat, Nat, n => 1n+n, Nat.add(Nat.add(base, product), r), Nat.add(base, joined), N.add_assoc(base, product, r)),
    Equal.sym(Nat, after, 1n+Nat.add(base, joined), N.add_succ(base, joined)))
  cancel_limit(base, 1n+joined, limit, N.le_left(before, after, Nat.add(base, limit), related, fits))

def quotient_limit(+base: Nat, +factor_tail: Nat, +q: Nat, +r: Nat,
  fits: {Nat.is_le(1n+Wide.join(base, q, r), Nat.mul(1n+factor_tail, base)) == True{} : Bool}) ->
  {Nat.is_le(q, factor_tail) == True{} : Bool}:
  match factor_tail q:
    case f 0n: N.zero_le(f)
    case 0n 1n+k: Empty.absurd({Nat.is_le(1n+k, 0n) == True{} : Bool}, N.false_true(strip_quotient(base, k, r, 0n, fits)))
    case 1n+f 1n+k: quotient_limit(base, f, k, r, strip_quotient(base, k, r, Nat.mul(1n+f, base), fits))

def bounded_quotient(+base: Nat, +factor_tail: Nat, +product: Nat, parts: Nat & Nat,
  exact: {Wide.collapse(base, parts) == product : Nat},
  fits: {Nat.is_le(1n+product, Nat.mul(1n+factor_tail, base)) == True{} : Bool}) ->
  {Nat.is_le(Nat.div.go(parts), factor_tail) == True{} : Bool}:
  (+q, +r) = parts
  +limit = Nat.mul(1n+factor_tail, base)
  quotient_limit(base, factor_tail, q, r, N.le_left(1n+product, 1n+Wide.join(base, q, r), limit,
    Equal.cong(Nat, Nat, n => 1n+n, product, Wide.join(base, q, r), Equal.sym(Nat, Wide.join(base, q, r), product, exact)), fits))

def Laws.codec_digits_partial_carry_fits(quota, factor_tail, digit, carry, digit_ok, carry_ok):
  +base = {1n+quota : Nat}
  +product = Nat.add(Nat.mul(1n+factor_tail, digit), carry)
  bounded_quotient(base, factor_tail, product, Nat.divmod(product, base), Wide.division_exact(quota, product),
    Laws.codec_digits_partial_product_bounded(quota, factor_tail, digit, carry, digit_ok, carry_ok))

def equal_tail(+a: Nat, +b: Nat, +factor: Nat, +above: Digits.Number, parts: Nat & Nat,
  same: @+next: Nat -> {Digits.scale_partitioned_carry(a, b, factor, above, next) ==
    Digits.scale_carry(Nat.mul(b, a), factor, above, next) : Digits.Number}) ->
  {Digits.link(parts, next => Digits.scale_partitioned_carry(a, b, factor, above, next)) ==
    Digits.link(parts, next => Digits.scale_carry(Nat.mul(b, a), factor, above, next)) : Digits.Number}:
  (+next, low) = parts
  Equal.cong(Digits.Number, Digits.Number, rest => Digits.digit(low, rest),
    Digits.scale_partitioned_carry(a, b, factor, above, next), Digits.scale_carry(Nat.mul(b, a), factor, above, next), same(next))

def partitioned_chain_exact(+lower_quota: Nat, +upper_quota: Nat, +factor: Nat, +number: Digits.Number, +carry: Nat) ->
  {Digits.scale_partitioned_carry(1n+lower_quota, 1n+upper_quota, factor, number, carry) ==
    Digits.scale_carry(Nat.mul(1n+upper_quota, 1n+lower_quota), factor, number, carry) : Digits.Number}:
  match number:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{+low, +above}:
      +a = {1n+lower_quota : Nat}
      +b = {1n+upper_quota : Nat}
      +base = Nat.mul(b, a)
      +product = Nat.add(Nat.mul(factor, low), carry)
      Equal.trans(Digits.Number, Digits.scale_partitioned_carry(a, b, factor, Digits.NumberDigit{low, above}, carry),
        Digits.link(Nat.divmod(product, base), next => Digits.scale_partitioned_carry(a, b, factor, above, next)),
        Digits.scale_carry(base, factor, Digits.NumberDigit{low, above}, carry),
        Equal.cong(Nat & Nat, Digits.Number, parts => Digits.link(parts, next => Digits.scale_partitioned_carry(a, b, factor, above, next)),
          Digits.scale_partitioned(a, b, factor, carry, low), Nat.divmod(product, base),
          Laws.codec_digits_partitioned_pair_exact(lower_quota, upper_quota, factor, low, carry)),
        equal_tail(a, b, factor, above, Nat.divmod(product, base),
          +next => partitioned_chain_exact(lower_quota, upper_quota, factor, above, next)))

def branch_exact(direct: Bool, +lower_quota: Nat, +upper_quota: Nat, +factor: Nat, +number: Digits.Number) ->
  {Digits.scale_weight_by(direct, lower_quota, upper_quota, factor, number) ==
    Digits.scale_carry(Nat.mul(1n+upper_quota, 1n+lower_quota), factor, number, 0n) : Digits.Number}:
  match direct:
    case True{}: {==}
    case False{}: partitioned_chain_exact(lower_quota, upper_quota, factor, number, 0n)

def Laws.codec_digits_scale_weight_exact(lower_quota, upper_quota, factor, number):
  match factor:
    case 0n: {==}
    case 1n: {==}
    case 2n++k: branch_exact(Nat.is_le(2n+k, 2048n), lower_quota, upper_quota, 2n+k, number)

def partitioned_carry_fits(+lower_quota: Nat, +upper_quota: Nat, +factor_tail: Nat, +digit: Nat, +carry: Nat,
  digit_ok: {Nat.is_le(digit, combined_quota(lower_quota, upper_quota)) == True{} : Bool},
  carry_ok: {Nat.is_le(carry, factor_tail) == True{} : Bool}) ->
  {Nat.is_le(Nat.div.go(Digits.scale_partitioned(1n+lower_quota, 1n+upper_quota, 1n+factor_tail, carry, digit)), factor_tail) == True{} : Bool}:
  +factor = {1n+factor_tail : Nat}
  +a = {1n+lower_quota : Nat}
  +b = {1n+upper_quota : Nat}
  +product = Nat.add(Nat.mul(factor, digit), carry)
  %Equal.cong(Nat & Nat, Nat, Nat.div.go, Nat.divmod(product, Nat.mul(b, a)), Digits.scale_partitioned(a, b, factor, carry, digit),
    Equal.sym(Nat & Nat, Digits.scale_partitioned(a, b, factor, carry, digit), Nat.divmod(product, Nat.mul(b, a)),
      Laws.codec_digits_partitioned_pair_exact(lower_quota, upper_quota, factor, digit, carry))) :
    {Nat.is_le(_, factor_tail) == True{} : Bool}
  Laws.codec_digits_partial_carry_fits(combined_quota(lower_quota, upper_quota), factor_tail, digit, carry, digit_ok, carry_ok)

def Laws.codec_digits_partitioned_products_fit(lower_quota, upper_quota, factor_tail, digit, carry, digit_ok, carry_ok):
  +base = {1n+lower_quota : Nat}
  +low = Nat.mod(digit, base)
  +high = Nat.div(digit, base)
  +lower_product = Laws.lower_product(base, 1n+factor_tail, digit, carry)
  +next = Nat.div(lower_product, base)
  +low_ok = Wide.division_remainder_fits(lower_quota, digit)
  high_ok = bounded_quotient(base, upper_quota, digit, Nat.divmod(digit, base), Wide.division_exact(lower_quota, digit), digit_ok)
  next_ok = Laws.codec_digits_partial_carry_fits(lower_quota, factor_tail, low, carry, low_ok, carry_ok)
  (Laws.codec_digits_partial_product_bounded(lower_quota, factor_tail, low, carry, low_ok, carry_ok),
    (Laws.codec_digits_partial_product_bounded(upper_quota, factor_tail, high, next, high_ok, next_ok),
      partitioned_carry_fits(lower_quota, upper_quota, factor_tail, digit, carry, digit_ok, carry_ok)))


def comparison_evidence(order: Cmp, +left: Nat, +right: Nat) -> Type:
  match order:
    case LT{}: {Nat.is_le(1n+left, right) == True{} : Bool}
    case EQ{}: {left == right : Nat}
    case GT{}: {Nat.is_le(1n+right, left) == True{} : Bool}

def raise_evidence(+order: Cmp, +left: Nat, +right: Nat, proof: comparison_evidence(order, left, right)) ->
  comparison_evidence(order, 1n+left, 1n+right):
  match order:
    case LT{}: proof
    case EQ{}: Equal.cong(Nat, Nat, x => 1n+x, left, right, proof)
    case GT{}: proof

def natural_evidence(+left: Nat, +right: Nat) -> comparison_evidence(Nat.cmp(left, right), left, right):
  match left right:
    case 0n 0n: {==}
    case 0n 1n+k: N.zero_le(k)
    case 1n+k 0n: N.zero_le(k)
    case 1n++a 1n++b: raise_evidence(Nat.cmp(a, b), a, b, natural_evidence(a, b))

def compare_step_up(+left: Nat, +right: Nat, less: {Nat.is_le(1n+left, right) == True{} : Bool}) ->
  {Nat.cmp(left, right) == LT{} : Cmp}:
  match left right:
    case 0n 1n+k: {==}
    case 1n+a 1n+b: compare_step_up(a, b, less)
    case a 0n: Empty.absurd({Nat.cmp(a, 0n) == LT{} : Cmp}, N.false_true(less))

def compare_step_down(+left: Nat, +right: Nat, less: {Nat.is_le(1n+right, left) == True{} : Bool}) ->
  {Nat.cmp(left, right) == GT{} : Cmp}:
  match left right:
    case 1n+k 0n: {==}
    case 1n+a 1n+b: compare_step_down(a, b, less)
    case 0n b: Empty.absurd({Nat.cmp(0n, b) == GT{} : Cmp}, N.false_true(less))

def shared_prefix_cmp(+prefix: Nat, +left: Nat, +right: Nat) ->
  {Nat.cmp(left, right) == Nat.cmp(Nat.add(prefix, left), Nat.add(prefix, right)) : Cmp}:
  match prefix:
    case 0n: {==}
    case 1n+k: shared_prefix_cmp(k, left, right)

def below_next_high(+quota: Nat, +high: Nat, +low: Nat, fits: {Nat.is_le(low, quota) == True{} : Bool}) ->
  {Nat.is_le(1n+Wide.join(1n+quota, high, low), Nat.mul(1n+high, 1n+quota)) == True{} : Bool}:
  +base = {1n+quota : Nat}
  +prefix = Nat.mul(high, base)
  +a = Nat.add(prefix, 1n+low)
  +b = {1n+Nat.add(prefix, low) : Nat}
  +c = Nat.add(prefix, base)
  +d = Nat.add(base, prefix)
  N.le_right(b, c, d, N.add_comm(prefix, base),
    N.le_left(a, b, c, N.add_succ(prefix, low), Order.add_left(prefix, 1n+low, base, fits)))

def packed_less(+quota: Nat, +left_high: Nat, +right_high: Nat, +left_low: Nat, +right_low: Nat,
  high_less: {Nat.is_le(1n+left_high, right_high) == True{} : Bool}, low_ok: {Nat.is_le(left_low, quota) == True{} : Bool}) ->
  {Nat.is_le(1n+Wide.join(1n+quota, left_high, left_low), Wide.join(1n+quota, right_high, right_low)) == True{} : Bool}:
  +base = {1n+quota : Nat}
  +prefix = Nat.mul(right_high, base)
  +a = {1n+Wide.join(base, left_high, left_low) : Nat}
  +b = Nat.mul(1n+left_high, base)
  N.le_trans(a, b, Wide.join(base, right_high, right_low), below_next_high(quota, left_high, left_low, low_ok),
    N.le_trans(b, prefix, Nat.add(prefix, right_low), PackedOrder.mul_right(1n+left_high, right_high, base, high_less),
      Wide.le_append(prefix, right_low)))

def compare_packed(+order: Cmp, +quota: Nat, +left_high: Nat, +right_high: Nat, +left_low: Nat, +right_low: Nat,
  high_order: comparison_evidence(order, left_high, right_high),
  left_ok: {Nat.is_le(left_low, quota) == True{} : Bool}, right_ok: {Nat.is_le(right_low, quota) == True{} : Bool}) ->
  {Digits.low_order(order, left_low, right_low) ==
    Nat.cmp(Wide.join(1n+quota, left_high, left_low), Wide.join(1n+quota, right_high, right_low)) : Cmp}:
  match order:
    case LT{}:
      +a = Wide.join(1n+quota, left_high, left_low)
      +b = Wide.join(1n+quota, right_high, right_low)
      Equal.sym(Cmp, Nat.cmp(a, b), LT{}, compare_step_up(a, b, packed_less(quota, left_high, right_high, left_low, right_low, high_order, left_ok)))
    case EQ{}:
      %high_order : {Nat.cmp(left_low, right_low) == Nat.cmp(Wide.join(1n+quota, left_high, left_low), Wide.join(1n+quota, _, right_low)) : Cmp}
      shared_prefix_cmp(Nat.mul(left_high, 1n+quota), left_low, right_low)
    case GT{}:
      +a = Wide.join(1n+quota, left_high, left_low)
      +b = Wide.join(1n+quota, right_high, right_low)
      Equal.sym(Cmp, Nat.cmp(a, b), GT{}, compare_step_down(a, b, packed_less(quota, right_high, left_high, right_low, left_low, high_order, right_ok)))

def Laws.codec_digits_packed_compare_exact(quota, left_high, right_high, left_low, right_low, left_ok, right_ok):
  compare_packed(Nat.cmp(left_high, right_high), quota, left_high, right_high, left_low, right_low,
    natural_evidence(left_high, right_high), left_ok, right_ok)

def digit_bounded(+quota: Nat, +low: Nat, +above: Digits.Number,
  valid: {Digits.digit_valid_at(1n+quota, above, low) == True{} : Bool}) ->
  {Nat.is_le(low, quota) == True{} : Bool}:
  match above:
    case Digits.NumberZero{}:
      +cap = Nat.is_lt(low, 1n+quota)
      N.lt_succ_le(low, 1n+quota, E.and_right(Nat.is_lt(0n, low), cap, valid))
    case Digits.NumberDigit{head, tail}: N.lt_succ_le(low, 1n+quota, valid)

def positive_join(+quota: Nat, +above: Nat, +low: Nat, positive: {Nat.is_le(1n, above) == True{} : Bool}) ->
  {Nat.is_le(1n, Wide.join(1n+quota, above, low)) == True{} : Bool}:
  +base = {1n+quota : Nat}
  +product = Nat.mul(above, base)
  N.le_trans(1n, base, Nat.add(product, low), N.zero_le(quota),
    N.le_trans(base, product, Nat.add(product, low),
      N.le_left(Nat.mul(1n, base), base, product, N.add_zero(base), PackedOrder.mul_right(1n, above, base, positive)),
      Wide.le_append(product, low)))

def digits_positive(+quota: Nat, +fuel: Nat, +low: Nat, +above: Digits.Number,
  valid: {Digits.valid_through_at(1n+quota, fuel, Digits.NumberDigit{low, above}) == True{} : Bool}) ->
  {Nat.is_le(1n, Laws.value(1n+quota, Digits.NumberDigit{low, above})) == True{} : Bool}:
  match fuel above:
    case 0n _:
      Empty.absurd({Nat.is_le(1n, Laws.value(1n+quota, Digits.NumberDigit{low, above})) == True{} : Bool}, N.false_true(valid))
    case 1n+k Digits.NumberZero{}:
      +positive = Nat.is_lt(0n, low)
      +bound = Nat.is_lt(low, 1n+quota)
      N.lt_succ_le(0n, low, E.and_left(positive, bound,
        E.and_left(Bool.and(positive, bound), Digits.valid_through_at(1n+quota, k, Digits.NumberZero{}), valid)))
    case 1n++k Digits.NumberDigit{+head, +tail}:
      +base = {1n+quota : Nat}
      +high = {Digits.NumberDigit{head, tail} : Digits.Number}
      positive_join(quota, Laws.value(base, high), low,
        digits_positive(quota, k, head, tail,
          E.and_right(Digits.digit_valid_at(base, high, low), Digits.valid_through_at(base, k, high), valid)))

def Laws.codec_digits_compare_exact(quota, fuel, left, right, left_ok, right_ok):
  match fuel left right:
    case _ Digits.NumberZero{} Digits.NumberZero{}: {==}
    case k Digits.NumberZero{} Digits.NumberDigit{+low, +above}:
      +value = Laws.value(1n+quota, Digits.NumberDigit{low, above})
      Equal.sym(Cmp, Nat.cmp(0n, value), LT{}, compare_step_up(0n, value, digits_positive(quota, k, low, above, right_ok)))
    case k Digits.NumberDigit{+low, +above} Digits.NumberZero{}:
      +value = Laws.value(1n+quota, Digits.NumberDigit{low, above})
      Equal.sym(Cmp, Nat.cmp(value, 0n), GT{}, compare_step_down(value, 0n, digits_positive(quota, k, low, above, left_ok)))
    case 0n Digits.NumberDigit{low, above} Digits.NumberDigit{other, upper}:
      Empty.absurd({Digits.cmp(Digits.NumberDigit{low, above}, Digits.NumberDigit{other, upper}) ==
        Nat.cmp(Laws.value(1n+quota, Digits.NumberDigit{low, above}), Laws.value(1n+quota, Digits.NumberDigit{other, upper})) : Cmp},
        N.false_true(left_ok))
    case 1n++k Digits.NumberDigit{+low, +above} Digits.NumberDigit{+other, +upper}:
      +base = {1n+quota : Nat}
      +a = Laws.value(base, above)
      +b = Laws.value(base, upper)
      +av = Digits.digit_valid_at(base, above, low)
      +bv = Digits.digit_valid_at(base, upper, other)
      +ar = Digits.valid_through_at(base, k, above)
      +br = Digits.valid_through_at(base, k, upper)
      Equal.trans(Cmp, Digits.low_order(Digits.cmp(above, upper), low, other), Digits.low_order(Nat.cmp(a, b), low, other),
        Nat.cmp(Wide.join(base, a, low), Wide.join(base, b, other)),
        Equal.cong(Cmp, Cmp, order => Digits.low_order(order, low, other), Digits.cmp(above, upper), Nat.cmp(a, b),
          Laws.codec_digits_compare_exact(quota, k, above, upper, E.and_right(av, ar, left_ok), E.and_right(bv, br, right_ok))),
        Laws.codec_digits_packed_compare_exact(quota, a, b, low, other,
          digit_bounded(quota, low, above, E.and_left(av, ar, left_ok)), digit_bounded(quota, other, upper, E.and_left(bv, br, right_ok))))

def lifted_pair(+base: Nat, parts: Nat & Nat) ->
  {Laws.value(base, Digits.lift_pair(parts)) == Wide.collapse(base, parts) : Nat}:
  (+high, +low) = parts
  +top = Laws.value(base, Digits.single(high))
  Equal.trans(Nat, Laws.value(base, Digits.digit(low, Digits.single(high))), Wide.join(base, top, low), Wide.join(base, high, low),
    digit_value(base, low, Digits.single(high)),
    Equal.cong(Nat, Nat, v => Wide.join(base, v, low), top, high, single_value(base, high)))

def Laws.codec_digits_lift_exact(quota, scalar):
  +base = {1n+quota : Nat}
  Equal.trans(Nat, Laws.value(base, Digits.from_nat_at(base, scalar)), Wide.collapse(base, Nat.divmod(scalar, base)), scalar,
    lifted_pair(base, Nat.divmod(scalar, base)), Wide.division_exact(quota, scalar))
