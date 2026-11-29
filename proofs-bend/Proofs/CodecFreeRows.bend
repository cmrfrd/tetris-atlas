import Base
import ./Arithmetic.bend as N
import ./CodecBinomialLaws.bend as Binomial
import ./CodecDigits.bend as DigitsProof
import ./CodecDigitsLaws.bend as DigitValue
import ./CodecFactorOrder.bend as Order
import ./CodecQuery.bend as Query
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLaws.bend as Sweep
import ./CodecWide.bend as Wide
import ./CodecFreeRowsLaws.bend as Laws
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Scalar

def Laws.codec_free_row_coefficients_exact(spare, chosen, width, modulus, row, values):
  match spare:
    case 0n: {==}
    case 1n++k:
      +w = Binomial.choices(chosen, 1n+k)
      +next = Free.nonempty(width, modulus, chosen, w, row, values)
      %Equal.sym(Nat, Factors.next_choose(w, 1n+k, chosen), Binomial.choices(1n+chosen, k),
        Sweep.codec_row_sweep_choose_exact(chosen, k)) :
        {Free.coefficients(k, 1n+chosen, _, width, modulus, row, next) ==
          Laws.exact_coefficients(k, 1n+chosen, width, modulus, row, next) : Free.Bins<Nat>}
      Laws.codec_free_row_coefficients_exact(k, 1n+chosen, width, modulus, row, next)

def or_false(value: Bool) -> {Bool.or(value, False{}) == value : Bool}:
  match value:
    case False{}: {==}
    case True{}: {==}

def empty_gate(+suffix: Nat, full: Bool, above: Bool) ->
  {Free.allows_row(1n+suffix, 0n, full, False{}, above) ==
    Bool.or(Free.allows_row(1n+suffix, 0n, full, False{}, True{}),
      Bool.and(Bool.not(above), Bool.and(Bool.not(False{}), Nat.is_eq(0n, 0n)))) : Bool}:
  match full above:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def Laws.codec_free_row_gate_exact(suffix, filled, full, seen, above):
  match filled seen above:
    case 0n False{} b: empty_gate(suffix, full, b)
    case 0n True{} False{}:
      Equal.sym(Bool, Bool.or(Free.allows_row(1n+suffix, 0n, full, True{}, True{}), False{}),
        Free.allows_row(1n+suffix, 0n, full, True{}, True{}), or_false(Free.allows_row(1n+suffix, 0n, full, True{}, True{})))
    case 0n True{} True{}:
      Equal.sym(Bool, Bool.or(Free.allows_row(1n+suffix, 0n, full, True{}, True{}), False{}),
        Free.allows_row(1n+suffix, 0n, full, True{}, True{}), or_false(Free.allows_row(1n+suffix, 0n, full, True{}, True{})))
    case 1n++k False{} False{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, False{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))
    case 1n++k False{} True{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, False{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))
    case 1n++k True{} False{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, True{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))
    case 1n++k True{} True{}:
      +valid = Free.allows_row(1n+suffix, 1n+k, full, True{}, True{})
      Equal.sym(Bool, Bool.or(valid, False{}), valid, or_false(valid))

def product_parts(+high: Nat, +low: Nat, +value: Nat) ->
  {Nat.add(Nat.mul(low, value), Nat.mul(1024n, Nat.mul(high, value))) ==
    Nat.mul(Wide.join(1024n, high, low), value) : Nat}:
  +place = Nat.mul(high, 1024n)
  +lifted = Nat.mul(place, value)
  +tail = Nat.mul(low, value)
  +head = Nat.mul(1024n, Nat.mul(high, value))
  +total = Nat.mul(Wide.join(1024n, high, low), value)
  +regroup = Equal.trans(Nat, head, Nat.mul(Nat.mul(1024n, high), value), lifted,
    Equal.sym(Nat, Nat.mul(Nat.mul(1024n, high), value), head, Wide.mul_assoc(1024n, high, value)),
    Equal.cong(Nat, Nat, k => Nat.mul(k, value), Nat.mul(1024n, high), place, Order.mul_comm(1024n, high)))
  Equal.trans(Nat, Nat.add(tail, head), Nat.add(tail, lifted), total,
    Equal.cong(Nat, Nat, high_value => Nat.add(tail, high_value), head, lifted, regroup),
    Equal.trans(Nat, Nat.add(tail, lifted), Nat.add(lifted, tail), total, N.add_comm(tail, lifted),
      Equal.sym(Nat, total, Nat.add(lifted, tail), Wide.mul_left_sum(place, low, value))))

def scaled_parts(+value: Nat, parts: Nat & Nat) ->
  {Free.scale_parts(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, value, parts) ==
    Nat.mul(Wide.collapse(1024n, parts), value) : Nat}:
  (high, low) = parts
  product_parts(high, low, value)

def weighted_scalar(small: Bool, +factor: Nat, +value: Nat) ->
  {Free.weighted(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, factor, value, small) == Nat.mul(factor, value) : Nat}:
  match small:
    case True{}: {==}
    case False{}:
      %Wide.division_exact(1023n, factor) :
        {Free.scale_parts(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, value, Nat.divmod(factor, 1024n)) == Nat.mul(_, value) : Nat}
      scaled_parts(value, Nat.divmod(factor, 1024n))

def Laws.codec_free_row_scale_scalar_exact(factor, value):
  weighted_scalar(Nat.is_lt(factor, 1024n), factor, value)

def split_limbs(+q: Nat, +value: Digits.Number, parts: Nat & Nat) ->
  {DigitValue.value(1n+q, Laws.scaled_digits(1n+q, value, parts)) ==
    Nat.mul(Wide.collapse(1024n, parts), DigitValue.value(1n+q, value)) : Nat}:
  (+high, +low) = parts
  +radix = {1n+q : Nat}
  +amount = DigitValue.value(radix, value)
  +a = Digits.scale_at(radix, low, value)
  +h = Digits.scale_at(radix, high, value)
  +b = Digits.scale_at(radix, 1024n, h)
  +part_a = DigitValue.value(radix, a)
  +part_b = DigitValue.value(radix, b)
  +low_value = Nat.mul(low, amount)
  +high_value = Nat.mul(1024n, Nat.mul(high, amount))
  +target = Nat.mul(Wide.join(1024n, high, low), amount)
  exact_high = Equal.trans(Nat, part_b, Nat.mul(1024n, DigitValue.value(radix, h)), high_value,
    DigitValue.codec_digits_scale_exact(q, 1024n, h),
    Equal.cong(Nat, Nat, x => Nat.mul(1024n, x), DigitValue.value(radix, h), Nat.mul(high, amount),
      DigitValue.codec_digits_scale_exact(q, high, value)))
  Equal.trans(Nat, DigitValue.value(radix, Digits.add_at(radix, a, b)), Nat.add(part_a, part_b), target,
    DigitValue.codec_digits_add_exact(q, a, b),
    Equal.trans(Nat, Nat.add(part_a, part_b), Nat.add(low_value, high_value), target,
      Query.sum_exact(part_a, part_b, low_value, high_value, DigitValue.codec_digits_scale_exact(q, low, value), exact_high),
      product_parts(high, low, amount)))

def Laws.codec_free_row_scale_digits_exact(quota, factor, value):
  +base = {1n+quota : Nat}
  %Wide.division_exact(1023n, factor) :
    {DigitValue.value(base, Laws.scaled_digits(base, value, Nat.divmod(factor, 1024n))) ==
      Nat.mul(_, DigitValue.value(base, value)) : Nat}
  split_limbs(quota, value, Nat.divmod(factor, 1024n))

def dot_exact(values: Free.Bins<Nat>, +a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Free.dot_four(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, values, a, b, c, d) ==
    Laws.cyclic_four(0n, values, Free.Bins{a, d, c, b}) : Nat}:
  Free.Bins{+w, +x, +y, +z} = values
  +p = Free.times(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, a, w)
  +q = Free.times(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, b, x)
  +r = Free.times(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, c, y)
  +s = Free.times(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, d, z)
  +aw = Nat.mul(a, w)
  +bx = Nat.mul(b, x)
  +cy = Nat.mul(c, y)
  +dz = Nat.mul(d, z)
  Query.sum_exact(Nat.add(p, q), Nat.add(r, s), Nat.add(aw, bx), Nat.add(cy, dz),
    Query.sum_exact(p, q, aw, bx, Laws.codec_free_row_scale_scalar_exact(a, w), Laws.codec_free_row_scale_scalar_exact(b, x)),
    Query.sum_exact(r, s, cy, dz, Laws.codec_free_row_scale_scalar_exact(c, y), Laws.codec_free_row_scale_scalar_exact(d, z)))

def bins_equal(-a: Nat, -b: Nat, -c: Nat, -d: Nat, -w: Nat, -x: Nat, -y: Nat, -z: Nat,
  first: {a == w : Nat}, second: {b == x : Nat}, third: {c == y : Nat}, last: {d == z : Nat}) ->
  {Free.Bins{a, b, c, d} == Free.Bins{w, x, y, z} : Free.Bins<Nat>}:
  %first : {Free.Bins{a, b, c, d} == Free.Bins{_, x, y, z} : Free.Bins<Nat>}
  %second : {Free.Bins{a, b, c, d} == Free.Bins{a, _, y, z} : Free.Bins<Nat>}
  %third : {Free.Bins{a, b, c, d} == Free.Bins{a, b, _, z} : Free.Bins<Nat>}
  %last : {Free.Bins{a, b, c, d} == Free.Bins{a, b, c, _} : Free.Bins<Nat>}
  {==}

def four_exact(+source: Free.Bins<Nat>, +weights: Free.Bins<Nat>) ->
  {Free.convolve(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, 4n, source, weights, 0n) ==
    Free.Bins{Laws.cyclic_four(0n, source, weights), Laws.cyclic_four(1n, source, weights),
      Laws.cyclic_four(2n, source, weights), Laws.cyclic_four(3n, source, weights)} : Free.Bins<Nat>}:
  Free.Bins{+w, +x, +y, +z} = source
  Free.Bins{+a, +b, +c, +d} = weights
  +v = {Free.Bins{w, x, y, z} : Free.Bins<Nat>}
  +k = {Free.Bins{a, b, c, d} : Free.Bins<Nat>}
  bins_equal(Free.dot_four(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, v, a, d, c, b),
    Free.dot_four(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, v, b, a, d, c),
    Free.dot_four(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, v, c, b, a, d),
    Free.dot_four(~Nat, ~Scalar.scalar_add, ~Scalar.scalar_scale, v, d, c, b, a),
    Laws.cyclic_four(0n, v, k), Laws.cyclic_four(1n, v, k), Laws.cyclic_four(2n, v, k), Laws.cyclic_four(3n, v, k),
    dot_exact(v, a, d, c, b), dot_exact(v, b, a, d, c), dot_exact(v, c, b, a, d), dot_exact(v, d, c, b, a))

def Laws.codec_free_row_convolve_four_exact(values, weights):
  four_exact(values, weights)

def Laws.codec_free_row_finish_exact(need, leading, values):
  match need leading values:
    case r False{} Free.Bins{+a, +b, +c, +d}:
      +mass = Free.bin(~Nat, r, Free.Bins{a, b, c, d})
      Equal.sym(Nat, Nat.add(mass, 0n), mass, N.add_zero(mass))
    case 0n True{} Free.Bins{a, b, c, d}: {==}
    case 1n True{} Free.Bins{a, +b, c, d}: Equal.sym(Nat, Nat.add(b, 0n), b, N.add_zero(b))
    case 2n True{} Free.Bins{a, b, +c, d}: Equal.sym(Nat, Nat.add(c, 0n), c, N.add_zero(c))
    case 3n+k True{} Free.Bins{a, b, c, +d}: Equal.sym(Nat, Nat.add(d, 0n), d, N.add_zero(d))
