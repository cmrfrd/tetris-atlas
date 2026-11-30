import Base
import ../Tetris/CodecArithmetic.bend as Counts
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecHoleFree.bend as Heights
import ./Arithmetic.bend as A
import ./CodecArithmetic.bend as CountProofs
import ./CodecCapBoundLaws.bend as Laws
import ./CodecCapGap.bend as GapProofs
import ./CodecCapGapLaws.bend as GapLaws
import ./CodecFactorOrder.bend as Factors
import ./CodecPacked.bend as Packed
import ./CodecWide.bend as Wide

def plus_le(+a: Nat, +b: Nat, +x: Nat, +y: Nat, a_ok: {Nat.is_le(a, x) == True{} : Bool}, b_ok: {Nat.is_le(b, y) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a, b), Nat.add(x, y)) == True{} : Bool}:
  A.le_trans(Nat.add(a, b), Nat.add(x, b), Nat.add(x, y), A.add_right(a, x, b, a_ok), A.add_left(x, b, y, b_ok))

def product_le(+a: Nat, +b: Nat, +x: Nat, +y: Nat, a_ok: {Nat.is_le(a, x) == True{} : Bool}, b_ok: {Nat.is_le(b, y) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(a, b), Nat.mul(x, y)) == True{} : Bool}:
  A.le_trans(Nat.mul(a, b), Nat.mul(x, b), Nat.mul(x, y), Packed.mul_right(a, x, b, a_ok), Wide.mul_fixed(x, b, y, b_ok))

def parity_le(+odd: Bool, +even: Nat, +other: Nat, +cap: Nat,
  e_ok: {Nat.is_le(even, cap) == True{} : Bool}, o_ok: {Nat.is_le(other, cap) == True{} : Bool}) ->
  {Nat.is_le(CountProofs.by_parity(odd, even, other), cap) == True{} : Bool}:
  match odd:
    case False{}: e_ok
    case True{}: o_ok

def height_sum_le(+rows: Nat, +zero: Nat, +even: Nat, +other: Nat, +odd: Bool, +cap: Nat,
  z_ok: {Nat.is_le(zero, cap) == True{} : Bool}, +e_ok: {Nat.is_le(even, cap) == True{} : Bool}, +o_ok: {Nat.is_le(other, cap) == True{} : Bool}) ->
  {Nat.is_le(CountProofs.scan(rows, zero, even, other, odd), Nat.mul(1n+rows, cap)) == True{} : Bool}:
  match rows:
    case 0n: A.le_right(zero, cap, Nat.mul(1n, cap), Equal.sym(Nat, Nat.add(cap, 0n), cap, A.add_zero(cap)), z_ok)
    case 1n+r:
      +prior = CountProofs.scan(r, zero, even, other, Bool.not(odd))
      +next = CountProofs.by_parity(odd, even, other)
      +bound = Nat.mul(1n+r, cap)
      A.le_right(Nat.add(prior, next), Nat.add(bound, cap), Nat.add(cap, bound), A.add_comm(bound, cap),
        plus_le(prior, next, bound, cap, height_sum_le(r, zero, even, other, Bool.not(odd), cap, z_ok, e_ok, o_ok),
          parity_le(odd, even, other, cap, e_ok, o_ok)))

def lookup_column(+rows: Nat, +prior: Counts.Counts, +odd: Bool, +need: Bool) ->
  {Counts.lookup(Counts.add_column(rows, prior), odd, need) == Counts.column_count(rows, prior, odd, need) : Nat}:
  match odd need:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def lookup_le(+columns: Nat, +rows: Nat, +odd: Bool, +need_empty: Bool) ->
  {Nat.is_le(Gap.height_word_count(rows, columns, odd, need_empty), Nat.pow(1n+rows, columns)) == True{} : Bool}:
  match columns:
    case 0n:
      match odd need_empty:
        case False{} False{}: {==}
        case False{} True{}: {==}
        case True{} False{}: {==}
        case True{} True{}: {==}
    case 1n+c:
      +prior = Counts.count_only(c, rows)
      +zero = Counts.lookup(prior, odd, False{})
      +even = Counts.lookup(prior, odd, need_empty)
      +other = Counts.lookup(prior, Bool.not(odd), need_empty)
      +hat = Heights.parity(rows)
      +bound = Nat.pow(1n+rows, 1n+c)
      %Equal.sym(Nat, Gap.height_word_count(rows, 1n+c, odd, need_empty), Counts.height_sum(rows, zero, even, other),
        lookup_column(rows, prior, odd, need_empty)) : {Nat.is_le(_, bound) == True{} : Bool}
      %CountProofs.pairs_exact(rows, zero, even, other) : {Nat.is_le(_, bound) == True{} : Bool}
      height_sum_le(rows, zero, even, other, hat, Nat.pow(1n+rows, c),
        lookup_le(c, rows, odd, False{}), lookup_le(c, rows, odd, need_empty), lookup_le(c, rows, Bool.not(odd), need_empty))

def bucket_le(+hole: Nat, +height: Nat, height_ok: {Nat.is_le(1n+hole, height) == True{} : Bool}, +fits: {Nat.is_le(hole, 18n) == True{} : Bool}) ->
  {Nat.is_le(Prefix.mass(Prefix.start(20n, hole, 10n)), Nat.mul(1296n, Nat.pow(height, 8n))) == True{} : Bool}:
  +cap = Nat.mul(1296n, Nat.pow(height, 8n))
  +options = Nat.mul(Gap.placements(10n), hole)
  +profile = Gap.height_word_count(hole, 8n, False{}, True{})
  +weighted = Gap.weighted_height_count(hole, options, 8n, False{}, True{})
  %Equal.sym(Bool, Nat.is_le(2n+hole, 20n), True{}, fits) : {Nat.is_le(Prefix.mass(Prefix.start_if(20n, hole, 10n, _)), cap) == True{} : Bool}
  %Equal.sym(Nat, weighted, Nat.mul(options, profile),
    GapLaws.codec_cap_gap_weighted_height_count_exact(hole, options, 8n, False{}, True{})) : {Nat.is_le(_, cap) == True{} : Bool}
  product_le(options, profile, 1296n, Nat.pow(height, 8n), Wide.mul_fixed(72n, hole, 18n, fits),
    A.le_trans(profile, Nat.pow(1n+hole, 8n), Nat.pow(height, 8n), lookup_le(8n, hole, False{}, True{}),
      Wide.pow_base(8n, 1n+hole, height, height_ok)))

def bucket_sum(+a: Nat, +b: Nat, +c: Nat, +unit: Nat,
  a_ok: {Nat.is_le(a, unit) == True{} : Bool}, b_ok: {Nat.is_le(b, unit) == True{} : Bool}, c_ok: {Nat.is_le(c, unit) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(a, Nat.add(b, c)), Nat.mul(3n, unit)) == True{} : Bool}:
  +sum = Nat.add(a, Nat.add(b, c))
  +total = Nat.add(unit, Nat.add(unit, unit))
  A.le_right(sum, total, Nat.mul(3n, unit),
    Equal.cong(Nat, Nat, n => Nat.add(unit, Nat.add(unit, n)), unit, Nat.add(unit, 0n), Equal.sym(Nat, Nat.add(unit, 0n), unit, A.add_zero(unit))),
    plus_le(a, Nat.add(b, c), unit, Nat.add(unit, unit), a_ok, plus_le(b, c, unit, unit, b_ok, c_ok)))

def combine_buckets(+a: Prefix.Cursor, +b: Prefix.Cursor, +c: Prefix.Cursor, +h: Nat,
  a_ok: {Nat.is_le(Prefix.mass(a), Nat.mul(1296n, h)) == True{} : Bool},
  b_ok: {Nat.is_le(Prefix.mass(b), Nat.mul(1296n, h)) == True{} : Bool},
  c_ok: {Nat.is_le(Prefix.mass(c), Nat.mul(1296n, h)) == True{} : Bool}) ->
  {Nat.is_le(Filter.family_mass(Filter.Buckets{a, b, c}), Nat.mul(Nat.mul(3n, 1296n), h)) == True{} : Bool}:
  +sum = Filter.family_mass(Filter.Buckets{a, b, c})
  +unit = Nat.mul(1296n, h)
  A.le_right(sum, Nat.mul(3n, unit), Nat.mul(Nat.mul(3n, 1296n), h),
    Equal.sym(Nat, Nat.mul(Nat.mul(3n, 1296n), h), Nat.mul(3n, unit), Wide.mul_assoc(3n, 1296n, h)),
    bucket_sum(Prefix.mass(a), Prefix.mass(b), Prefix.mass(c), unit, a_ok, b_ok, c_ok))

def root_coefficient(+a: Nat, +b: Nat, +c: Nat, +height: Nat,
  +a_ok: {Nat.is_le(a, 18n) == True{} : Bool}, +b_ok: {Nat.is_le(b, 18n) == True{} : Bool}, +c_ok: {Nat.is_le(c, 18n) == True{} : Bool},
  +covers: {Nat.is_le(19n, height) == True{} : Bool}) ->
  {Nat.is_le(Filter.family_mass(Filter.Buckets{Prefix.start(20n, a, 10n), Prefix.start(20n, b, 10n), Prefix.start(20n, c, 10n)}),
    Nat.mul(Nat.mul(3n, 1296n), Nat.pow(height, 8n))) == True{} : Bool}:
  combine_buckets(Prefix.start(20n, a, 10n), Prefix.start(20n, b, 10n), Prefix.start(20n, c, 10n), Nat.pow(height, 8n),
    bucket_le(a, height, A.le_trans(1n+a, 19n, height, a_ok, covers), a_ok),
    bucket_le(b, height, A.le_trans(1n+b, 19n, height, b_ok, covers), b_ok),
    bucket_le(c, height, A.le_trans(1n+c, 19n, height, c_ok, covers), c_ok))

def power_add(+a: Nat, +b: Nat, +base: Nat) ->
  {Nat.pow(base, Nat.add(a, b)) == Nat.mul(Nat.pow(base, a), Nat.pow(base, b)) : Nat}:
  match a:
    case 0n: Equal.sym(Nat, Nat.add(Nat.pow(base, b), 0n), Nat.pow(base, b), A.add_zero(Nat.pow(base, b)))
    case 1n+k:
      +lo = Nat.pow(base, k)
      +hi = Nat.pow(base, b)
      Equal.trans(Nat, Nat.mul(base, Nat.pow(base, Nat.add(k, b))), Nat.mul(base, Nat.mul(lo, hi)), Nat.mul(Nat.mul(base, lo), hi),
        Equal.cong(Nat, Nat, x => Nat.mul(base, x), Nat.pow(base, Nat.add(k, b)), Nat.mul(lo, hi), power_add(k, b, base)),
        Equal.sym(Nat, Nat.mul(Nat.mul(base, lo), hi), Nat.mul(base, Nat.mul(lo, hi)), Wide.mul_assoc(base, lo, hi)))

def power_twice(+n: Nat, +m: Nat, +base: Nat) ->
  {Nat.pow(Nat.pow(base, m), n) == Nat.pow(base, Nat.mul(n, m)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+k:
      +stride = Nat.pow(base, m)
      +lower = Nat.pow(base, Nat.mul(k, m))
      +exponent = Nat.add(m, Nat.mul(k, m))
      Equal.trans(Nat, Nat.mul(stride, Nat.pow(stride, k)), Nat.mul(stride, lower), Nat.pow(base, exponent),
        Equal.cong(Nat, Nat, x => Nat.mul(stride, x), Nat.pow(stride, k), lower, power_twice(k, m, base)),
        Equal.sym(Nat, Nat.pow(base, exponent), Nat.mul(stride, lower), power_add(m, Nat.mul(k, m), base)))

def reorder_product(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.mul(Nat.mul(a, b), Nat.mul(c, d)) == Nat.mul(Nat.mul(a, c), Nat.mul(b, d)) : Nat}:
  +left = Nat.mul(Nat.mul(a, b), Nat.mul(c, d))
  +right = Nat.mul(Nat.mul(a, c), Nat.mul(b, d))
  +lhs = Nat.mul(a, Nat.mul(b, Nat.mul(c, d)))
  +rhs = Nat.mul(a, Nat.mul(c, Nat.mul(b, d)))
  +mid = Nat.mul(a, Nat.mul(Nat.mul(b, c), d))
  +mid_other = Nat.mul(a, Nat.mul(Nat.mul(c, b), d))
  Equal.trans(Nat, left, lhs, right, Wide.mul_assoc(a, b, Nat.mul(c, d)),
    Equal.trans(Nat, lhs, rhs, right,
      Equal.trans(Nat, lhs, mid, rhs,
        Equal.cong(Nat, Nat, x => Nat.mul(a, x), Nat.mul(b, Nat.mul(c, d)), Nat.mul(Nat.mul(b, c), d),
          Equal.sym(Nat, Nat.mul(Nat.mul(b, c), d), Nat.mul(b, Nat.mul(c, d)), Wide.mul_assoc(b, c, d))),
        Equal.trans(Nat, mid, mid_other, rhs,
          Equal.cong(Nat, Nat, x => Nat.mul(a, Nat.mul(x, d)), Nat.mul(b, c), Nat.mul(c, b), Factors.mul_comm(b, c)),
          Equal.cong(Nat, Nat, x => Nat.mul(a, x), Nat.mul(Nat.mul(c, b), d), Nat.mul(c, Nat.mul(b, d)), Wide.mul_assoc(c, b, d)))),
      Equal.sym(Nat, right, rhs, Wide.mul_assoc(a, c, Nat.mul(b, d)))))

def power_product(+n: Nat, +a: Nat, +b: Nat) ->
  {Nat.pow(Nat.mul(a, b), n) == Nat.mul(Nat.pow(a, n), Nat.pow(b, n)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+k:
      %Equal.sym(Nat, Nat.pow(Nat.mul(a, b), k), Nat.mul(Nat.pow(a, k), Nat.pow(b, k)), power_product(k, a, b)) :
        {Nat.mul(Nat.mul(a, b), _) == Nat.mul(Nat.mul(a, Nat.pow(a, k)), Nat.mul(b, Nat.pow(b, k))) : Nat}
      reorder_product(a, b, Nat.pow(a, k), Nat.pow(b, k))

def square(+base: Nat) -> {Nat.pow(base, 2n) == Nat.mul(base, base) : Nat}:
  Equal.cong(Nat, Nat, x => Nat.mul(base, x), Nat.mul(base, 1n), base, Factors.mul_one(base))

def successor_product(+a: Nat, +b: Nat) ->
  {Nat.is_le(1n+Nat.mul(a, 1n+b), Nat.mul(1n+a, 1n+b)) == True{} : Bool}:
  Wide.le_right_term(b, Nat.mul(a, 1n+b))

def square_below(+a: Nat, +b: Nat, +less: {Nat.is_le(1n+a, b) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.mul(a, a), Nat.mul(b, b)) == True{} : Bool}:
  match a:
    case 0n: product_le(1n, 1n, b, b, less, less)
    case 1n+k:
      +old = {1n+k : Nat}
      A.le_trans(1n+Nat.mul(old, old), Nat.mul(1n+old, old), Nat.mul(b, b), successor_product(old, k),
        product_le(1n+old, old, b, b, less, A.le_trans(old, 1n+old, b, A.le_step(old, old, A.le_refl(old)), less)))

def compact_product(+factor: Nat, +height: Nat) ->
  {Nat.mul(Nat.pow(factor, 4n), Nat.pow(height, 8n)) ==
    Nat.mul(Nat.mul(Nat.mul(factor, Nat.pow(height, 2n)), Nat.mul(factor, Nat.pow(height, 2n))),
      Nat.mul(Nat.mul(factor, Nat.pow(height, 2n)), Nat.mul(factor, Nat.pow(height, 2n)))) : Nat}:
  +heights = Nat.pow(height, 2n)
  +side = Nat.mul(factor, heights)
  +area = Nat.mul(side, side)
  +eight = Nat.pow(height, 8n)
  +factor_power = Nat.pow(factor, 4n)
  +factored = Nat.mul(factor_power, Nat.pow(heights, 4n))
  +power = Nat.pow(side, 4n)
  Equal.trans(Nat, Nat.mul(factor_power, eight), factored, Nat.mul(area, area),
    Equal.cong(Nat, Nat, x => Nat.mul(factor_power, x), eight, Nat.pow(heights, 4n),
      Equal.sym(Nat, Nat.pow(heights, 4n), eight, power_twice(4n, 2n, height))),
    Equal.trans(Nat, factored, power, Nat.mul(area, area),
      Equal.sym(Nat, power, factored, power_product(4n, factor, heights)),
      Equal.trans(Nat, power, Nat.pow(Nat.pow(side, 2n), 2n), Nat.mul(area, area),
        Equal.sym(Nat, Nat.pow(Nat.pow(side, 2n), 2n), power, power_twice(2n, 2n, side)),
        Equal.trans(Nat, Nat.pow(Nat.pow(side, 2n), 2n), Nat.pow(area, 2n), Nat.mul(area, area),
          Equal.cong(Nat, Nat, x => Nat.pow(x, 2n), Nat.pow(side, 2n), area, square(side)), square(area)))))

def fits_product(+m: Nat, +height: Nat, +factor: Nat, +radix: Nat, +coefficient_value: Nat, bound: {Nat.is_le(m, Nat.mul(coefficient_value, Nat.pow(height, 8n))) == True{} : Bool},
  coefficient: {Nat.is_le(coefficient_value, Nat.pow(factor, 4n)) == True{} : Bool},
  less: {Nat.is_le(1n+Nat.mul(Nat.mul(factor, Nat.pow(height, 2n)), Nat.mul(factor, Nat.pow(height, 2n))), radix) == True{} : Bool}) ->
  {Nat.is_le(1n+m, Nat.mul(radix, radix)) == True{} : Bool}:
  +h = Nat.pow(height, 8n)
  +limit = Nat.mul(Nat.pow(factor, 4n), h)
  +side = Nat.mul(factor, Nat.pow(height, 2n))
  +area = Nat.mul(side, side)
  +big = Nat.mul(radix, radix)
  +fit = A.le_trans(m, Nat.mul(coefficient_value, h), limit, bound, Packed.mul_right(coefficient_value, Nat.pow(factor, 4n), h, coefficient))
  A.le_trans(1n+m, 1n+limit, big, fit, A.le_left(1n+Nat.mul(area, area), 1n+limit, big,
    Equal.cong(Nat, Nat, x => 1n+x, Nat.mul(area, area), limit, Equal.sym(Nat, limit, Nat.mul(area, area), compact_product(factor, height))),
    square_below(area, radix, less)))

def side_below(+side: Nat, +upper: Nat, +lower: Nat, up: {Nat.is_le(2n+side, 1n+upper) == True{} : Bool},
  lo: {Nat.is_le(1n+side, 1n+lower) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.mul(1n+side, 1n+side), Nat.mul(1n+upper, 1n+lower)) == True{} : Bool}:
  A.le_trans(1n+Nat.mul(1n+side, 1n+side), Nat.mul(2n+side, 1n+side), Nat.mul(1n+upper, 1n+lower),
    successor_product(1n+side, side), product_le(2n+side, 1n+side, 1n+upper, 1n+lower, up, lo))

def root_fits(+a: Nat, +b: Nat, +c: Nat, +height: Nat, +factor: Nat, +side_pred: Nat, +upper: Nat, +lower: Nat,
  a_ok: {Nat.is_le(a, 18n) == True{} : Bool}, b_ok: {Nat.is_le(b, 18n) == True{} : Bool}, c_ok: {Nat.is_le(c, 18n) == True{} : Bool},
  covers: {Nat.is_le(19n, height) == True{} : Bool}, coefficient: {Nat.is_le(Nat.mul(3n, 1296n), Nat.pow(factor, 4n)) == True{} : Bool},
  side: {Nat.mul(factor, Nat.pow(height, 2n)) == 1n+side_pred : Nat},
  up: {Nat.is_le(2n+side_pred, 1n+upper) == True{} : Bool}, lo: {Nat.is_le(1n+side_pred, 1n+lower) == True{} : Bool}) ->
  Laws.RootBound<Laws.buckets(a, b, c), upper, lower>:
  +mass = Filter.family_mass(Filter.Buckets{Prefix.start(20n, a, 10n), Prefix.start(20n, b, 10n), Prefix.start(20n, c, 10n)})
  +radix = Nat.mul(1n+upper, 1n+lower)
  +actual = Nat.mul(factor, Nat.pow(height, 2n))
  Laws.Bounded{fits_product(mass, height, factor, radix, Nat.mul(3n, 1296n), root_coefficient(a, b, c, height, a_ok, b_ok, c_ok, covers), coefficient,
    A.le_left(1n+Nat.mul(1n+side_pred, 1n+side_pred), 1n+Nat.mul(actual, actual), radix,
      Equal.cong(Nat, Nat, h => 1n+Nat.mul(h, h), 1n+side_pred, actual, Equal.sym(Nat, actual, 1n+side_pred, side)),
      side_below(side_pred, upper, lower, up, lo)))}

def Laws.codec_two_cap_root_fits_two_digits():
  root_fits(16n, 17n, 18n, 20n, 8n, 3199n, Digits.upper_quota(), Digits.lower_quota(),
    {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==})

def mixed_root_fits(+a: Nat, +b: Nat, +c: Nat, +height: Nat, +factor: Nat, +side_pred: Nat, +upper: Nat, +lower: Nat,
  a_ok: {Nat.is_le(a, 18n) == True{} : Bool}, b_ok: {Nat.is_le(b, 18n) == True{} : Bool}, c_ok: {Nat.is_le(c, 18n) == True{} : Bool},
  covers: {Nat.is_le(19n, height) == True{} : Bool},
  coefficient: {Nat.is_le(Nat.add(Nat.mul(3n, 1296n), Nat.mul(3n, 1296n)), Nat.pow(factor, 4n)) == True{} : Bool},
  side: {Nat.mul(factor, Nat.pow(height, 2n)) == 1n+side_pred : Nat},
  up: {Nat.is_le(2n+side_pred, 1n+upper) == True{} : Bool}, lo: {Nat.is_le(1n+side_pred, 1n+lower) == True{} : Bool}) ->
  Laws.MixedRootBound<Filter.Mixed{Laws.buckets(a, b, c), Laws.buckets(a, b, c)}, upper, lower>:
  +mass = Filter.family_mass(Laws.buckets(a, b, c))
  +heights = Nat.pow(height, 8n)
  +coef = Nat.mul(3n, 1296n)
  +limit = Nat.mul(coef, heights)
  +double_coef = Nat.add(coef, coef)
  +single = root_coefficient(a, b, c, height, a_ok, b_ok, c_ok, covers)
  +both = A.le_right(Nat.add(mass, mass), Nat.add(limit, limit), Nat.mul(double_coef, heights),
    Equal.sym(Nat, Nat.mul(double_coef, heights), Nat.add(limit, limit), Wide.mul_left_sum(coef, coef, heights)),
    plus_le(mass, mass, limit, limit, single, single))
  +radix = Digits.radix_at(upper, lower)
  +actual = Nat.mul(factor, Nat.pow(height, 2n))
  Laws.MixedBounded{fits_product(Nat.add(mass, mass), height, factor, radix, double_coef, both, coefficient,
    A.le_left(1n+Nat.mul(1n+side_pred, 1n+side_pred), 1n+Nat.mul(actual, actual), radix,
      Equal.cong(Nat, Nat, h => 1n+Nat.mul(h, h), 1n+side_pred, actual, Equal.sym(Nat, actual, 1n+side_pred, side)),
      side_below(side_pred, upper, lower, up, lo)))}

def Laws.codec_mixed_cap_root_fits_two_digits():
  mixed_root_fits(16n, 17n, 18n, 20n, 10n, 3999n, Digits.upper_quota(), Digits.lower_quota(),
    {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==})
