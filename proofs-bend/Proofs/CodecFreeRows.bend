import Base
import ./Arithmetic.bend as N
import ./CodecBinomialLaws.bend as Binomial
import ./CodecBinomial.bend as BinomialProof
import ./CodecWide.bend as Wide
import ./CodecQuery.bend as Query
import ./PotentialCount.bend as Order
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLaws.bend as Sweep
import ./CodecFreeRowsLaws.bend as Laws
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

def put_weight_first(+value: Nat, +weight: Nat, +tail: Nat) ->
  {Nat.add(Nat.add(value, weight), tail) == Nat.add(weight, Nat.add(value, tail)) : Nat}:
  Equal.trans(Nat, Nat.add(Nat.add(value, weight), tail), Nat.add(Nat.add(weight, value), tail), Nat.add(weight, Nat.add(value, tail)),
    Equal.cong(Nat, Nat, v => Nat.add(v, tail), Nat.add(value, weight), Nat.add(weight, value), N.add_comm(value, weight)),
    N.add_assoc(weight, value, tail))

def carry_weight(+prefix: Nat, +weight: Nat, +prior: Nat, +new: Nat, added: {new == Nat.add(weight, prior) : Nat}) ->
  {Nat.add(prefix, new) == Nat.add(weight, Nat.add(prefix, prior)) : Nat}:
  Equal.trans(Nat, Nat.add(prefix, new), Nat.add(prefix, Nat.add(weight, prior)), Nat.add(weight, Nat.add(prefix, prior)),
    Equal.cong(Nat, Nat, t => Nat.add(prefix, t), new, Nat.add(weight, prior), added), N.add_swap(prefix, weight, prior))

def record_mass(+residue: Nat, +weight: Nat, +values: Free.Bins<Nat>) ->
  {Laws.total_weight(Free.record(True{}, residue, weight, values)) == Nat.add(weight, Laws.total_weight(values)) : Nat}:
  match residue values:
    case 0n Free.Bins{a, b, c, d}: put_weight_first(a, weight, Nat.add(b, Nat.add(c, d)))
    case 1n Free.Bins{+a, +b, c, d}:
      +tail = Nat.add(c, d)
      carry_weight(a, weight, Nat.add(b, tail), Nat.add(Nat.add(b, weight), tail), put_weight_first(b, weight, tail))
    case 2n Free.Bins{+a, +b, +c, +d}:
      +old = Nat.add(c, d)
      +new = Nat.add(Nat.add(c, weight), d)
      carry_weight(a, weight, Nat.add(b, old), Nat.add(b, new),
        carry_weight(b, weight, old, new, put_weight_first(c, weight, d)))
    case 3n+k Free.Bins{+a, +b, +c, +d}:
      +new = Nat.add(d, weight)
      +row = Nat.add(c, d)
      +next = Nat.add(c, new)
      carry_weight(a, weight, Nat.add(b, row), Nat.add(b, next),
        carry_weight(b, weight, row, next, carry_weight(c, weight, d, new, N.add_comm(d, weight))))

def record_bound(legal: Bool, +residue: Nat, +weight: Nat, +values: Free.Bins<Nat>) ->
  {Nat.is_le(Laws.total_weight(Free.record(legal, residue, weight, values)), Nat.add(weight, Laws.total_weight(values))) == True{} : Bool}:
  match legal:
    case False{}: Wide.le_right_term(weight, Laws.total_weight(values))
    case True{}:
      +total = Nat.add(weight, Laws.total_weight(values))
      N.le_left(total, Laws.total_weight(Free.record(True{}, residue, weight, values)), total,
        Equal.sym(Nat, Laws.total_weight(Free.record(True{}, residue, weight, values)), total, record_mass(residue, weight, values)),
        N.le_refl(total))

def two_records(+first: Bool, +second: Bool, +a: Nat, +b: Nat, +weight: Nat, +values: Free.Bins<Nat>) ->
  {Nat.is_le(Laws.total_weight(Free.record(second, b, weight, Free.record(first, a, weight, values))),
    Nat.add(weight, Nat.add(weight, Laws.total_weight(values)))) == True{} : Bool}:
  +mid = Free.record(first, a, weight, values)
  +saved = Laws.total_weight(mid)
  +cap = Nat.add(weight, Laws.total_weight(values))
  N.le_trans(Laws.total_weight(Free.record(second, b, weight, mid)), Nat.add(weight, saved), Nat.add(weight, cap),
    record_bound(second, b, weight, mid), Order.add_left(weight, saved, cap, record_bound(first, a, weight, values)))

def row_bound(+width: Nat, +modulus: Nat, +chosen: Nat, +weight: Nat, +row: Free.Row, +values: Free.Bins<Nat>) ->
  {Nat.is_le(Laws.total_weight(Free.nonempty(width, modulus, chosen, weight, row, values)),
    Nat.add(weight, Nat.add(weight, Laws.total_weight(values)))) == True{} : Bool}:
  Free.Row{empty, one, +full, +occupied, above} = row
  two_records(Bool.and(empty, Free.allows_row(width, chosen, full, occupied, True{})),
    Bool.and(one, Free.allows_row(width, 1n+chosen, full, occupied, True{})),
    Nat.mod(chosen, modulus), Nat.mod(1n+chosen, modulus), weight, values)

def double_value(+n: Nat) -> {Nat.mul(2n, n) == Nat.add(n, n) : Nat}:
  Equal.cong(Nat, Nat, x => Nat.add(n, x), Nat.add(n, 0n), n, N.add_zero(n))

def twice_plus(+weight: Nat, +mass: Nat) ->
  {Nat.add(weight, Nat.add(weight, mass)) == Nat.add(Nat.mul(2n, weight), mass) : Nat}:
  +pair = Nat.add(weight, weight)
  +twice = Nat.mul(2n, weight)
  Equal.trans(Nat, Nat.add(weight, Nat.add(weight, mass)), Nat.add(pair, mass), Nat.add(twice, mass),
    Equal.sym(Nat, Nat.add(pair, mass), Nat.add(weight, Nat.add(weight, mass)), N.add_assoc(weight, weight, mass)),
    Equal.cong(Nat, Nat, n => Nat.add(n, mass), pair, twice, Equal.sym(Nat, twice, pair, double_value(weight))))

def sum_budget(+head: Nat, +tail: Nat, +mass: Nat) ->
  {Nat.add(Nat.mul(2n, tail), Nat.add(head, Nat.add(head, mass))) == Nat.add(Nat.mul(2n, Nat.add(head, tail)), mass) : Nat}:
  +left = Nat.mul(2n, tail)
  +right = Nat.mul(2n, head)
  +total = Nat.mul(2n, Nat.add(head, tail))
  Equal.trans(Nat, Nat.add(left, Nat.add(head, Nat.add(head, mass))), Nat.add(left, Nat.add(right, mass)), Nat.add(total, mass),
    Equal.cong(Nat, Nat, n => Nat.add(left, n), Nat.add(head, Nat.add(head, mass)), Nat.add(right, mass), twice_plus(head, mass)),
    Equal.trans(Nat, Nat.add(left, Nat.add(right, mass)), Nat.add(Nat.add(right, left), mass), Nat.add(total, mass),
      Equal.sym(Nat, Nat.add(Nat.add(right, left), mass), Nat.add(left, Nat.add(right, mass)), put_weight_first(right, left, mass)),
      Equal.cong(Nat, Nat, n => Nat.add(n, mass), Nat.add(right, left), total,
        Equal.sym(Nat, total, Nat.add(right, left), Wide.mul_right_sum(2n, head, tail)))))

def replace_limit(+actual: Nat, +limit: Nat, +new: Nat, eq: {limit == new : Nat},
  fits: {Nat.is_le(actual, limit) == True{} : Bool}) -> {Nat.is_le(actual, new) == True{} : Bool}:
  %eq : {Nat.is_le(actual, _) == True{} : Bool}
  fits

def coefficients_bound(+spare: Nat, +chosen: Nat, +width: Nat, +modulus: Nat, +row: Free.Row, +values: Free.Bins<Nat>) ->
  {Nat.is_le(Laws.total_weight(Laws.exact_coefficients(spare, chosen, width, modulus, row, values)),
    Nat.add(Nat.mul(2n, Binomial.suffix_weight(spare, chosen)), Laws.total_weight(values))) == True{} : Bool}:
  match spare:
    case 0n:
      +w = Binomial.choices(chosen, 0n)
      +initial = Laws.total_weight(values)
      replace_limit(Laws.total_weight(Free.nonempty(width, modulus, chosen, w, row, values)),
        Nat.add(w, Nat.add(w, initial)), Nat.add(Nat.mul(2n, w), initial), twice_plus(w, initial),
        row_bound(width, modulus, chosen, w, row, values))
    case 1n++k:
      +w = Binomial.choices(chosen, 1n+k)
      +rest = Binomial.suffix_weight(k, 1n+chosen)
      +future = Nat.mul(2n, rest)
      +initial = Laws.total_weight(values)
      +next = Free.nonempty(width, modulus, chosen, w, row, values)
      +start = Laws.total_weight(next)
      +end = Laws.total_weight(Laws.exact_coefficients(k, 1n+chosen, width, modulus, row, next))
      +small = Nat.add(w, Nat.add(w, initial))
      +goal = Nat.add(Nat.mul(2n, Nat.add(w, rest)), initial)
      replace_limit(end, Nat.add(future, small), goal, sum_budget(w, rest, initial),
        N.le_trans(end, Nat.add(future, start), Nat.add(future, small), coefficients_bound(k, 1n+chosen, width, modulus, row, next),
          Order.add_left(future, start, small, row_bound(width, modulus, chosen, w, row, values))))

def Laws.codec_free_row_total_weight_bounded(suffix, modulus, row):
  +width = {1n+suffix : Nat}
  +bins = Free.zero_bins(~Nat, 0n)
  +executable = Free.coefficients(suffix, 0n, 1n, width, modulus, row, bins)
  +spec = Laws.exact_coefficients(suffix, 0n, width, modulus, row, bins)
  +total = Binomial.suffix_weight(suffix, 0n)
  +limit = Nat.mul(2n, total)
  +target = Nat.pow(2n, width)
  +mass = Laws.total_weight(spec)
  +proof = Laws.codec_free_row_coefficients_exact(suffix, 0n, width, modulus, row, bins)
  N.le_left(mass, Laws.total_weight(executable), target,
    Equal.cong(Free.Bins<Nat>, Nat, Laws.total_weight, spec, executable, Equal.sym(Free.Bins<Nat>, executable, spec, proof)),
    replace_limit(mass, Nat.add(limit, 0n), target,
      Equal.trans(Nat, Nat.add(limit, 0n), limit, target, N.add_zero(limit),
        Equal.cong(Nat, Nat, n => Nat.mul(2n, n), total, Nat.pow(2n, suffix), Binomial.codec_binomial_total_exact(suffix))),
      coefficients_bound(suffix, 0n, width, modulus, row, bins)))

def head_within(+head: Nat, +tail: Nat) -> {Nat.is_le(head, Nat.add(head, tail)) == True{} : Bool}:
  replace_limit(head, Nat.add(tail, head), Nat.add(head, tail), N.add_comm(tail, head), Wide.le_right_term(tail, head))

def with_prefix(+actual: Nat, +prefix: Nat, +tail: Nat, within: {Nat.is_le(actual, tail) == True{} : Bool}) ->
  {Nat.is_le(actual, Nat.add(prefix, tail)) == True{} : Bool}:
  N.le_trans(actual, tail, Nat.add(prefix, tail), within, Wide.le_right_term(prefix, tail))

def lane_within_total(+residue: Nat, +bins: Free.Bins<Nat>) ->
  {Nat.is_le(Free.bin(~Nat, residue, bins), Laws.total_weight(bins)) == True{} : Bool}:
  match residue bins:
    case 0n Free.Bins{a, b, c, d}: head_within(a, Nat.add(b, Nat.add(c, d)))
    case 1n Free.Bins{a, +b, +c, +d}:
      with_prefix(b, a, Nat.add(b, Nat.add(c, d)), head_within(b, Nat.add(c, d)))
    case 2n Free.Bins{a, +b, +c, +d}:
      with_prefix(c, a, Nat.add(b, Nat.add(c, d)), with_prefix(c, b, Nat.add(c, d), head_within(c, d)))
    case 3n+k Free.Bins{a, +b, +c, +d}:
      with_prefix(d, a, Nat.add(b, Nat.add(c, d)), with_prefix(d, b, Nat.add(c, d), Wide.le_right_term(c, d)))

def Laws.codec_free_row_catalog_weight_bounded(suffix, modulus, row, residue, width_ok):
  +width = {1n+suffix : Nat}
  +bins = Free.coefficients(suffix, 0n, 1n, width, modulus, row, Free.zero_bins(~Nat, 0n))
  +lane = Free.bin(~Nat, residue, bins)
  +total = Laws.total_weight(bins)
  +cap = Nat.pow(2n, width)
  N.le_trans(lane, total, Nat.pow(2n, 14n), lane_within_total(residue, bins),
    N.le_trans(total, cap, Nat.pow(2n, 14n), Laws.codec_free_row_total_weight_bounded(suffix, modulus, row),
      Wide.pow_exponent(width, 14n, 2n, width_ok, {==})))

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

def Laws.codec_free_row_convolve_four_exact(values, weights):
  Free.Bins{w, x, y, z} = values
  Free.Bins{a, b, c, d} = weights
  {==}

def Laws.codec_free_row_finish_exact(need, leading, values):
  match need leading values:
    case r False{} Free.Bins{+a, +b, +c, +d}:
      +mass = Free.bin(~Nat, r, Free.Bins{a, b, c, d})
      Equal.sym(Nat, Nat.add(mass, 0n), mass, N.add_zero(mass))
    case 0n True{} Free.Bins{a, b, c, d}: {==}
    case 1n True{} Free.Bins{a, +b, c, d}: Equal.sym(Nat, Nat.add(b, 0n), b, N.add_zero(b))
    case 2n True{} Free.Bins{a, b, +c, d}: Equal.sym(Nat, Nat.add(c, 0n), c, N.add_zero(c))
    case 3n+k True{} Free.Bins{a, b, c, +d}: Equal.sym(Nat, Nat.add(d, 0n), d, N.add_zero(d))
