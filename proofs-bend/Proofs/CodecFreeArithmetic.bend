import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Values
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeArithmeticLaws.bend as Laws
import ./CodecQuery.bend as Query

def bins(~D: Data, ~value: D -> Nat, lanes: Free.Bins<D>) -> Free.Bins<Nat>:
  Free.Bins{a, b, c, d} = lanes
  Free.Bins{value(a), value(b), value(c), value(d)}

def totals(~D: Data, ~value: D -> Nat, state: Free.Totals<D>) -> Free.Totals<Nat>:
  Free.Totals{leading, lanes} = state
  Free.Totals{leading, bins(~D, ~value, lanes)}

def bins_exact(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +w: Nat, +x: Nat, +y: Nat, +z: Nat,
  p: {a == w : Nat}, q: {b == x : Nat}, r: {c == y : Nat}, s: {d == z : Nat}) ->
  {Free.Bins{a, b, c, d} == Free.Bins{w, x, y, z} : Free.Bins<Nat>}:
  %p : {Free.Bins{a, b, c, d} == Free.Bins{_, x, y, z} : Free.Bins<Nat>}
  %q : {Free.Bins{a, b, c, d} == Free.Bins{a, _, y, z} : Free.Bins<Nat>}
  %r : {Free.Bins{a, b, c, d} == Free.Bins{a, b, _, z} : Free.Bins<Nat>}
  %s : {Free.Bins{a, b, c, d} == Free.Bins{a, b, c, _} : Free.Bins<Nat>}
  {==}

def lane_exact(~D: Data, ~value: D -> Nat, residue: Nat, lanes: Free.Bins<D>) ->
  {value(Free.bin(~D, residue, lanes)) == Free.bin(~Nat, residue, bins(~D, ~value, lanes)) : Nat}:
  match residue lanes:
    case 0n Free.Bins{_, _, _, _}: {==}
    case 1n Free.Bins{_, _, _, _}: {==}
    case 2n Free.Bins{_, _, _, _}: {==}
    case 3n+k Free.Bins{_, _, _, _}: {==}

def sum_map(~D: Data, ~add: D -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  +a: D, +b: D, +x: Nat, +y: Nat, p: {value(a) == x : Nat}, q: {value(b) == y : Nat}) ->
  {value(add(a, b)) == Nat.add(x, y) : Nat}:
  Equal.trans(Nat, value(add(a, b)), Nat.add(value(a), value(b)), Nat.add(x, y), add_ok(a, b), Query.sum_exact(value(a), value(b), x, y, p, q))

def two_map(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat},
  +a: Nat, +b: Nat, +x: D, +y: D) ->
  {value(add(scale(a, x), scale(b, y))) == Nat.add(Nat.mul(a, value(x)), Nat.mul(b, value(y))) : Nat}:
  sum_map(~D, ~add, ~value, ~add_ok, scale(a, x), scale(b, y), Nat.mul(a, value(x)), Nat.mul(b, value(y)), scale_ok(a, x), scale_ok(b, y))

def dot_map(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat},
  lanes: Free.Bins<D>, +a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {value(Free.dot_four(~D, ~add, ~scale, lanes, a, b, c, d)) ==
    Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, bins(~D, ~value, lanes), a, b, c, d) : Nat}:
  Free.Bins{+w, +x, +y, +z} = lanes
  sum_map(~D, ~add, ~value, ~add_ok, add(scale(a, w), scale(b, x)), add(scale(c, y), scale(d, z)),
    Nat.add(Nat.mul(a, value(w)), Nat.mul(b, value(x))), Nat.add(Nat.mul(c, value(y)), Nat.mul(d, value(z))),
    two_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, a, b, w, x), two_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, c, d, y, z))

def four_map(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat},
  +lanes: Free.Bins<D>, +a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {bins(~D, ~value, Free.convolve(~D, ~add, ~scale, 4n, lanes, Free.Bins{a, b, c, d}, Free.bin(~D, 0n, lanes))) ==
    Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, 4n, bins(~D, ~value, lanes), Free.Bins{a, b, c, d}, 0n) : Free.Bins<Nat>}:
  +plain = bins(~D, ~value, lanes)
  bins_exact(value(Free.dot_four(~D, ~add, ~scale, lanes, a, d, c, b)), value(Free.dot_four(~D, ~add, ~scale, lanes, b, a, d, c)),
    value(Free.dot_four(~D, ~add, ~scale, lanes, c, b, a, d)), value(Free.dot_four(~D, ~add, ~scale, lanes, d, c, b, a)),
    Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, a, d, c, b), Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, b, a, d, c),
    Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, c, b, a, d), Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, d, c, b, a),
    dot_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, lanes, a, d, c, b), dot_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, lanes, b, a, d, c),
    dot_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, lanes, c, b, a, d), dot_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, lanes, d, c, b, a))

def convolve_map(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat},
  +modulus: Nat, +lanes: Free.Bins<D>, +weights: Free.Bins<Nat>, +zero: D) ->
  {bins(~D, ~value, Free.convolve(~D, ~add, ~scale, modulus, lanes, weights, zero)) ==
    Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, bins(~D, ~value, lanes), weights, value(zero)) : Free.Bins<Nat>}:
  match modulus lanes weights:
    case 1n Free.Bins{+a, _, _, _} Free.Bins{+u, _, _, _}:
      Equal.cong(Nat, Free.Bins<Nat>, first => Free.Bins{first, value(zero), value(zero), value(zero)},
        value(scale(u, a)), Nat.mul(u, value(a)), scale_ok(u, a))
    case 2n Free.Bins{+a, +b, _, _} Free.Bins{+u, +v, _, _}:
      +empty = value(zero)
      bins_exact(value(add(scale(u, a), scale(v, b))), value(add(scale(v, a), scale(u, b))), empty, empty,
        Nat.add(Nat.mul(u, value(a)), Nat.mul(v, value(b))), Nat.add(Nat.mul(v, value(a)), Nat.mul(u, value(b))), empty, empty,
        two_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, u, v, a, b),
        two_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, v, u, a, b), {==}, {==})
    case 0n _ Free.Bins{a, b, c, d}: four_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, lanes, a, b, c, d)
    case 3n+k _ Free.Bins{a, b, c, d}: four_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, lanes, a, b, c, d)

def admit_map(~D: Data, ~add: D -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  leading: Bool, +lanes: Free.Bins<D>, +one: D) ->
  {bins(~D, ~value, Free.admit_leading(~D, ~add, leading, lanes, one)) ==
    Free.admit_leading(~Nat, ~Sweep.scalar_add, leading, bins(~D, ~value, lanes), value(one)) : Free.Bins<Nat>}:
  match leading lanes:
    case False{} _: {==}
    case True{} Free.Bins{+a, +b, +c, +d}:
      Equal.cong(Nat, Free.Bins<Nat>, v => Free.Bins{v, value(b), value(c), value(d)}, value(add(a, one)),
        Nat.add(value(a), value(one)), add_ok(a, one))

def advance_map(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat},
  +suffix: Nat, +modulus: Nat, +row: Free.Row, +state: Free.Totals<D>, +zero: D, +one: D) ->
  {totals(~D, ~value, Free.advance(~D, ~add, ~scale, suffix, modulus, row, state, zero, one)) ==
    Free.advance(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, suffix, modulus, row, totals(~D, ~value, state), value(zero), value(one)) : Free.Totals<Nat>}:
  Free.Totals{+leading, +lanes} = state
  +weights = Free.coefficients(suffix, 0n, 1n, 1n+suffix, modulus, row, Free.zero_bins(~Nat, 0n))
  +source = Free.admit_leading(~D, ~add, leading, lanes, one)
  +mapped = bins(~D, ~value, source)
  +target = Free.admit_leading(~Nat, ~Sweep.scalar_add, leading, bins(~D, ~value, lanes), value(one))
  +z = value(zero)
  Equal.cong(Free.Bins<Nat>, Free.Totals<Nat>, v => Free.Totals{Bool.and(leading, Free.may_be_empty(row)), v},
    bins(~D, ~value, Free.convolve(~D, ~add, ~scale, modulus, source, weights, zero)),
    Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, target, weights, z),
    Equal.trans(Free.Bins<Nat>, bins(~D, ~value, Free.convolve(~D, ~add, ~scale, modulus, source, weights, zero)),
      Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, mapped, weights, z),
      Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, target, weights, z),
      convolve_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, modulus, source, weights, zero),
      Equal.cong(Free.Bins<Nat>, Free.Bins<Nat>, v => Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, v, weights, z),
        mapped, target, admit_map(~D, ~add, ~value, ~add_ok, leading, lanes, one))))

def scan_map(~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  ~scale_ok: @+factor: Nat -> @+mass: D -> {value(scale(factor, mass)) == Nat.mul(factor, value(mass)) : Nat},
  +rows: Nat, +suffix: Nat, +modulus: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  +state: Free.Totals<D>, +zero: D, +one: D) ->
  {totals(~D, ~value, Free.scan(~D, ~add, ~scale, rows, suffix, modulus, ones, zeros, common, occupied, state, zero, one)) ==
    Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
      totals(~D, ~value, state), value(zero), value(one)) : Free.Totals<Nat>}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +row = Free.row_masks(k, ones, zeros, common, occupied)
      +next = Free.advance(~D, ~add, ~scale, suffix, modulus, row, state, zero, one)
      +z = value(zero)
      +o = value(one)
      +left = totals(~D, ~value, next)
      +right = Free.advance(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, suffix, modulus, row, totals(~D, ~value, state), z, o)
      Equal.trans(Free.Totals<Nat>, totals(~D, ~value, Free.scan(~D, ~add, ~scale, k, suffix, modulus, ones, zeros, common, occupied, next, zero, one)),
        Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, k, suffix, modulus, ones, zeros, common, occupied, left, z, o),
        Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, k, suffix, modulus, ones, zeros, common, occupied, right, z, o),
        scan_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, k, suffix, modulus, ones, zeros, common, occupied, next, zero, one),
        Equal.cong(Free.Totals<Nat>, Free.Totals<Nat>, v => Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, k, suffix, modulus,
          ones, zeros, common, occupied, v, z, o), left, right,
          advance_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, suffix, modulus, row, state, zero, one)))

def finish_map(~D: Data, ~add: D -> D -> D, ~value: D -> Nat,
  ~add_ok: @+a: D -> @+b: D -> {value(add(a, b)) == Nat.add(value(a), value(b)) : Nat},
  +need: Nat, +state: Free.Totals<D>, +one: D) ->
  {value(Free.finish(~D, ~add, need, state, one)) ==
    Free.finish(~Nat, ~Sweep.scalar_add, need, totals(~D, ~value, state), value(one)) : Nat}:
  Free.Totals{+leading, +lanes} = state
  +source = Free.admit_leading(~D, ~add, leading, lanes, one)
  +middle = bins(~D, ~value, source)
  +target = Free.admit_leading(~Nat, ~Sweep.scalar_add, leading, bins(~D, ~value, lanes), value(one))
  Equal.trans(Nat, value(Free.bin(~D, need, source)), Free.bin(~Nat, need, middle), Free.bin(~Nat, need, target),
    lane_exact(~D, ~value, need, source),
    Equal.cong(Free.Bins<Nat>, Nat, v => Free.bin(~Nat, need, v), middle, target, admit_map(~D, ~add, ~value, ~add_ok, leading, lanes, one)))

def Laws.codec_free_row_count_arithmetic_exact(D, add, scale, lift, value, add_ok, scale_ok, lift_ok,
  rows, suffix, modulus, need, ones, zeros, common, occupied):
  +zero = lift(0n)
  +one = lift(1n)
  +z = value(zero)
  +o = value(one)
  +state = {Free.Totals{True{}, Free.zero_bins(~D, zero)} : Free.Totals<D>}
  +scan = Free.scan(~D, ~add, ~scale, rows, suffix, modulus, ones, zeros, common, occupied, state, zero, one)
  +mapped = totals(~D, ~value, scan)
  +plain = Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
    totals(~D, ~value, state), z, o)
  %lift_ok(0n) : {value(Free.finish(~D, ~add, need, scan, one)) ==
    Free.finish(~Nat, ~Sweep.scalar_add, need,
      Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
        Free.Totals{True{}, Free.zero_bins(~Nat, _)}, _ , 1n), 1n) : Nat}
  %lift_ok(1n) : {value(Free.finish(~D, ~add, need, scan, one)) ==
    Free.finish(~Nat, ~Sweep.scalar_add, need,
      Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
        Free.Totals{True{}, Free.zero_bins(~Nat, z)}, z, _), _) : Nat}
  Equal.trans(Nat, value(Free.finish(~D, ~add, need, scan, one)), Free.finish(~Nat, ~Sweep.scalar_add, need, mapped, o),
    Free.finish(~Nat, ~Sweep.scalar_add, need, plain, o), finish_map(~D, ~add, ~value, ~add_ok, need, scan, one),
    Equal.cong(Free.Totals<Nat>, Nat, v => Free.finish(~Nat, ~Sweep.scalar_add, need, v, o), mapped, plain,
      scan_map(~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, rows, suffix, modulus, ones, zeros, common, occupied, state, zero, one)))


def weighted_value(+lower: Nat, +upper: Nat, +factor: Nat, +mass: Digits.Number) ->
  {Values.value(Digits.radix_at(upper, lower), Digits.scale_weight_at(lower, upper, factor, mass)) ==
    Nat.mul(factor, Values.value(Digits.radix_at(upper, lower), mass)) : Nat}:
  +base = Digits.radix_at(upper, lower)
  +runtime = Digits.scale_weight_at(lower, upper, factor, mass)
  +scalar = Digits.scale_at(base, factor, mass)
  Equal.trans(Nat, Values.value(base, runtime), Values.value(base, scalar), Nat.mul(factor, Values.value(base, mass)),
    Equal.cong(Digits.Number, Nat, n => Values.value(base, n), runtime, scalar,
      Values.codec_digits_scale_weight_exact(lower, upper, factor, mass)),
    Values.codec_digits_scale_exact(DigitProofs.combined_quota(lower, upper), factor, mass))

def Laws.codec_free_row_wide_at_matches_scalar(lower, upper, rows, suffix, modulus, need, ones, zeros, common, occupied):
  Laws.codec_free_row_count_arithmetic_exact(~Digits.Number,
    ~a => b => Digits.add_at(Digits.radix_at(upper, lower), a, b),
    ~f => a => Digits.scale_weight_at(lower, upper, f, a),
    ~a => Digits.from_nat_at(Digits.radix_at(upper, lower), a),
    ~n => Values.value(Digits.radix_at(upper, lower), n),
    ~+a => +b => Values.codec_digits_add_exact(DigitProofs.combined_quota(lower, upper), a, b),
    ~+f => +a => weighted_value(lower, upper, f, a),
    ~+n => Values.codec_digits_lift_exact(DigitProofs.combined_quota(lower, upper), n),
    rows, suffix, modulus, need, ones, zeros, common, occupied)
