import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Values
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeArithmeticLaws.bend as Laws
import ./CodecQuery.bend as Query

def bins(~E: Data, ~D: Data, ~value: E -> D -> Nat, +env: E, lanes: Free.Bins<D>) -> Free.Bins<Nat>:
  Free.Bins{a, b, c, d} = lanes
  Free.Bins{value(env, a), value(env, b), value(env, c), value(env, d)}

def totals(~E: Data, ~D: Data, ~value: E -> D -> Nat, +env: E, state: Free.Totals<D>) -> Free.Totals<Nat>:
  Free.Totals{leading, lanes} = state
  Free.Totals{leading, bins(~E, ~D, ~value, env, lanes)}

def bins_exact(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +w: Nat, +x: Nat, +y: Nat, +z: Nat,
  p: {a == w : Nat}, q: {b == x : Nat}, r: {c == y : Nat}, s: {d == z : Nat}) ->
  {Free.Bins{a, b, c, d} == Free.Bins{w, x, y, z} : Free.Bins<Nat>}:
  %p : {Free.Bins{a, b, c, d} == Free.Bins{_, x, y, z} : Free.Bins<Nat>}
  %q : {Free.Bins{a, b, c, d} == Free.Bins{a, _, y, z} : Free.Bins<Nat>}
  %r : {Free.Bins{a, b, c, d} == Free.Bins{a, b, _, z} : Free.Bins<Nat>}
  %s : {Free.Bins{a, b, c, d} == Free.Bins{a, b, c, _} : Free.Bins<Nat>}
  {==}

def lane_exact(~E: Data, ~D: Data, ~value: E -> D -> Nat, +env: E, residue: Nat, lanes: Free.Bins<D>) ->
  {value(env, Free.bin(~D, residue, lanes)) == Free.bin(~Nat, residue, bins(~E, ~D, ~value, env, lanes)) : Nat}:
  match residue lanes:
    case 0n Free.Bins{_, _, _, _}: {==}
    case 1n Free.Bins{_, _, _, _}: {==}
    case 2n Free.Bins{_, _, _, _}: {==}
    case 3n+k Free.Bins{_, _, _, _}: {==}

def sum_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  +env: E, +a: D, +b: D, +x: Nat, +y: Nat, p: {value(env, a) == x : Nat}, q: {value(env, b) == y : Nat}) ->
  {value(env, add(a, b)) == Nat.add(x, y) : Nat}:
  Equal.trans(Nat, value(env, add(a, b)), Nat.add(value(env, a), value(env, b)), Nat.add(x, y), add_ok(env, a, b), Query.sum_exact(value(env, a), value(env, b), x, y, p, q))

def two_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  ~scale_ok: Laws.ScaleValues(~E,~D,~scale,~value),
  +env: E, +a: Nat, +b: Nat, +x: D, +y: D) ->
  {value(env, add(scale(a, x), scale(b, y))) == Nat.add(Nat.mul(a, value(env, x)), Nat.mul(b, value(env, y))) : Nat}:
  sum_map(~E, ~D, ~add, ~value, ~add_ok, env, scale(a, x), scale(b, y), Nat.mul(a, value(env, x)), Nat.mul(b, value(env, y)), scale_ok(env, a, x), scale_ok(env, b, y))

def dot_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  ~scale_ok: Laws.ScaleValues(~E,~D,~scale,~value),
  +env: E, lanes: Free.Bins<D>, +a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {value(env, Free.dot_four(~D, ~add, ~scale, lanes, a, b, c, d)) ==
    Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, bins(~E, ~D, ~value, env, lanes), a, b, c, d) : Nat}:
  Free.Bins{+w, +x, +y, +z} = lanes
  sum_map(~E, ~D, ~add, ~value, ~add_ok, env, add(scale(a, w), scale(b, x)), add(scale(c, y), scale(d, z)),
    Nat.add(Nat.mul(a, value(env, w)), Nat.mul(b, value(env, x))), Nat.add(Nat.mul(c, value(env, y)), Nat.mul(d, value(env, z))),
    two_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, a, b, w, x), two_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, c, d, y, z))

def four_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  ~scale_ok: Laws.ScaleValues(~E,~D,~scale,~value),
  +env: E, +lanes: Free.Bins<D>, +a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {bins(~E, ~D, ~value, env, Free.convolve(~D, ~add, ~scale, 4n, lanes, Free.Bins{a, b, c, d}, Free.bin(~D, 0n, lanes))) ==
    Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, 4n, bins(~E, ~D, ~value, env, lanes), Free.Bins{a, b, c, d}, 0n) : Free.Bins<Nat>}:
  +plain = bins(~E, ~D, ~value, env, lanes)
  bins_exact(value(env, Free.dot_four(~D, ~add, ~scale, lanes, a, d, c, b)), value(env, Free.dot_four(~D, ~add, ~scale, lanes, b, a, d, c)),
    value(env, Free.dot_four(~D, ~add, ~scale, lanes, c, b, a, d)), value(env, Free.dot_four(~D, ~add, ~scale, lanes, d, c, b, a)),
    Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, a, d, c, b), Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, b, a, d, c),
    Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, c, b, a, d), Free.dot_four(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, plain, d, c, b, a),
    dot_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, lanes, a, d, c, b), dot_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, lanes, b, a, d, c),
    dot_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, lanes, c, b, a, d), dot_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, lanes, d, c, b, a))

def convolve_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  ~scale_ok: Laws.ScaleValues(~E,~D,~scale,~value),
  +env: E, +modulus: Nat, +lanes: Free.Bins<D>, +weights: Free.Bins<Nat>, +zero: D) ->
  {bins(~E, ~D, ~value, env, Free.convolve(~D, ~add, ~scale, modulus, lanes, weights, zero)) ==
    Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, bins(~E, ~D, ~value, env, lanes), weights, value(env, zero)) : Free.Bins<Nat>}:
  match modulus lanes weights:
    case 1n Free.Bins{+a, _, _, _} Free.Bins{+u, _, _, _}:
      Equal.cong(Nat, Free.Bins<Nat>, first => Free.Bins{first, value(env, zero), value(env, zero), value(env, zero)},
        value(env, scale(u, a)), Nat.mul(u, value(env, a)), scale_ok(env, u, a))
    case 2n Free.Bins{+a, +b, _, _} Free.Bins{+u, +v, _, _}:
      +empty = value(env, zero)
      bins_exact(value(env, add(scale(u, a), scale(v, b))), value(env, add(scale(v, a), scale(u, b))), empty, empty,
        Nat.add(Nat.mul(u, value(env, a)), Nat.mul(v, value(env, b))), Nat.add(Nat.mul(v, value(env, a)), Nat.mul(u, value(env, b))), empty, empty,
        two_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, u, v, a, b),
        two_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, v, u, a, b), {==}, {==})
    case 0n _ Free.Bins{a, b, c, d}: four_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, lanes, a, b, c, d)
    case 3n+k _ Free.Bins{a, b, c, d}: four_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, lanes, a, b, c, d)

def admit_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  +env: E, leading: Bool, +lanes: Free.Bins<D>, +one: D) ->
  {bins(~E, ~D, ~value, env, Free.admit_leading(~D, ~add, leading, lanes, one)) ==
    Free.admit_leading(~Nat, ~Sweep.scalar_add, leading, bins(~E, ~D, ~value, env, lanes), value(env, one)) : Free.Bins<Nat>}:
  match leading lanes:
    case False{} _: {==}
    case True{} Free.Bins{+a, +b, +c, +d}:
      Equal.cong(Nat, Free.Bins<Nat>, v => Free.Bins{v, value(env, b), value(env, c), value(env, d)}, value(env, add(a, one)),
        Nat.add(value(env, a), value(env, one)), add_ok(env, a, one))

def advance_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  ~scale_ok: Laws.ScaleValues(~E,~D,~scale,~value),
  +env: E, +suffix: Nat, +modulus: Nat, +row: Free.Row, +state: Free.Totals<D>, +zero: D, +one: D) ->
  {totals(~E, ~D, ~value, env, Free.advance(~D, ~add, ~scale, suffix, modulus, row, state, zero, one)) ==
    Free.advance(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, suffix, modulus, row, totals(~E, ~D, ~value, env, state), value(env, zero), value(env, one)) : Free.Totals<Nat>}:
  Free.Totals{+leading, +lanes} = state
  +weights = Free.coefficients(suffix, 0n, 1n, 1n+suffix, modulus, row, Free.zero_bins(~Nat, 0n))
  +source = Free.admit_leading(~D, ~add, leading, lanes, one)
  +mapped = bins(~E, ~D, ~value, env, source)
  +target = Free.admit_leading(~Nat, ~Sweep.scalar_add, leading, bins(~E, ~D, ~value, env, lanes), value(env, one))
  +z = value(env, zero)
  Equal.cong(Free.Bins<Nat>, Free.Totals<Nat>, v => Free.Totals{Bool.and(leading, Free.may_be_empty(row)), v},
    bins(~E, ~D, ~value, env, Free.convolve(~D, ~add, ~scale, modulus, source, weights, zero)),
    Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, target, weights, z),
    Equal.trans(Free.Bins<Nat>, bins(~E, ~D, ~value, env, Free.convolve(~D, ~add, ~scale, modulus, source, weights, zero)),
      Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, mapped, weights, z),
      Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, target, weights, z),
      convolve_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, modulus, source, weights, zero),
      Equal.cong(Free.Bins<Nat>, Free.Bins<Nat>, v => Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, modulus, v, weights, z),
        mapped, target, admit_map(~E, ~D, ~add, ~value, ~add_ok, env, leading, lanes, one))))

def scan_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~scale: Nat -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  ~scale_ok: Laws.ScaleValues(~E,~D,~scale,~value),
  +env: E, +rows: Nat, +suffix: Nat, +modulus: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  +state: Free.Totals<D>, +zero: D, +one: D) ->
  {totals(~E, ~D, ~value, env, Free.scan(~D, ~add, ~scale, rows, suffix, modulus, ones, zeros, common, occupied, state, zero, one)) ==
    Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
      totals(~E, ~D, ~value, env, state), value(env, zero), value(env, one)) : Free.Totals<Nat>}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +row = Free.row_masks(k, ones, zeros, common, occupied)
      +next = Free.advance(~D, ~add, ~scale, suffix, modulus, row, state, zero, one)
      +z = value(env, zero)
      +o = value(env, one)
      +left = totals(~E, ~D, ~value, env, next)
      +right = Free.advance(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, suffix, modulus, row, totals(~E, ~D, ~value, env, state), z, o)
      Equal.trans(Free.Totals<Nat>, totals(~E, ~D, ~value, env, Free.scan(~D, ~add, ~scale, k, suffix, modulus, ones, zeros, common, occupied, next, zero, one)),
        Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, k, suffix, modulus, ones, zeros, common, occupied, left, z, o),
        Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, k, suffix, modulus, ones, zeros, common, occupied, right, z, o),
        scan_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, k, suffix, modulus, ones, zeros, common, occupied, next, zero, one),
        Equal.cong(Free.Totals<Nat>, Free.Totals<Nat>, v => Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, k, suffix, modulus,
          ones, zeros, common, occupied, v, z, o), left, right,
          advance_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, suffix, modulus, row, state, zero, one)))

def finish_map(~E: Data, ~D: Data, ~add: D -> D -> D, ~value: E -> D -> Nat,
  ~add_ok: Laws.AddValues(~E,~D,~add,~value),
  +env: E, +need: Nat, +state: Free.Totals<D>, +one: D) ->
  {value(env, Free.finish(~D, ~add, need, state, one)) ==
    Free.finish(~Nat, ~Sweep.scalar_add, need, totals(~E, ~D, ~value, env, state), value(env, one)) : Nat}:
  Free.Totals{+leading, +lanes} = state
  +source = Free.admit_leading(~D, ~add, leading, lanes, one)
  +middle = bins(~E, ~D, ~value, env, source)
  +target = Free.admit_leading(~Nat, ~Sweep.scalar_add, leading, bins(~E, ~D, ~value, env, lanes), value(env, one))
  Equal.trans(Nat, value(env, Free.bin(~D, need, source)), Free.bin(~Nat, need, middle), Free.bin(~Nat, need, target),
    lane_exact(~E, ~D, ~value, env, need, source),
    Equal.cong(Free.Bins<Nat>, Nat, v => Free.bin(~Nat, need, v), middle, target, admit_map(~E, ~D, ~add, ~value, ~add_ok, env, leading, lanes, one)))

def Laws.codec_free_row_count_seeded_exact(E, D, add, scale, lift, value, add_ok, scale_ok, env,
  rows, suffix, modulus, need, ones, zeros, common, occupied, zero_value, one_value):
  +zero = lift(0n)
  +one = lift(1n)
  +z = value(env, zero)
  +o = value(env, one)
  +state = {Free.Totals{True{}, Free.zero_bins(~D, zero)} : Free.Totals<D>}
  +scan = Free.scan(~D, ~add, ~scale, rows, suffix, modulus, ones, zeros, common, occupied, state, zero, one)
  +mapped = totals(~E, ~D, ~value, env, scan)
  +plain = Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
    totals(~E, ~D, ~value, env, state), z, o)
  %zero_value : {value(env, Free.finish(~D, ~add, need, scan, one)) ==
    Free.finish(~Nat, ~Sweep.scalar_add, need,
      Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
        Free.Totals{True{}, Free.zero_bins(~Nat, _)}, _ , 1n), 1n) : Nat}
  %one_value : {value(env, Free.finish(~D, ~add, need, scan, one)) ==
    Free.finish(~Nat, ~Sweep.scalar_add, need,
      Free.scan(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, rows, suffix, modulus, ones, zeros, common, occupied,
        Free.Totals{True{}, Free.zero_bins(~Nat, z)}, z, _), _) : Nat}
  Equal.trans(Nat, value(env, Free.finish(~D, ~add, need, scan, one)), Free.finish(~Nat, ~Sweep.scalar_add, need, mapped, o),
    Free.finish(~Nat, ~Sweep.scalar_add, need, plain, o), finish_map(~E, ~D, ~add, ~value, ~add_ok, env, need, scan, one),
    Equal.cong(Free.Totals<Nat>, Nat, v => Free.finish(~Nat, ~Sweep.scalar_add, need, v, o), mapped, plain,
      scan_map(~E, ~D, ~add, ~scale, ~value, ~add_ok, ~scale_ok, env, rows, suffix, modulus, ones, zeros, common, occupied, state, zero, one)))


def Laws.codec_free_row_count_arithmetic_exact(D,add,scale,lift,value,add_ok,scale_ok,lift_ok,rows,suffix,modulus,need,ones,zeros,common,occupied):
  Laws.codec_free_row_count_seeded_exact(~Unit,~D,~add,~scale,~lift,~_ => value,
    ~_ => add_ok,~_ => scale_ok,Unit{},rows,suffix,modulus,need,ones,zeros,common,occupied,lift_ok(0n),lift_ok(1n))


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
