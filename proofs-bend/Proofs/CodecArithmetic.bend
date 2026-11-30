import Base
import ./CodecArithmeticLaws.bend as Laws
import ../Examples/CodecArithmetic.bend as Fixture
import ./Arithmetic.bend as N
import ./CodecCounting.bend as Counting
import ./CodecQuery.bend as Query
import ./CodecOptimization.bend as Optimization
import ./CodecOptimizationLaws.bend as Rewrite
import ../Tetris/CodecArithmetic.bend as A
import ../Tetris/CodecHoleFree.bend as H
import ../Tetris/CodecPrefix.bend as P
import ../Tetris/BoardCodec.bend as C

def at_count(+n: Nat, +layer: H.Layer<n>, odd: Bool, need: Bool) ->
  {C.count(n, H.choose(n, layer, odd, need)) == A.lookup(Laws.masses(n, layer), odd, need) : Nat}:
  match layer odd need:
    case H.Layer{d, e, o, ne, no} False{} False{}: {==}
    case H.Layer{d, e, o, ne, no} False{} True{}: {==}
    case H.Layer{d, e, o, ne, no} True{} False{}: {==}
    case H.Layer{d, e, o, ne, no} True{} True{}: {==}

def two_masses(+n: Nat, pair: H.Forced<n>, good: Nat) -> Data:
  H.Forced{table, dead} = pair
  Sigma<&2, &2, {C.count(n, table) == good : Nat}, _ => {C.count(n, dead) == 0n : Nat}>

def one_masses(+n: Nat, +pair: H.Forced<n>, +good: Nat, counts: two_masses(n, pair, good)) ->
  two_masses(1n+n, H.add_one(n, pair), good):
  H.Forced{table, dead} = pair
  (live, +zero) = counts
  (Query.sum_exact(C.count(n, dead), C.count(n, table), 0n, good, zero, live),
    Query.sum_exact(C.count(n, dead), C.count(n, dead), 0n, 0n, zero, zero))

def forced_masses(+r: Nat, +n: Nat, +table: C.Table<n>, +dead: C.Table<n>,
  zero: {C.count(n, dead) == 0n : Nat}) ->
  two_masses(Nat.add(r, n), H.force_ones(r, n, table, dead), C.count(n, table)):
  match r:
    case 0n: ({==}, zero)
    case 1n+k:
      one_masses(Nat.add(k, n), H.force_ones(k, n, table, dead), C.count(n, table), forced_masses(k, n, table, dead, zero))

def use_forced(+n: Nat, pair: H.Forced<n>, +expected: Nat, counts: two_masses(n, pair, expected)) ->
  {C.count(n, H.forced(n, pair)) == expected : Nat}:
  H.Forced{table, dead} = pair
  (good, zero) = counts
  good

def by_parity(odd: Bool, even: Nat, other: Nat) -> Nat:
  match odd:
    case False{}: even
    case True{}: other

def scan(+rows: Nat, zero: Nat, +even: Nat, +odd: Nat, +height_odd: Bool) -> Nat:
  match rows:
    case 0n: zero
    case 1n+r: Nat.add(scan(r, zero, even, odd, Bool.not(height_odd)), by_parity(height_odd, even, odd))

def chosen_mass(+n: Nat, +layer: H.Layer<n>, +odd: Bool, +need: Bool, flag: Bool) ->
  {C.count(n, H.choose(n, layer, H.flip(odd, flag), need)) ==
    by_parity(flag, A.lookup(Laws.masses(n, layer), odd, need), A.lookup(Laws.masses(n, layer), Bool.not(odd), need)) : Nat}:
  match flag:
    case False{}: at_count(n, layer, odd, need)
    case True{}: at_count(n, layer, Bool.not(odd), need)

def count_column(+r: Nat, +n: Nat, +layer: H.Layer<n>, +odd: Bool, +need: Bool, +flag: Bool,
  +dead: {C.count(n, H.rejected(n, layer)) == 0n : Nat}) ->
  {C.count(Nat.add(r, n), H.column(r, n, layer, odd, need, flag)) ==
    scan(r, A.lookup(Laws.masses(n, layer), odd, False{}),
      A.lookup(Laws.masses(n, layer), odd, need), A.lookup(Laws.masses(n, layer), Bool.not(odd), need), flag) : Nat}:
  match r:
    case 0n: at_count(n, layer, odd, False{})
    case 1n+k:
      +m = Laws.masses(n, layer)
      +width = Nat.add(k, n)
      +left = C.count(width, H.column(k, n, layer, odd, need, Bool.not(flag)))
      +good = H.choose(n, layer, H.flip(odd, flag), need)
      +empty = H.rejected(n, layer)
      +forced = H.force_ones(k, n, good, empty)
      +right = C.count(width, H.forced(width, forced))
      +expected = by_parity(flag, A.lookup(m, odd, need), A.lookup(m, Bool.not(odd), need))
      Query.sum_exact(left, right,
        scan(k, A.lookup(m, odd, False{}), A.lookup(m, odd, need), A.lookup(m, Bool.not(odd), need), Bool.not(flag)), expected,
        count_column(k, n, layer, odd, need, Bool.not(flag), dead),
        Equal.trans(Nat, right, C.count(n, good), expected,
          use_forced(width, forced, C.count(n, good), forced_masses(k, n, good, empty, dead)), chosen_mass(n, layer, odd, need, flag)))

def plus_pair(+a: Nat, +b: Nat, +c: Nat) -> {Nat.add(Nat.add(a, b), c) == Nat.add(Nat.add(b, c), a) : Nat}:
  Equal.trans(Nat, Nat.add(Nat.add(a, b), c), Nat.add(a, Nat.add(b, c)), Nat.add(Nat.add(b, c), a),
    N.add_assoc(a, b, c), N.add_comm(a, Nat.add(b, c)))

def same_pair(+base: Nat, +a: Nat, +b: Nat) -> {Nat.add(Nat.add(base, a), b) == Nat.add(Nat.add(b, a), base) : Nat}:
  Equal.trans(Nat, Nat.add(Nat.add(base, a), b), Nat.add(Nat.add(a, b), base), Nat.add(Nat.add(b, a), base),
    plus_pair(base, a, b),
    Equal.cong(Nat, Nat, p => Nat.add(p, base), Nat.add(a, b), Nat.add(b, a), N.add_comm(a, b)))

def scan_pair(+r: Nat, +zero: Nat, +even: Nat, +odd: Nat, +height: Bool) ->
  {scan(2n+r, zero, even, odd, height) ==
    Nat.add(Nat.add(even, odd), scan(r, zero, even, odd, height)) : Nat}:
  match height:
    case False{}: same_pair(scan(r, zero, even, odd, False{}), odd, even)
    case True{}: plus_pair(scan(r, zero, even, odd, True{}), even, odd)

def involution(bit: Bool) -> {Bool.not(Bool.not(bit)) == bit : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def parity_pair(n: Nat) -> {H.parity(2n+n) == H.parity(n) : Bool}:
  involution(H.parity(n))

def next_pair(split: Nat & Nat) -> Nat & Nat:
  (pairs, extra) = split
  (1n+pairs, extra)

def division_pair(+r: Nat, +pairs: Nat) ->
  {Nat.divmod.go(r, 1n, 1n+pairs, 0n) == next_pair(Nat.divmod.go(r, 1n, pairs, 0n)) : Nat & Nat}:
  match r:
    case 0n: {==}
    case 1n: {==}
    case 2n+k: division_pair(k, 1n+pairs)

def same_remainder(split: Nat & Nat) ->
  {Nat.mod.go(next_pair(split)) == Nat.mod.go(split) : Nat}:
  (pairs, extra) = split
  {==}

def remainder_pair(+r: Nat) -> {Nat.mod(2n+r, 2n) == Nat.mod(r, 2n) : Nat}:
  Equal.trans(Nat, Nat.mod(2n+r, 2n), Nat.mod.go(next_pair(Nat.divmod(r, 2n))), Nat.mod(r, 2n),
    Equal.cong(Nat & Nat, Nat, Nat.mod.go, Nat.divmod(2n+r, 2n), next_pair(Nat.divmod(r, 2n)),
      division_pair(r, 0n)),
    same_remainder(Nat.divmod(r, 2n)))

def Laws.codec_arithmetic_height_parity(rows):
  match rows:
    case 0n: {==}
    case 1n: {==}
    case 2n+r:
      Equal.trans(Bool, A.odd_rows(2n+r), A.odd_rows(r), H.parity(2n+r),
        Equal.cong(Nat, Bool, rem => Nat.is_lt(0n, rem), Nat.mod(2n+r, 2n), Nat.mod(r, 2n), remainder_pair(r)),
        Equal.trans(Bool, A.odd_rows(r), H.parity(r), H.parity(2n+r), Laws.codec_arithmetic_height_parity(r),
          Equal.sym(Bool, H.parity(2n+r), H.parity(r), parity_pair(r))))

def mass_pair(split: Nat & Nat, +zero: Nat, +even: Nat, +odd: Nat) ->
  {A.height_mass(next_pair(split), zero, even, odd) ==
    Nat.add(Nat.add(even, odd), A.height_mass(split, zero, even, odd)) : Nat}:
  (pairs, extra) = split
  N.add_assoc(Nat.add(even, odd), Nat.mul(pairs, Nat.add(even, odd)), A.odd_tail(extra, zero, odd))

def height_sum_pair(+r: Nat, +zero: Nat, +even: Nat, +odd: Nat) ->
  {A.height_sum(2n+r, zero, even, odd) == Nat.add(Nat.add(even, odd), A.height_sum(r, zero, even, odd)) : Nat}:
  Equal.trans(Nat, A.height_sum(2n+r, zero, even, odd), A.height_mass(next_pair(Nat.divmod(r, 2n)), zero, even, odd),
    Nat.add(Nat.add(even, odd), A.height_sum(r, zero, even, odd)),
    Equal.cong(Nat & Nat, Nat, mass => A.height_mass(mass, zero, even, odd), Nat.divmod(2n+r, 2n), next_pair(Nat.divmod(r, 2n)),
      division_pair(r, 0n)),
    mass_pair(Nat.divmod(r, 2n), zero, even, odd))

def pairs_exact(+r: Nat, +zero: Nat, +even: Nat, +odd: Nat) ->
  {scan(r, zero, even, odd, H.parity(r)) == A.height_sum(r, zero, even, odd) : Nat}:
  match r:
    case 0n: {==}
    case 1n: N.add_comm(zero, odd)
    case 2n+k:
      +flag = H.parity(k)
      +pair = Nat.add(even, odd)
      +smaller = scan(k, zero, even, odd, flag)
      +pair_scan = scan(2n+k, zero, even, odd, H.parity(2n+k))
      +sum = A.height_sum(k, zero, even, odd)
      +combined = Nat.add(pair, sum)
      Equal.trans(Nat, pair_scan, combined, A.height_sum(2n+k, zero, even, odd),
        Equal.trans(Nat, pair_scan, Nat.add(pair, smaller), combined,
          Equal.trans(Nat, pair_scan, scan(2n+k, zero, even, odd, flag), Nat.add(pair, smaller),
            Equal.cong(Bool, Nat, bit => scan(2n+k, zero, even, odd, bit), H.parity(2n+k), flag, parity_pair(k)),
            scan_pair(k, zero, even, odd, flag)),
          Equal.cong(Nat, Nat, tail => Nat.add(pair, tail), smaller, sum, pairs_exact(k, zero, even, odd))),
        Equal.sym(Nat, A.height_sum(2n+k, zero, even, odd), combined, height_sum_pair(k, zero, even, odd)))

def copies_zero(+rows: Nat) -> {P.copies(rows, 0n) == 0n : Nat}:
  match rows:
    case 0n: {==}
    case 1n+r:
      Query.sum_exact(P.copies(r, 0n), P.copies(r, 0n), 0n, 0n, copies_zero(r), copies_zero(r))

def dead_mass(+columns: Nat, +rows: Nat) ->
  {C.count(Nat.mul(columns, rows), H.rejected(Nat.mul(columns, rows), H.layers(columns, rows))) == 0n : Nat}:
  match columns:
    case 0n: {==}
    case 1n+c:
      +n = Nat.mul(c, rows)
      +prior = H.rejected(n, H.layers(c, rows))
      +count = C.count(n, prior)
      Equal.trans(Nat, C.count(Nat.add(rows, n), P.repeat(rows, n, prior)), P.copies(rows, count), 0n,
        Rewrite.codec_skip_mass_exact(rows, n, prior),
        Equal.trans(Nat, P.copies(rows, count), P.copies(rows, 0n), 0n,
          Equal.cong(Nat, Nat, m => P.copies(rows, m), count, 0n, dead_mass(c, rows)), copies_zero(rows)))

def from_column(+rows: Nat, +n: Nat, +layer: H.Layer<n>, +odd: Bool, +need: Bool,
  dead: {C.count(n, H.rejected(n, layer)) == 0n : Nat}) ->
  {C.count(Nat.add(rows, n), H.column(rows, n, layer, odd, need, H.parity(rows))) ==
    A.column_count(rows, Laws.masses(n, layer), odd, need) : Nat}:
  +m = Laws.masses(n, layer)
  +base = A.lookup(m, odd, False{})
  +even = A.lookup(m, odd, need)
  +other = A.lookup(m, Bool.not(odd), need)
  Equal.trans(Nat, C.count(Nat.add(rows, n), H.column(rows, n, layer, odd, need, H.parity(rows))),
    scan(rows, base, even, other, H.parity(rows)), A.column_count(rows, m, odd, need),
    count_column(rows, n, layer, odd, need, H.parity(rows), dead), pairs_exact(rows, base, even, other))

def same_counts(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +w: Nat, +x: Nat, +y: Nat, +z: Nat,
  e: {a == w : Nat}, o: {b == x : Nat}, ne: {c == y : Nat}, no: {d == z : Nat}) ->
  {A.Counts{a, b, c, d} == A.Counts{w, x, y, z} : A.Counts}:
  %e : {A.Counts{a, b, c, d} == A.Counts{_, x, y, z} : A.Counts}
  %o : {A.Counts{a, b, c, d} == A.Counts{a, _, y, z} : A.Counts}
  %ne : {A.Counts{a, b, c, d} == A.Counts{a, b, _, z} : A.Counts}
  %no : {A.Counts{a, b, c, d} == A.Counts{a, b, c, _} : A.Counts}
  {==}

def add_layer(+rows: Nat, +n: Nat, +layer: H.Layer<n>,
  +dead: {C.count(n, H.rejected(n, layer)) == 0n : Nat}) ->
  {Laws.masses(Nat.add(rows, n), H.add_column(rows, n, layer)) == A.add_column(rows, Laws.masses(n, layer)) : A.Counts}:
  +width = Nat.add(rows, n)
  +odd_height = H.parity(rows)
  +m = Laws.masses(n, layer)
  same_counts(
    C.count(width, H.column(rows, n, layer, False{}, False{}, odd_height)),
    C.count(width, H.column(rows, n, layer, True{}, False{}, odd_height)),
    C.count(width, H.column(rows, n, layer, False{}, True{}, odd_height)),
    C.count(width, H.column(rows, n, layer, True{}, True{}, odd_height)),
    A.column_count(rows, m, False{}, False{}), A.column_count(rows, m, True{}, False{}),
    A.column_count(rows, m, False{}, True{}), A.column_count(rows, m, True{}, True{}),
    from_column(rows, n, layer, False{}, False{}, dead),
    from_column(rows, n, layer, True{}, False{}, dead),
    from_column(rows, n, layer, False{}, True{}, dead),
    from_column(rows, n, layer, True{}, True{}, dead))

def Laws.codec_arithmetic_boundary_exact(columns, rows):
  match columns:
    case 0n: {==}
    case 1n+c:
      +n = Nat.mul(c, rows)
      +prior = H.layers(c, rows)
      +m = Laws.masses(n, prior)
      +arithmetic = A.add_column(rows, A.counts(A.build(c, rows)))
      +tree = Laws.masses(Nat.add(rows, n), H.add_column(rows, n, prior))
      Equal.trans(A.Counts, arithmetic, A.add_column(rows, m), tree,
        Equal.cong(A.Counts, A.Counts, counts => A.add_column(rows, counts), A.counts(A.build(c, rows)), m,
          Laws.codec_arithmetic_boundary_exact(c, rows)),
        Equal.sym(A.Counts, tree, A.add_column(rows, m), add_layer(rows, n, prior, dead_mass(c, rows))))

def Laws.codec_arithmetic_count_only_exact(columns, rows):
  match columns:
    case 0n: {==}
    case 1n+c:
      Equal.cong(A.Counts, A.Counts, prior => A.add_column(rows, prior),
        A.count_only(c, rows), A.counts(A.build(c, rows)), Laws.codec_arithmetic_count_only_exact(c, rows))

def zero_rows_even(+columns: Nat) ->
  {1n == A.lookup(A.counts(A.build(columns, 0n)), False{}, False{}) : Nat}:
  match columns:
    case 0n: {==}
    case 1n+c: zero_rows_even(c)

def root_mass(+columns: Nat, +rows: Nat) ->
  {A.count(Nat.mul(columns, rows), A.initial(columns, rows)) ==
    A.lookup(A.counts(A.build(columns, rows)), False{}, True{}) : Nat}:
  match columns rows:
    case 0n 0n: {==}
    case 0n 1n+r: {==}
    case 1n+c 0n: zero_rows_even(c)
    case 1n+c 1n+r: {==}

def Laws.codec_arithmetic_root_count(columns, rows):
  +n = Nat.mul(columns, rows)
  +layer = H.layers(columns, rows)
  +mass = A.lookup(Laws.masses(n, layer), False{}, True{})
  +profile = A.lookup(A.counts(A.build(columns, rows)), False{}, True{})
  +arithmetic = A.count(n, A.initial(columns, rows))
  +tree = C.count(n, H.build(columns, rows))
  Equal.trans(Nat, arithmetic, profile, tree, root_mass(columns, rows),
    Equal.trans(Nat, profile, mass, tree,
      Equal.cong(A.Counts, Nat, m => A.lookup(m, False{}, True{}), A.counts(A.build(columns, rows)), Laws.masses(n, layer),
        Laws.codec_arithmetic_boundary_exact(columns, rows)),
      Equal.sym(Nat, tree, mass, at_count(n, layer, False{}, True{}))))
