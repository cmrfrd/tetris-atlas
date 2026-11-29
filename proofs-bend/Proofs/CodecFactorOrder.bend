import Base
import ./Arithmetic.bend as N
import ./CodecQuery.bend as Q
import ./CodecConvolution.bend as Conv
import ./CodecConvolutionLaws.bend as Cumulative
import ./CodecPackedLaws.bend as Packed
import ./CodecWide.bend as W
import ./CodecFactorOrderLaws.bend as Laws
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecResidual.bend as Residual

def split_bucket(+quota: Nat, +high: Nat, +low: Nat, +index: Nat,
  bound: {Nat.is_le(low, quota) == True{} : Bool}, packed: {P.bucket_index(1n+quota, high, low) == index : Nat}) ->
  {Nat.divmod(index, 1n+quota) == (high, low) : Nat & Nat}:
  %packed : {Nat.divmod(_, 1n+quota) == (high, low) : Nat & Nat}
  Packed.codec_packed_links_exact(quota, low, high, bound)

def packed_residue(+quota: Nat, +high: Nat, +low: Nat, +index: Nat,
  bound: {Nat.is_le(low, quota) == True{} : Bool}, packed: {P.bucket_index(1n+quota, high, low) == index : Nat}) ->
  {Nat.mod(index, 1n+quota) == low : Nat}:
  Equal.cong(Nat & Nat, Nat, Nat.mod.go, Nat.divmod(index, 1n+quota), (high, low), split_bucket(quota, high, low, index, bound, packed))

def previous_index(+index: Nat, +before: Nat, +encoded: Nat, ahead: {encoded == 1n+index : Nat},
  reads: {encoded == 1n+before : Nat}) -> {before == index : Nat}:
  Equal.cong(Nat, Nat, N.predecessor, 1n+before, 1n+index,
    Equal.trans(Nat, 1n+before, encoded, 1n+index, Equal.sym(Nat, encoded, 1n+before, reads), ahead))

def wrapped_index(+quota: Nat, +high: Nat) ->
  {P.bucket_index(1n+quota, 1n+high, 0n) == 1n+P.bucket_index(1n+quota, high, quota) : Nat}:
  +base = {1n+quota : Nat}
  +whole = Nat.mul(high, base)
  Equal.trans(Nat, P.bucket_index(base, 1n+high, 0n), Nat.add(base, whole), 1n+P.bucket_index(base, high, quota),
    N.add_zero(Nat.add(base, whole)),
    Equal.cong(Nat, Nat, n => 1n+n, Nat.add(quota, whole), Nat.add(whole, quota), N.add_comm(quota, whole)))

def impossible_zero(+index: Nat, eq: {0n == 1n+index : Nat}) -> Empty:
  N.false_true(Equal.cong(Nat, Bool, n => Nat.is_lt(0n, n), 0n, 1n+index, eq))

def sub_zero(value: Nat) -> {Nat.sub(value, 0n) == value : Nat}:
  match value:
    case 0n: {==}
    case 1n+k: {==}

def predecessor_bucket(+quota: Nat, +index: Nat, +high: Nat, +low: Nat,
  bound: {Nat.is_le(low, quota) == True{} : Bool}, packed: {P.bucket_index(1n+quota, high, low) == 1n+index : Nat}) ->
  {Nat.divmod(index, 1n+quota) == Residual.previous_cell(quota, high, low) : Nat & Nat}:
  match high low:
    case 0n 0n:
      Empty.absurd({Nat.divmod(index, 1n+quota) == (0n, quota) : Nat & Nat}, impossible_zero(index, packed))
    case 1n+h 0n:
      %Equal.sym(Nat, Nat.sub(1n+h, 1n), h, sub_zero(h)) : {Nat.divmod(index, 1n+quota) == (_, quota) : Nat & Nat}
      split_bucket(quota, h, quota, index, N.le_refl(quota),
        previous_index(index, P.bucket_index(1n+quota, h, quota), P.bucket_index(1n+quota, 1n+h, 0n),
          packed, wrapped_index(quota, h)))
    case h 1n+r:
      +base = {1n+quota : Nat}
      split_bucket(quota, h, r, index, N.le_trans(r, 1n+r, quota, N.le_step(r, r, N.le_refl(r)), bound),
        previous_index(index, P.bucket_index(base, h, r), P.bucket_index(base, h, 1n+r),
          packed, N.add_succ(Nat.mul(h, base), r)))

def from_next(+quota: Nat, +index: Nat, pair: Nat & Nat,
  reading: {W.collapse(1n+quota, pair) == 1n+index : Nat}, fits: {Nat.is_le(Nat.mod.go(pair), quota) == True{} : Bool}) ->
  {Nat.divmod(index, 1n+quota) == Residual.previous_split(quota, pair) : Nat & Nat}:
  (high, low) = pair
  predecessor_bucket(quota, index, high, low, fits, reading)

def division_previous(+quota: Nat, +index: Nat) ->
  {Nat.divmod(index, 1n+quota) == Residual.previous_split(quota, Nat.divmod(1n+index, 1n+quota)) : Nat & Nat}:
  from_next(quota, index, Nat.divmod(1n+index, 1n+quota), W.division_exact(quota, 1n+index),
    W.division_remainder_fits(quota, 1n+index))

def retreat_low(+quota: Nat, +high: Nat, +low: Nat) ->
  {Nat.mod.go(Residual.previous_cell(quota, high, low)) == Laws.retreat(quota, low) : Nat}:
  match low:
    case 0n: {==}
    case 1n+k: {==}

def retreat_offset(+quota: Nat, parts: Nat & Nat) ->
  {Nat.mod.go(Residual.previous_split(quota, parts)) == Laws.retreat(quota, Nat.mod.go(parts)) : Nat}:
  (high, low) = parts
  retreat_low(quota, high, low)

def mod_previous(+quota: Nat, +index: Nat) ->
  {Nat.mod(index, 1n+quota) == Laws.retreat(quota, Nat.mod(1n+index, 1n+quota)) : Nat}:
  +rows = {1n+quota : Nat}
  +previous_offset = Nat.mod.go(Residual.previous_split(quota, Nat.divmod(1n+index, rows)))
  Equal.trans(Nat, Nat.mod(index, rows), previous_offset, Laws.retreat(quota, Nat.mod(1n+index, rows)),
    Equal.cong(Nat & Nat, Nat, Nat.mod.go, Nat.divmod(index, rows), Residual.previous_split(quota, Nat.divmod(1n+index, rows)),
      division_previous(quota, index)), retreat_offset(quota, Nat.divmod(1n+index, rows)))

def walk_back(+count: Nat, +value: Nat, +quota: Nat, fits: {Nat.is_le(count, value) == True{} : Bool}) ->
  {Nat.mod(Nat.sub(value, count), 1n+quota) == Laws.rewind(count, quota, Nat.mod(value, 1n+quota)) : Nat}:
  match count value:
    case 0n _:
      Equal.cong(Nat, Nat, n => Nat.mod(n, 1n+quota), Nat.sub(value, 0n), value, sub_zero(value))
    case 1n+k 0n:
      Empty.absurd({Nat.mod(0n, 1n+quota) == Laws.rewind(1n+k, quota, Nat.mod(0n, 1n+quota)) : Nat},
        N.false_true(fits))
    case 1n+k 1n+n:
      %mod_previous(quota, n) : {Nat.mod(Nat.sub(n, k), 1n+quota) == Laws.rewind(k, quota, _) : Nat}
      walk_back(k, n, quota, fits)

def start_residue(+quota: Nat, +residue: Nat, fits: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {Nat.mod(Nat.add(residue, 1n+quota), 1n+quota) == residue : Nat}:
  +base = {1n+quota : Nat}
  packed_residue(quota, 1n, residue, Nat.add(residue, base), fits,
    Equal.trans(Nat, P.bucket_index(base, 1n, residue), Nat.add(base, residue), Nat.add(residue, base),
      Equal.cong(Nat, Nat, n => Nat.add(n, residue), Nat.mul(1n, base), base, N.add_zero(base)),
      N.add_comm(base, residue)))

def Laws.codec_factored_residue_rewind(quota, residue, debit, residue_ok, debit_ok):
  +base = {1n+quota : Nat}
  %start_residue(quota, residue, residue_ok) :
    {P.residue_needed(base, residue, debit) == Laws.rewind(debit, quota, _) : Nat}
  walk_back(debit, Nat.add(residue, base), quota,
    N.le_trans(debit, base, Nat.add(residue, base), N.le_step(debit, quota, debit_ok), W.le_right_term(residue, base)))

def rewind_add(+first: Nat, +next: Nat, +quota: Nat, +residue: Nat) ->
  {Laws.rewind(Nat.add(first, next), quota, residue) ==
    Laws.rewind(next, quota, Laws.rewind(first, quota, residue)) : Nat}:
  match first:
    case 0n: {==}
    case 1n+k: rewind_add(k, next, quota, Laws.retreat(quota, residue))

def double_debit(+quota: Nat, +residue: Nat, +first: Nat, +last: Nat, residue_ok: {Nat.is_le(residue, quota) == True{} : Bool},
  first_ok: {Nat.is_le(first, quota) == True{} : Bool}, last_ok: {Nat.is_le(last, quota) == True{} : Bool}) ->
  {P.residue_needed(1n+quota, P.residue_needed(1n+quota, residue, first), last) ==
    Laws.rewind(Nat.add(first, last), quota, residue) : Nat}:
  +base = {1n+quota : Nat}
  +shifted = P.residue_needed(base, residue, first)
  +moved = Laws.rewind(first, quota, residue)
  +target = Laws.rewind(Nat.add(first, last), quota, residue)
  %Equal.sym(Nat, P.residue_needed(base, shifted, last), Laws.rewind(last, quota, shifted),
    Laws.codec_factored_residue_rewind(quota, shifted, last,
      W.low_bound(Nat.sub(Nat.add(residue, base), first), quota, 0n, 0n, quota, N.add_zero(quota)), last_ok)) :
    {_ == target : Nat}
  %Equal.sym(Nat, shifted, moved, Laws.codec_factored_residue_rewind(quota, residue, first, residue_ok, first_ok)) :
    {Laws.rewind(last, quota, _) == target : Nat}
  Equal.sym(Nat, target, Laws.rewind(last, quota, moved), rewind_add(first, last, quota, residue))

def Laws.codec_factored_residue_commutes(quota, residue, a, b, residue_ok, a_ok, b_ok):
  +base = {1n+quota : Nat}
  +left = P.residue_needed(base, P.residue_needed(base, residue, a), b)
  +right = P.residue_needed(base, P.residue_needed(base, residue, b), a)
  +a_then_b = Laws.rewind(Nat.add(a, b), quota, residue)
  +b_then_a = Laws.rewind(Nat.add(b, a), quota, residue)
  Equal.trans(Nat, left, a_then_b, right, double_debit(quota, residue, a, b, residue_ok, a_ok, b_ok),
    Equal.trans(Nat, a_then_b, b_then_a, right,
      Equal.cong(Nat, Nat, n => Laws.rewind(n, quota, residue), Nat.add(a, b), Nat.add(b, a), N.add_comm(a, b)),
      Equal.sym(Nat, right, b_then_a, double_debit(quota, residue, b, a, residue_ok, b_ok, a_ok))))

def sub_twice(holes: Nat, used: Nat, next: Nat) ->
  {Nat.sub(Nat.sub(holes, used), next) == Nat.sub(holes, Nat.add(used, next)) : Nat}:
  match holes used:
    case 0n _: {==}
    case 1n+h 0n: {==}
    case 1n+h 1n+u: sub_twice(h, u, next)

def combined_fits(+holes: Nat, +used: Nat, +next: Nat, fits: {Nat.is_le(used, holes) == True{} : Bool}) ->
  {Nat.is_le(next, Nat.sub(holes, used)) == Nat.is_le(Nat.add(used, next), holes) : Bool}:
  match holes used:
    case 0n 0n: {==}
    case 1n+h 0n: {==}
    case 0n 1n+u:
      Empty.absurd({Nat.is_le(next, 0n) == Nat.is_le(Nat.add(1n+u, next), 0n) : Bool}, N.false_true(fits))
    case 1n+h 1n+u: combined_fits(h, u, next, fits)

def combined_misses(+holes: Nat, +used: Nat, +next: Nat, misses: {Nat.is_le(used, holes) == False{} : Bool}) ->
  {Nat.is_le(Nat.add(used, next), holes) == False{} : Bool}:
  match holes used:
    case h 0n:
      Empty.absurd({Nat.is_le(next, h) == False{} : Bool}, Conv.impossible(Nat.is_le(0n, h), N.zero_le(h), misses))
    case 0n 1n+u: {==}
    case 1n+h 1n+u: combined_misses(h, u, next, misses)

def weighted_if(fits: Bool, modulus: Nat, holes: Nat, spent: Nat, residue: Nat, weight: Nat, table: +List<Nat>) -> Nat:
  match fits:
    case False{}: 0n
    case True{}: Nat.mul(weight, P.bucket(modulus, Nat.sub(holes, spent), residue, table))

def weighted(modulus: Nat, +holes: Nat, +spent: Nat, residue: Nat, weight: Nat, table: +List<Nat>) -> Nat:
  weighted_if(Nat.is_le(spent, holes), modulus, holes, spent, residue, weight, table)

def normalize_inner(inner_fit: Bool, +m: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +u: Nat, +a: Nat, +w: Nat, +v: Nat, +b: Nat, +z: Nat) ->
  {Nat.mul(w, P.use_term(inner_fit, m, Nat.sub(holes, u), P.residue_needed(m, residue, a), table, v, b, z)) ==
    weighted_if(inner_fit, m, holes, Nat.add(u, v), P.residue_needed(m, P.residue_needed(m, residue, a), b), Nat.mul(w, z), table) : Nat}:
  match inner_fit:
    case False{}: Conv.mul_zero(w)
    case True{}:
      +spent = Nat.add(u, v)
      +final = P.residue_needed(m, P.residue_needed(m, residue, a), b)
      +item = P.bucket(m, Nat.sub(holes, spent), final, table)
      %Equal.sym(Nat, Nat.sub(Nat.sub(holes, u), v), Nat.sub(holes, spent), sub_twice(holes, u, v)) :
        {Nat.mul(w, Nat.mul(z, P.bucket(m, _, final, table))) == Nat.mul(Nat.mul(w, z), item) : Nat}
      Equal.sym(Nat, Nat.mul(Nat.mul(w, z), item), Nat.mul(w, Nat.mul(z, item)), W.mul_assoc(w, z, item))

def normalize_pair(+fits: Bool, +m: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +u: Nat, +a: Nat, +w: Nat, +v: Nat, +b: Nat, +z: Nat, observed: {Nat.is_le(u, holes) == fits : Bool}) ->
  {Laws.pair_if(fits, m, holes, residue, table, P.Monomial{u, a, w}, P.Monomial{v, b, z}) ==
    weighted(m, holes, Nat.add(u, v), P.residue_needed(m, P.residue_needed(m, residue, a), b), Nat.mul(w, z), table) : Nat}:
  match fits:
    case False{}:
      +test = Nat.is_le(Nat.add(u, v), holes)
      %Equal.sym(Bool, test, False{}, combined_misses(holes, u, v, observed)) :
        {0n == weighted_if(_, m, holes, Nat.add(u, v), P.residue_needed(m, P.residue_needed(m, residue, a), b), Nat.mul(w, z), table) : Nat}
      {==}
    case True{}:
      %combined_fits(holes, u, v, observed) :
        {Laws.pair_if(True{}, m, holes, residue, table, P.Monomial{u, a, w}, P.Monomial{v, b, z}) ==
          weighted_if(_, m, holes, Nat.add(u, v), P.residue_needed(m, P.residue_needed(m, residue, a), b), Nat.mul(w, z), table) : Nat}
      normalize_inner(Nat.is_le(v, Nat.sub(holes, u)), m, holes, residue, table, u, a, w, v, b, z)

def mul_one(value: Nat) -> {Nat.mul(value, 1n) == value : Nat}:
  match value:
    case 0n: {==}
    case 1n+k: Equal.cong(Nat, Nat, n => 1n+n, Nat.mul(k, 1n), k, mul_one(k))

def mul_next(+a: Nat, +b: Nat) -> {Nat.mul(a, 1n+b) == Nat.add(a, Nat.mul(a, b)) : Nat}:
  %mul_one(a) : {Nat.mul(a, 1n+b) == Nat.add(_, Nat.mul(a, b)) : Nat}
  W.mul_right_sum(a, 1n, b)

def mul_comm(+a: Nat, +b: Nat) -> {Nat.mul(a, b) == Nat.mul(b, a) : Nat}:
  match a:
    case 0n: Equal.sym(Nat, Nat.mul(b, 0n), 0n, Conv.mul_zero(b))
    case 1n++k:
      %Equal.sym(Nat, Nat.mul(b, 1n+k), Nat.add(b, Nat.mul(b, k)), mul_next(b, k)) :
        {Nat.add(b, Nat.mul(k, b)) == _ : Nat}
      Equal.cong(Nat, Nat, n => Nat.add(b, n), Nat.mul(k, b), Nat.mul(b, k), mul_comm(k, b))

def weighted_same(-m: Nat, -holes: Nat, -u: Nat, -v: Nat, -a: Nat, -b: Nat, -w: Nat, -z: Nat, -table: +List<Nat>,
  charge: {u == v : Nat}, position: {a == b : Nat}, weight: {w == z : Nat}) ->
  {weighted(m, holes, u, a, w, table) == weighted(m, holes, v, b, z, table) : Nat}:
  %charge : {weighted(m, holes, u, a, w, table) == weighted(m, holes, _, b, z, table) : Nat}
  %position : {weighted(m, holes, u, a, w, table) == weighted(m, holes, u, _, z, table) : Nat}
  %weight : {weighted(m, holes, u, a, w, table) == weighted(m, holes, u, a, _, table) : Nat}
  {==}

def Laws.codec_factored_monomial_order(quota, holes, residue, table, a, b, residue_ok, a_ok, b_ok):
  P.Monomial{+u, +row, +w} = a
  P.Monomial{+v, +other, +z} = b
  +base = {1n+quota : Nat}
  +first = {P.Monomial{u, row, w} : P.Term}
  +last = {P.Monomial{v, other, z} : P.Term}
  +r1 = P.residue_needed(base, P.residue_needed(base, residue, row), other)
  +r2 = P.residue_needed(base, P.residue_needed(base, residue, other), row)
  +before = weighted(base, holes, Nat.add(u, v), r1, Nat.mul(w, z), table)
  +after = weighted(base, holes, Nat.add(v, u), r2, Nat.mul(z, w), table)
  +left = Laws.pair(base, holes, residue, table, first, last)
  +right = Laws.pair(base, holes, residue, table, last, first)
  Equal.trans(Nat, left, before, right, normalize_pair(Nat.is_le(u, holes), base, holes, residue, table, u, row, w, v, other, z, {==}),
    Equal.trans(Nat, before, after, right,
      weighted_same(base, holes, Nat.add(u, v), Nat.add(v, u), r1, r2, Nat.mul(w, z), Nat.mul(z, w), table,
        N.add_comm(u, v), Laws.codec_factored_residue_commutes(quota, residue, row, other, residue_ok, a_ok, b_ok), mul_comm(w, z)),
      Equal.sym(Nat, right, after, normalize_pair(Nat.is_le(v, holes), base, holes, residue, table, v, other, z, u, row, w, {==}))))

def scaled_row(fits: Bool, +modulus: Nat, holes: Nat, residue: Nat, table: +List<Nat>, outer: P.Term, terms: +List<P.Term>) -> Nat:
  match fits outer:
    case False{} _: 0n
    case True{} P.Monomial{used, row, weight}:
      Nat.mul(weight, P.convolution(modulus, Nat.sub(holes, used), P.residue_needed(modulus, residue, row), table, terms))

def empty_row(fits: Bool, modulus: Nat, holes: Nat, residue: Nat, table: +List<Nat>, +outer: P.Term) ->
  {0n == scaled_row(fits, modulus, holes, residue, table, outer, []) : Nat}:
  match fits outer:
    case False{} _: {==}
    case True{} P.Monomial{used, row, +weight}:
      Equal.sym(Nat, Nat.mul(weight, 0n), 0n, Conv.mul_zero(weight))

def add_pair(+fits: Bool, +modulus: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +outer: P.Term, +inner: P.Term, +terms: +List<P.Term>) ->
  {Nat.add(Laws.pair_if(fits, modulus, holes, residue, table, outer, inner),
      scaled_row(fits, modulus, holes, residue, table, outer, terms)) ==
    scaled_row(fits, modulus, holes, residue, table, outer, Con{inner, terms}) : Nat}:
  match fits outer:
    case False{} _: {==}
    case True{} P.Monomial{used, row, +weight}:
      +left = Nat.sub(holes, used)
      +shifted = P.residue_needed(modulus, residue, row)
      +head = P.convolution_term(modulus, left, shifted, table, inner)
      +tail = P.convolution(modulus, left, shifted, table, terms)
      Equal.sym(Nat, Nat.mul(weight, Nat.add(head, tail)), Nat.add(Nat.mul(weight, head), Nat.mul(weight, tail)),
        W.mul_right_sum(weight, head, tail))

def sum_scaled(terms: +List<P.Term>, +fits: Bool, +modulus: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +used: Nat, +row: Nat, +weight: Nat, +seen: {Nat.is_le(used, holes) == fits : Bool}) ->
  {Laws.row_sum(modulus, holes, residue, table, P.Monomial{used, row, weight}, terms) ==
    scaled_row(fits, modulus, holes, residue, table, P.Monomial{used, row, weight}, terms) : Nat}:
  match terms:
    case []: empty_row(fits, modulus, holes, residue, table, P.Monomial{used, row, weight})
    case Con{+first, +rest}:
      +outer = {P.Monomial{used, row, weight} : P.Term}
      +head = Laws.pair_if(fits, modulus, holes, residue, table, outer, first)
      +tail = scaled_row(fits, modulus, holes, residue, table, outer, rest)
      +left = Nat.add(Laws.pair(modulus, holes, residue, table, outer, first), Laws.row_sum(modulus, holes, residue, table, outer, rest))
      Equal.trans(Nat, left, Nat.add(head, tail), scaled_row(fits, modulus, holes, residue, table, outer, Con{first, rest}),
        Q.sum_exact(Laws.pair(modulus, holes, residue, table, outer, first), Laws.row_sum(modulus, holes, residue, table, outer, rest), head, tail,
          Equal.cong(Bool, Nat, b => Laws.pair_if(b, modulus, holes, residue, table, outer, first), Nat.is_le(used, holes), fits, seen),
          sum_scaled(rest, fits, modulus, holes, residue, table, used, row, weight, seen)),
        add_pair(fits, modulus, holes, residue, table, outer, first, rest))

def read_scaled(+fits: Bool, +quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +used: Nat, +row: Nat, +weight: Nat, +terms: +List<P.Term>, in_range: {Nat.is_le(holes, cap) == True{} : Bool}) ->
  {P.use_term(fits, 1n+quota, holes, residue, P.advance(P.buckets(cap, 1n+quota), 1n+quota, terms, table), used, row, weight) ==
    scaled_row(fits, 1n+quota, holes, residue, table, P.Monomial{used, row, weight}, terms) : Nat}:
  match fits:
    case False{}: {==}
    case True{}:
      +base = {1n+quota : Nat}
      +left = Nat.sub(holes, used)
      +shifted = P.residue_needed(base, residue, row)
      Equal.cong(Nat, Nat, n => Nat.mul(weight, n),
        P.bucket(base, left, shifted, P.advance(P.buckets(cap, base), base, terms, table)),
        P.convolution(base, left, shifted, table, terms),
        Conv.exact_bucket(quota, cap, left, shifted, table, terms,
          N.le_trans(left, holes, cap, N.sub_le(holes, used), in_range),
          W.low_bound(Nat.sub(Nat.add(residue, base), row), quota, 0n, 0n, quota, N.add_zero(quota))))

def one_row(+quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>, +outer: P.Term, +terms: +List<P.Term>,
  in_range: {Nat.is_le(holes, cap) == True{} : Bool}) ->
  {P.convolution_term(1n+quota, holes, residue, P.advance(P.buckets(cap, 1n+quota), 1n+quota, terms, table), outer) ==
    Laws.row_sum(1n+quota, holes, residue, table, outer, terms) : Nat}:
  P.Monomial{+used, +row, +weight} = outer
  +base = {1n+quota : Nat}
  +term = {P.Monomial{used, row, weight} : P.Term}
  +fits = Nat.is_le(used, holes)
  +crossed = Laws.row_sum(base, holes, residue, table, term, terms)
  +factored = scaled_row(fits, base, holes, residue, table, term, terms)
  Equal.trans(Nat, P.convolution_term(base, holes, residue, P.advance(P.buckets(cap, base), base, terms, table), term), factored, crossed,
    read_scaled(fits, quota, cap, holes, residue, table, used, row, weight, terms, in_range),
    Equal.sym(Nat, crossed, factored, sum_scaled(terms, fits, base, holes, residue, table, used, row, weight, {==})))

def expand_cross(+left: +List<P.Term>, +right: +List<P.Term>, +quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat,
  +table: +List<Nat>, +in_range: {Nat.is_le(holes, cap) == True{} : Bool}) ->
  {P.convolution(1n+quota, holes, residue, P.advance(P.buckets(cap, 1n+quota), 1n+quota, right, table), left) ==
    Laws.cross_sum(1n+quota, holes, residue, table, left, right) : Nat}:
  match left:
    case []: {==}
    case Con{+first, +rest}:
      +base = {1n+quota : Nat}
      +product = P.advance(P.buckets(cap, base), base, right, table)
      Q.sum_exact(P.convolution_term(base, holes, residue, product, first), P.convolution(base, holes, residue, product, rest),
        Laws.row_sum(base, holes, residue, table, first, right), Laws.cross_sum(base, holes, residue, table, rest, right),
        one_row(quota, cap, holes, residue, table, first, right, in_range),
        expand_cross(rest, right, quota, cap, holes, residue, table, in_range))

def split_inner(+backwards: +List<P.Term>, +pivot: P.Term, +other: +List<P.Term>, +quota: Nat, +holes: Nat, +residue: Nat,
  +table: +List<Nat>, +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}, +pivot_ok: Laws.normalized(quota, pivot),
  backwards_ok: Laws.all_normalized(quota, backwards)) ->
  {Laws.cross_sum(1n+quota, holes, residue, table, backwards, Con{pivot, other}) ==
    Nat.add(Laws.row_sum(1n+quota, holes, residue, table, pivot, backwards),
      Laws.cross_sum(1n+quota, holes, residue, table, backwards, other)) : Nat}:
  match backwards backwards_ok:
    case [] Unit{}: {==}
    case Con{+first, +rest} Laws.CheckedTerms{first_ok, rest_ok}:
      +base = {1n+quota : Nat}
      +a = Laws.pair(base, holes, residue, table, first, pivot)
      +b = Laws.pair(base, holes, residue, table, pivot, first)
      +u = Laws.row_sum(base, holes, residue, table, first, other)
      +v = Laws.row_sum(base, holes, residue, table, pivot, rest)
      +q = Laws.cross_sum(base, holes, residue, table, rest, other)
      +old_tail = Laws.cross_sum(base, holes, residue, table, rest, Con{pivot, other})
      %Equal.sym(Nat, a, b, Laws.codec_factored_monomial_order(quota, holes, residue, table, first, pivot, residue_ok, first_ok, pivot_ok)) :
        {Nat.add(Nat.add(_, u), old_tail) == Nat.add(Nat.add(b, v), Nat.add(u, q)) : Nat}
      %Equal.sym(Nat, old_tail, Nat.add(v, q), split_inner(rest, pivot, other, quota, holes, residue, table, residue_ok, pivot_ok, rest_ok)) :
        {Nat.add(Nat.add(b, u), _) == Nat.add(Nat.add(b, v), Nat.add(u, q)) : Nat}
      N.regroup(b, u, v, q)

def empty_inner(left: +List<P.Term>, +base: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>) ->
  {Laws.cross_sum(base, holes, residue, table, left, []) == 0n : Nat}:
  match left:
    case []: {==}
    case Con{first, rest}: empty_inner(rest, base, holes, residue, table)

def swap_cross(+left: +List<P.Term>, +right: +List<P.Term>, +quota: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}, left_ok: Laws.all_normalized(quota, left), +right_ok: Laws.all_normalized(quota, right)) ->
  {Laws.cross_sum(1n+quota, holes, residue, table, left, right) ==
    Laws.cross_sum(1n+quota, holes, residue, table, right, left) : Nat}:
  match left left_ok:
    case [] Unit{}:
      Equal.sym(Nat, Laws.cross_sum(1n+quota, holes, residue, table, right, []), 0n, empty_inner(right, 1n+quota, holes, residue, table))
    case Con{+first, +rest} Laws.CheckedTerms{first_ok, rest_ok}:
      +base = {1n+quota : Nat}
      +head = Laws.row_sum(base, holes, residue, table, first, right)
      +tail = Laws.cross_sum(base, holes, residue, table, rest, right)
      +flipped = Laws.cross_sum(base, holes, residue, table, right, rest)
      +out = Laws.cross_sum(base, holes, residue, table, right, Con{first, rest})
      Equal.trans(Nat, Nat.add(head, tail), Nat.add(head, flipped), out,
        Equal.cong(Nat, Nat, v => Nat.add(head, v), tail, flipped,
          swap_cross(rest, right, quota, holes, residue, table, residue_ok, rest_ok, right_ok)),
        Equal.sym(Nat, out, Nat.add(head, flipped), split_inner(right, first, rest, quota, holes, residue, table,
          residue_ok, first_ok, right_ok)))

def Laws.codec_factored_column_order(quota, cap, holes, residue, table, left, right, holes_ok, residue_ok, left_ok, right_ok):
  +base = {1n+quota : Nat}
  +length = P.buckets(cap, base)
  +before = P.convolution(base, holes, residue, P.advance(length, base, right, table), left)
  +after = P.convolution(base, holes, residue, P.advance(length, base, left, table), right)
  +left_sum = Laws.cross_sum(base, holes, residue, table, left, right)
  +right_sum = Laws.cross_sum(base, holes, residue, table, right, left)
  Equal.trans(Nat, before, left_sum, after, expand_cross(left, right, quota, cap, holes, residue, table, holes_ok),
    Equal.trans(Nat, left_sum, right_sum, after, swap_cross(left, right, quota, holes, residue, table, residue_ok, left_ok, right_ok),
      Equal.sym(Nat, after, right_sum, expand_cross(right, left, quota, cap, holes, residue, table, holes_ok))))

def order_cell(+quota: Nat, +cap: Nat, +index: Nat, +table: +List<Nat>, +left: +List<P.Term>, +right: +List<P.Term>,
  parts: Nat & Nat, index_ok: {Nat.is_le(1n+index, P.buckets(cap, 1n+quota)) == True{} : Bool},
  packed: {W.collapse(1n+quota, parts) == index : Nat}, residue_ok: {Nat.is_le(Nat.mod.go(parts), quota) == True{} : Bool},
  left_ok: Laws.all_normalized(quota, left), right_ok: Laws.all_normalized(quota, right)) ->
  {P.convolve_bucket(1n+quota, parts, P.CoefficientProduct{P.advance(P.buckets(cap, 1n+quota), 1n+quota, right, table), left}) ==
    P.convolve_bucket(1n+quota, parts, P.CoefficientProduct{P.advance(P.buckets(cap, 1n+quota), 1n+quota, left, table), right}) : Nat}:
  (+holes, +residue) = parts
  holes_ok = Conv.quotient_bound(Nat.is_le(holes, cap), 1n+quota, cap, holes, residue, index, {==}, index_ok, packed)
  Laws.codec_factored_column_order(quota, cap, holes, residue, table, left, right, holes_ok, residue_ok, left_ok, right_ok)

def order_slice(+size: Nat, +start: Nat, +quota: Nat, +cap: Nat, +table: +List<Nat>, +left: +List<P.Term>, +right: +List<P.Term>,
  +within: {Nat.is_le(Nat.add(size, start), P.buckets(cap, 1n+quota)) == True{} : Bool},
  +left_ok: Laws.all_normalized(quota, left), +right_ok: Laws.all_normalized(quota, right)) ->
  {P.product_table(size, start, 1n+quota, P.advance(P.buckets(cap, 1n+quota), 1n+quota, right, table), left) ==
    P.product_table(size, start, 1n+quota, P.advance(P.buckets(cap, 1n+quota), 1n+quota, left, table), right) : +List<Nat>}:
  match size:
    case 0n: {==}
    case 1n++k:
      +base = {1n+quota : Nat}
      +length = P.buckets(cap, base)
      +prior_right = P.advance(length, base, right, table)
      +prior_left = P.advance(length, base, left, table)
      +lctx = {P.CoefficientProduct{prior_right, left} : P.ProductInputs}
      +rctx = {P.CoefficientProduct{prior_left, right} : P.ProductInputs}
      head_ok = N.le_trans(1n+start, Nat.add(1n+k, start), length, W.le_right_term(k, start), within)
      tail_ok = N.le_left(Nat.add(1n+k, start), Nat.add(k, 1n+start), length,
        Equal.sym(Nat, Nat.add(k, 1n+start), 1n+Nat.add(k, start), N.add_succ(k, start)), within)
      Conv.cons_exact(P.convolve_bucket(base, Nat.divmod(start, base), lctx), P.convolve_bucket(base, Nat.divmod(start, base), rctx),
        P.product_table(k, 1n+start, base, prior_right, left), P.product_table(k, 1n+start, base, prior_left, right),
        order_cell(quota, cap, start, table, left, right, Nat.divmod(start, base), head_ok, W.division_exact(quota, start),
          W.low_bound(start, quota, 0n, 0n, quota, N.add_zero(quota)), left_ok, right_ok),
        order_slice(k, 1n+start, quota, cap, table, left, right, tail_ok, left_ok, right_ok))

def order_whole(+quota: Nat, +cap: Nat, +table: +List<Nat>, +left: +List<P.Term>, +right: +List<P.Term>,
  left_ok: Laws.all_normalized(quota, left), right_ok: Laws.all_normalized(quota, right)) ->
  {P.advance(P.buckets(cap, 1n+quota), 1n+quota, left, P.advance(P.buckets(cap, 1n+quota), 1n+quota, right, table)) ==
    P.advance(P.buckets(cap, 1n+quota), 1n+quota, right, P.advance(P.buckets(cap, 1n+quota), 1n+quota, left, table)) : +List<Nat>}:
  +length = P.buckets(cap, 1n+quota)
  order_slice(length, 0n, quota, cap, table, left, right,
    N.le_left(length, Nat.add(length, 0n), length, Equal.sym(Nat, Nat.add(length, 0n), length, N.add_zero(length)),
      N.le_refl(length)), left_ok, right_ok)

def Laws.codec_factored_power_order(exponent, quota, cap, table, column, repeated, column_ok, repeated_ok):
  match exponent:
    case 0n: {==}
    case 1n++k:
      +base = {1n+quota : Nat}
      +length = P.buckets(cap, base)
      +step = P.advance(length, base, repeated, table)
      %order_whole(quota, cap, table, column, repeated, column_ok, repeated_ok) :
        {P.advance(length, base, column, P.power(k, length, base, repeated, step)) ==
          P.power(k, length, base, repeated, _) : +List<Nat>}
      Laws.codec_factored_power_order(k, quota, cap, step, column, repeated, column_ok, repeated_ok)

def Laws.codec_factored_cached_product_order(exponent, quota, cap, holes, residue, table, column, repeated,
  holes_ok, residue_ok, column_ok, repeated_ok):
  +base = {1n+quota : Nat}
  +length = P.buckets(cap, base)
  +suffix = P.power(exponent, length, base, repeated, table)
  +cached = P.convolution(base, holes, residue, P.prefix(length, 0n, base, suffix), column)
  +direct = P.advance(length, base, column, suffix)
  +original = P.power(exponent, length, base, repeated, P.advance(length, base, column, table))
  +summed = P.at_most(holes, base, residue, direct)
  Equal.trans(Nat, cached, summed, P.at_most(holes, base, residue, original),
    Equal.sym(Nat, summed, cached, Cumulative.codec_factored_cumulative_product(quota, cap, holes, residue, suffix, column,
      holes_ok, residue_ok)),
    Equal.cong(+List<Nat>, Nat, t => P.at_most(holes, base, residue, t), direct, original,
      Laws.codec_factored_power_order(exponent, quota, cap, table, column, repeated, column_ok, repeated_ok)))

def binomial_normalized(left: Nat, +free: Nat, +height: Nat, +quota: Nat, +extra: Nat, +holes: Nat,
  +choose: Nat, +prior: +List<P.Term>, prior_ok: Laws.all_normalized(quota, prior)) ->
  Laws.all_normalized(quota, P.binomial_terms(left, free, height, 1n+quota, extra, holes, choose, prior)):
  match left:
    case 0n:
      Laws.CheckedTerms{W.low_bound(Nat.sub(height, holes), quota, 0n, 0n, quota, N.add_zero(quota)), prior_ok}
    case 1n+k:
      +count = Nat.sub(height, holes)
      +next : +List<P.Term> = Con{P.Monomial{holes, Nat.mod(count, 1n+quota), choose}, prior}
      binomial_normalized(k, free, height, quota, 1n+extra, 1n+holes, Nat.div(Nat.mul(choose, Nat.sub(free, extra)), 1n+extra),
        next, Laws.CheckedTerms{W.low_bound(count, quota, 0n, 0n, quota, N.add_zero(quota)), prior_ok})

def include_normalized(fits: Bool, +free: Nat, +holes: Nat, +cap: Nat, height: Nat, +quota: Nat, +prior: +List<P.Term>,
  prior_ok: Laws.all_normalized(quota, prior)) ->
  Laws.all_normalized(quota, P.include_height(fits, free, holes, cap, height, 1n+quota, prior)):
  match fits:
    case False{}: prior_ok
    case True{}: binomial_normalized(Nat.min(free, Nat.sub(cap, holes)), free, height, quota, 0n, holes, 1n, prior, prior_ok)

def occupied_normalized(allowed: Bool, +below: Nat, +quota: Nat, +cap: Nat, required: U32, +forbidden: U32,
  +prior: +List<P.Term>, prior_ok: Laws.all_normalized(quota, prior)) ->
  Laws.all_normalized(quota, P.occupied_height(allowed, below, 1n+quota, cap, required, forbidden, prior)):
  match allowed:
    case False{}: prior_ok
    case True{}:
      +lower = P.window(below)
      +holes = U32.popcount(U32.and(lower, forbidden))
      free = U32.popcount(U32.and(lower, U32.not(U32.or(required, forbidden))))
      include_normalized(Nat.is_le(holes, cap), free, holes, cap, 1n+below, quota, prior, prior_ok)

def empty_normalized(allowed: Bool, +quota: Nat, +prior: +List<P.Term>, prior_ok: Laws.all_normalized(quota, prior)) ->
  Laws.all_normalized(quota, P.include_zero(allowed, prior)):
  match allowed:
    case False{}: prior_ok
    case True{}: Laws.CheckedTerms{N.zero_le(quota), prior_ok}

def height_normalized(height: Nat, +quota: Nat, cap: Nat, +required: U32, +forbidden: U32,
  +prior: +List<P.Term>, prior_ok: Laws.all_normalized(quota, prior)) ->
  Laws.all_normalized(quota, P.at_height(height, 1n+quota, cap, required, forbidden, prior)):
  match height:
    case 0n: empty_normalized(U32.is_zero(required), quota, prior, prior_ok)
    case 1n++below:
      top = U32.shln(1, below)
      occupied_normalized(Bool.and(U32.is_zero(U32.shrn(required, 1n+below)), U32.is_zero(U32.and(top, forbidden))),
        below, quota, cap, required, forbidden, prior, prior_ok)

def Laws.codec_factored_column_normalized(height, quota, cap, on, off):
  match height:
    case 0n: height_normalized(0n, quota, cap, on, off, [], Unit{})
    case 1n++k:
      height_normalized(1n+k, quota, cap, on, off, P.column(k, 1n+quota, cap, on, off),
        Laws.codec_factored_column_normalized(k, quota, cap, on, off))

def Laws.codec_factored_uncached_cumulative_exact(exponent, quota, cap, residue, first, full, residue_ok, first_ok, full_ok):
  +base = {1n+quota : Nat}
  +length = P.buckets(cap, base)
  +unit = P.unit(length)
  +cumulative = P.power(exponent, length, base, full, P.prefix(length, 0n, base, unit))
  +prefix = P.prefix(length, 0n, base, P.power(exponent, length, base, full, unit))
  Equal.trans(Nat, P.convolution(base, cap, residue, cumulative, first), P.convolution(base, cap, residue, prefix, first),
    P.at_most(cap, base, residue, P.power(exponent, length, base, full, P.advance(length, base, first, unit))),
    Equal.cong(+List<Nat>, Nat, t => P.convolution(base, cap, residue, t, first), cumulative, prefix,
      Cumulative.codec_factored_cumulative_power(exponent, cap, base, unit, full)),
    Laws.codec_factored_cached_product_order(exponent, quota, cap, cap, residue, unit, first, full,
      N.le_refl(cap), residue_ok, first_ok, full_ok))
