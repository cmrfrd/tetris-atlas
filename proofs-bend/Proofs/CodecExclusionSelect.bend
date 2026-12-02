import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Dense
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecExclusionSelectLaws.bend as Laws
import ./CodecDifference.bend as WalkProofs
import ./CodecExclusionReference.bend as Walk
import ./CodecScalarCorrection.bend as Scalar
import ./CodecWide.bend as NatWide
import ./CodecWideSelect.bend as WideProofs
import ./CodecWideSelectLaws.bend as Select

def excluded_leaf(+accept: Bool, +drop: Bool, +pred: Nat, positive: {Codec.size(drop) == 1n+pred : Nat}, id: Nat) ->
  {None{} == Codec.leaf_select(Bool.and(accept, Bool.not(drop)), id) : Maybe<&2, Word(0n)>}:
  match accept drop:
    case _ False{}: Empty.absurd({None{} == Codec.leaf_select(Bool.and(accept, Bool.not(False{})), id) : Maybe<&2, Word(0n)>},
      WalkProofs.nonzero_zero(pred, Equal.sym(Nat, 0n, 1n+pred, positive)))
    case True{} True{}: {==}
    case False{} True{}: {==}

def clean_bit(+accept: Bool, +drop: Bool, empty: {Codec.size(drop) == 0n : Nat}) ->
  {accept == Bool.and(accept, Bool.not(drop)) : Bool}:
  match accept drop:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: Empty.absurd({True{} == False{} : Bool}, WalkProofs.nonzero_zero(0n, empty))

def clean_count(+base: Nat, +drop: Nat, +kept: Nat, zero: {drop == 0n : Nat},
  parts: {base == Nat.add(drop, kept) : Nat}) -> {base == kept : Nat}:
  %zero : {base == Nat.add(_, kept) : Nat}
  parts

def mass_at(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat, +n: Nat, +table: Codec.Table<n>, +pattern: D,
  proof: Laws.Ready(~D, ~step, ~drop, ~mass, n, table, pattern)) ->
  Laws.Mass(~D, ~step, ~drop, ~mass, n, table, pattern):
  match n table:
    case 0n Codec.Table{_, _}: proof
    case 1n+k Codec.Table{_, Codec.Fork{_, _}}:
      (mass, _, _) = proof
      mass

def clean_table(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat,
  +n: Nat, +table: Codec.Table<n>, +pattern: D, +empty: {Walk.count(~D, ~step, ~drop, n, pattern) == 0n : Nat},
  proof: Laws.Ready(~D, ~step, ~drop, ~mass, n, table, pattern)) ->
  {table == Laws.kept(~D, ~step, ~drop, n, table, pattern) : Codec.Table<n>}:
  match n table:
    case 0n Codec.Table{+size, +accept}:
      (_, parts) = proof
      +kept = Bool.and(accept, Bool.not(drop(pattern)))
      Equal.trans(Codec.Table<0n>, table, Codec.Table{Codec.size(kept), accept}, Codec.leaf(kept),
        Equal.cong(Nat, Codec.Table<0n>, n => Codec.Table{n, accept}, size, Codec.size(kept),
          clean_count(size, Codec.size(drop(pattern)), Codec.size(kept), empty, parts)),
        Equal.cong(Bool, Codec.Table<0n>, bit => Codec.Table{Codec.size(kept), bit}, accept, kept,
          clean_bit(accept, drop(pattern), empty)))
    case 1n+k Codec.Table{+size, Codec.Fork{+zero, +one}}:
      ((_, parts), l, r) = proof
      +z = step(pattern, False{})
      +o = step(pattern, True{})
      +zd = Walk.count(~D, ~step, ~drop, k, z)
      +od = Walk.count(~D, ~step, ~drop, k, o)
      +left = Laws.kept(~D, ~step, ~drop, k, zero, z)
      +right = Laws.kept(~D, ~step, ~drop, k, one, o)
      +kept = Nat.add(Codec.count(k, left), Codec.count(k, right))
      +same_left = clean_table(~D, ~step, ~drop, ~mass, k, zero, z, WalkProofs.zero_left(zd, od, empty), l)
      +same_right = clean_table(~D, ~step, ~drop, ~mass, k, one, o, WalkProofs.zero_right(zd, od, empty), r)
      +new_count : Codec.Table<1n+k> = Codec.Table{kept, Codec.Fork{zero, one}}
      +new_left : Codec.Table<1n+k> = Codec.Table{kept, Codec.Fork{left, one}}
      Equal.trans(Codec.Table<1n+k>, table, new_count, Codec.fork(k, left, right),
        Equal.cong(Nat, Codec.Table<1n+k>, total => Codec.Table{total, Codec.Fork{zero, one}}, size, kept,
          clean_count(size, Nat.add(zd, od), kept, empty, parts)),
        Equal.trans(Codec.Table<1n+k>, new_count, new_left, Codec.fork(k, left, right),
          Equal.cong(Codec.Table<k>, Codec.Table<1n+k>, child => Codec.Table{kept, Codec.Fork{child, one}}, zero, left, same_left),
          Equal.cong(Codec.Table<k>, Codec.Table<1n+k>, child => Codec.Table{kept, Codec.Fork{left, child}}, one, right, same_right)))

def bounded_child(+base: Nat, +count: Nat, +sum: Nat, +total: Nat, same: {sum == total : Nat},
  less: {Nat.is_le(count, sum) == True{} : Bool}, small: Laws.FitsScalar(base, total)) -> Laws.FitsScalar(base, count):
  +cap = Nat.mul(base, base)
  A.le_trans(1n+count, 1n+total, cap,
    A.le_right(1n+count, 1n+sum, 1n+total, Equal.cong(Nat, Nat, n => 1n+n, sum, total, same), less), small)

def covered(+low: Nat, +kept: Nat, +value: Nat, exact: {value == Nat.add(low, kept) : Nat}) ->
  {Nat.is_le(low, value) == True{} : Bool}:
  %Equal.sym(Nat, value, Nat.add(low, kept), exact) : {Nat.is_le(low, _) == True{} : Bool}
  NatWide.le_append(low, kept)

def reveals_kept(+value: Nat, +low: Nat, +kept: Nat, exact: {value == Nat.add(low, kept) : Nat}) ->
  {Nat.sub(value, low) == kept : Nat}:
  %Equal.sym(Nat, value, Nat.add(low, kept), exact) : {Nat.sub(_, low) == kept : Nat}
  Dense.shifted_sub(low, kept)

def pack_weight(+base: Nat, +fuel: Nat, +actual: Digits.Number, +middle: Nat, +count: Nat,
  from_diff: {middle == count : Nat}, correction: {Values.value(base, actual) == middle : Nat} & Sub.Valid(base, fuel, actual)) ->
  Select.Weight(base, fuel, actual, count):
  (value, valid) = correction
  (Equal.trans(Nat, Values.value(base, actual), middle, count, value, from_diff), valid)

def retained_weight(+quota: Nat, +fuel: Nat, +actual: Digits.Number, +count: Nat, +removed: Nat, +kept: Nat,
  base_ok: Select.Weight(1n+quota, 2n+fuel, actual, count), partition: {count == Nat.add(removed, kept) : Nat},
  small: Laws.FitsScalar(1n+quota, removed)) ->
  Select.Weight(1n+quota, 2n+fuel, Filter.subtract_count_at(1n+quota, actual, removed), kept):
  (value, valid) = base_ok
  +base = {1n+quota : Nat}
  +number = Values.value(base, actual)
  +out = Filter.subtract_count_at(base, actual, removed)
  +total = Equal.trans(Nat, number, count, Nat.add(removed, kept), value, partition)
  pack_weight(base, 2n+fuel, out, Nat.sub(number, removed), kept, reveals_kept(number, removed, kept, total),
    Scalar.scalar_correction(quota, fuel, actual, removed, valid, small, covered(removed, kept, number, total)))

def rewrite_small(+base: Nat, +count: Nat, +next: Nat, same: {count == next : Nat}, small: Laws.FitsScalar(base, count)) ->
  Laws.FitsScalar(base, next):
  %same : Laws.FitsScalar(base, _)
  small

def mass_exact(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat, +n: Nat, +table: Codec.Table<n>, +pattern: D,
  evidence: Laws.Mass(~D, ~step, ~drop, ~mass, n, table, pattern)) -> {mass(pattern) == Walk.count(~D, ~step, ~drop, n, pattern) : Nat}:
  (exact, _) = evidence
  exact

def partition_at(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat, +n: Nat, +table: Codec.Table<n>, +pattern: D,
  evidence: Laws.Mass(~D, ~step, ~drop, ~mass, n, table, pattern)) ->
  {Codec.count(n, table) == Nat.add(mass(pattern), Codec.count(n, Laws.kept(~D, ~step, ~drop, n, table, pattern))) : Nat}:
  (exact, partition) = evidence
  %Equal.sym(Nat, mass(pattern), Walk.count(~D, ~step, ~drop, n, pattern), exact) :
    {Codec.count(n, table) == Nat.add(_, Codec.count(n, Laws.kept(~D, ~step, ~drop, n, table, pattern))) : Nat}
  partition

def native(~D: Data, ~step: D -> Bool -> D, ~mass: D -> Nat, ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +n: Nat,
  cursor: Sweep.Cursor, pattern: D, removed: Nat, id: Digits.Number) -> Maybe<&2, Word(n)>:
  Filter.select_with_using(~D, ~step, ~mass, ~weight, base, n, cursor, pattern, removed, id)

def walk(~D: Data, ~step: D -> Bool -> D, ~drop: D -> Bool, ~mass: D -> Nat, ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number,
  +quota: Nat, +fuel: Nat, +n: Nat, +cursor: Sweep.Cursor, +table: Codec.Table<n>, +pattern: D, +removed: Nat, +id: Digits.Number,
  base_ready: Select.Ready_using(~weight, 1n+quota, 2n+fuel, n, cursor, table),
  drop_ready: Laws.Ready(~D, ~step, ~drop, ~mass, n, table, pattern), id_ok: Sub.Valid(1n+quota, 2n+fuel, id),
  exact: {Walk.count(~D, ~step, ~drop, n, pattern) == removed : Nat}, +small: Laws.FitsScalar(1n+quota, removed)) ->
  {native(~D, ~step, ~mass, ~weight, 1n+quota, n, cursor, pattern, removed, id) ==
    Codec.select(n, Laws.kept(~D, ~step, ~drop, n, table, pattern), Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}:
  match n table removed:
    case m tbl 0n:
      %clean_table(~D, ~step, ~drop, ~mass, m, tbl, pattern, exact, drop_ready) :
        {Wide.select_using(~weight, 1n+quota, m, cursor, id) == Codec.select(m, _, Values.value(1n+quota, id)) : Maybe<&2, Word(m)>}
      Select.codec_wide_select_using_exact(~weight, quota, 2n+fuel, m, cursor, tbl, id, base_ready, id_ok)
    case 0n Codec.Table{_, accept} 1n+r:
      excluded_leaf(accept, drop(pattern), r, exact, Values.value(1n+quota, id))
    case 1n++k Codec.Table{_, Codec.Fork{+zero, +one}} 1n++r:
      (_, +ready_zero, ready_one) = base_ready
      (_, +drop_zero, drop_one) = drop_ready
      +base = {1n+quota : Nat}
      +zc = Sweep.step(k, cursor, False{})
      +oc = Sweep.step(k, cursor, True{})
      +zp = step(pattern, False{})
      +op = step(pattern, True{})
      +removed_left = mass(zp)
      +z_count = Walk.count(~D, ~step, ~drop, k, zp)
      +o_count = Walk.count(~D, ~step, ~drop, k, op)
      +removed_right = Nat.sub(1n+r, removed_left)
      +z_weight = mass_at(~D, ~step, ~drop, ~mass, k, zero, zp, drop_zero)
      +left_exact = mass_exact(~D, ~step, ~drop, ~mass, k, zero, zp, z_weight)
      +sum = Equal.trans(Nat, Nat.add(removed_left, o_count), Nat.add(z_count, o_count), 1n+r,
        Equal.cong(Nat, Nat, value => Nat.add(value, o_count), removed_left, z_count, left_exact), exact)
      +right_exact = WalkProofs.remaining(removed_left, o_count, 1n+r, sum)
      +small_left = bounded_child(base, removed_left, Nat.add(removed_left, o_count), 1n+r, sum, NatWide.le_append(removed_left, o_count), small)
      +small_right = rewrite_small(base, o_count, removed_right, right_exact,
        bounded_child(base, o_count, Nat.add(removed_left, o_count), 1n+r, sum, NatWide.le_right_term(removed_left, o_count), small))
      +left = Filter.subtract_count_at(base, weight(base, k, zc), removed_left)
      +zl = Laws.kept(~D, ~step, ~drop, k, zero, zp)
      +ol = Laws.kept(~D, ~step, ~drop, k, one, op)
      WideProofs.choose_counted(quota, 2n+fuel, k, id, left, zl, ol, id_ok,
        retained_weight(quota, fuel, weight(base, k, zc), Codec.count(k, zero), removed_left, Codec.count(k, zl),
          WideProofs.weight_using(~weight, base, 2n+fuel, k, zc, zero, ready_zero),
          partition_at(~D, ~step, ~drop, ~mass, k, zero, zp, z_weight), small_left),
        i => native(~D, ~step, ~mass, ~weight, base, k, zc, zp, removed_left, i),
        i => native(~D, ~step, ~mass, ~weight, base, k, oc, op, removed_right, i),
        +i => ok => walk(~D, ~step, ~drop, ~mass, ~weight, quota, fuel, k, zc, zero, zp, removed_left, i,
          ready_zero, drop_zero, ok, Equal.sym(Nat, removed_left, z_count, left_exact), small_left),
        +i => ok => walk(~D, ~step, ~drop, ~mass, ~weight, quota, fuel, k, oc, one, op, removed_right, i,
          ready_one, drop_one, ok, right_exact, small_right))

def Laws.codec_native_exclusion_select_exact(D, step, drop, mass, weight, quota, fuel, n, cursor, table, pattern, removed, id, base_ready, drop_ready, id_ok, exact, small):
  +eq = mass_exact(~D, ~step, ~drop, ~mass, n, table, pattern, mass_at(~D, ~step, ~drop, ~mass, n, table, pattern, drop_ready))
  walk(~D, ~step, ~drop, ~mass, ~weight, quota, fuel, n, cursor, table, pattern, removed, id,
    base_ready, drop_ready, id_ok,
    Equal.trans(Nat, Walk.count(~D, ~step, ~drop, n, pattern), mass(pattern), removed,
      Equal.sym(Nat, mass(pattern), Walk.count(~D, ~step, ~drop, n, pattern), eq), exact), small)
