import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Dense
import ./CodecCapDifference.bend as DiffProofs
import ./CodecCapDifferenceLaws.bend as Diff
import ./CodecCapEarlier.bend as Earlier
import ./CodecExclusionWalk.bend as Walk
import ./CodecCapLanguage.bend as Language
import ./CodecCapRank.bend as RankProofs
import ./CodecCapRankLaws.bend as Rank
import ./CodecCapSelectLaws.bend as Laws
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecWide.bend as NatWide
import ./CodecWideSelect.bend as WideProofs
import ./CodecWideSelectLaws.bend as Select

def DropMass(+n: Nat, +state: Diff.State) -> Data:
  Sigma<&2, &2, {Diff.removed_mass(state) == DiffProofs.dropped_count(n, state) : Nat},
    _ => DiffProofs.Partition(n, state)>

def DropReady(+n: Nat, +state: Diff.State) -> Data:
  match n:
    case 0n: DropMass(0n, state)
    case 1n+k:
      Sigma<&2, &2, DropMass(1n+k, state), _ =>
        Sigma<&2, &2, DropReady(k, Diff.step(k, state, False{})), _ => DropReady(k, Diff.step(k, state, True{}))>>

def drop_weight(+n: Nat, +state: Diff.State, ready: DropReady(n, state)) -> DropMass(n, state):
  match n:
    case 0n: ready
    case 1n+k:
      (mass, _, _) = ready
      mass

def align_drop(+n: Nat, +from: Diff.State, +to: Diff.State, eq: {from == to : Diff.State}, ready: DropReady(n, from)) -> DropReady(n, to):
  %eq : DropReady(n, _)
  ready

def drop_ready(+n: Nat, +p: Nat, +extra: Nat, +prefix: Word(p), +width: {Nat.add(p, n) == 200n : Nat}) ->
  DropReady(n, Diff.at_prefix(p, extra, prefix)):
  match n:
    case 0n:
      (Union.codec_cap_union_prefix_mass_exact(p, 0n, prefix, width), DiffProofs.prefix_partition(0n, p, extra, prefix, width))
    case 1n++k:
      +state = Diff.at_prefix(p, extra, prefix)
      +zero = UnionProofs.push(p, prefix, False{})
      +one = UnionProofs.push(p, prefix, True{})
      +next = Earlier.next_width(p, k, width)
      ((Union.codec_cap_union_prefix_mass_exact(p, 1n+k, prefix, width), DiffProofs.prefix_partition(1n+k, p, extra, prefix, width)),
        align_drop(k, Diff.at_prefix(1n+p, extra, zero), Diff.step(k, state, False{}), DiffProofs.prefix_step(p, k, extra, prefix, False{}),
          drop_ready(k, 1n+p, extra, zero, next)),
        align_drop(k, Diff.at_prefix(1n+p, extra, one), Diff.step(k, state, True{}), DiffProofs.prefix_step(p, k, extra, prefix, True{}),
          drop_ready(k, 1n+p, extra, one, next)))

def clean_leaf(+accept: Bool, +drop: Bool, empty: {Codec.size(drop) == 0n : Nat}) ->
  {Codec.leaf(accept) == Codec.leaf(Bool.and(accept, Bool.not(drop))) : Codec.Table<0n>}:
  match accept drop:
    case False{} False{}: {==}
    case True{} False{}: {==}
    case _ True{}: Empty.absurd({Codec.leaf(accept) == Codec.leaf(Bool.and(accept, Bool.not(True{}))) : Codec.Table<0n>},
      Language.nonzero_zero(0n, empty))

def excluded_leaf(+accept: Bool, +drop: Bool, +pred: Nat, positive: {Codec.size(drop) == 1n+pred : Nat}, id: Nat) ->
  {None{} == Codec.leaf_select(Bool.and(accept, Bool.not(drop)), id) : Maybe<&2, Word(0n)>}:
  match accept drop:
    case _ False{}: Empty.absurd({None{} == Codec.leaf_select(Bool.and(accept, Bool.not(False{})), id) : Maybe<&2, Word(0n)>},
      Language.nonzero_zero(pred, Equal.sym(Nat, 0n, 1n+pred, positive)))
    case True{} True{}: {==}
    case False{} True{}: {==}

def clean_table(+n: Nat, +state: Diff.State, +empty: {DiffProofs.dropped_count(n, state) == 0n : Nat}) ->
  {Diff.base_table(n, state) == Diff.keep_table(n, state) : Codec.Table<n>}:
  match n state:
    case 0n Diff.State{_, _, _}:
      clean_leaf(Diff.base_accept(state), Diff.exclusion(state), empty)
    case 1n++k Diff.State{_, _, _}:
      +zero = Diff.step(k, state, False{})
      +one = Diff.step(k, state, True{})
      +zd = DiffProofs.dropped_count(k, zero)
      +od = DiffProofs.dropped_count(k, one)
      %clean_table(k, zero, Walk.zero_left(zd, od, empty)) :
        {Codec.fork(k, Diff.base_table(k, zero), Diff.base_table(k, one)) == Codec.fork(k, _, Diff.keep_table(k, one)) : Codec.Table<1n+k>}
      %clean_table(k, one, Walk.zero_right(zd, od, empty)) :
        {Codec.fork(k, Diff.base_table(k, zero), Diff.base_table(k, one)) == Codec.fork(k, Diff.base_table(k, zero), _) : Codec.Table<1n+k>}
      {==}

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

def retained_weight(+quota: Nat, +fuel: Nat, +n: Nat, +state: Diff.State, +actual: Digits.Number,
  base_ok: Select.Weight(1n+quota, 2n+fuel, actual, DiffProofs.base_count(n, state)),
  drop_ok: DropMass(n, state), small: Laws.FitsScalar(1n+quota, Diff.removed_mass(state))) ->
  Select.Weight(1n+quota, 2n+fuel, Filter.subtract_count_at(1n+quota, actual, Diff.removed_mass(state)), DiffProofs.retained_count(n, state)):
  (value, valid) = base_ok
  (drop_value, partition) = drop_ok
  +base = {1n+quota : Nat}
  +count = DiffProofs.base_count(n, state)
  +removed = Diff.removed_mass(state)
  +expected = DiffProofs.dropped_count(n, state)
  +kept = DiffProofs.retained_count(n, state)
  +number = Values.value(base, actual)
  +out = Filter.subtract_count_at(base, actual, removed)
  +total = Equal.trans(Nat, number, count, Nat.add(removed, kept), value,
    Equal.trans(Nat, count, Nat.add(expected, kept), Nat.add(removed, kept), partition,
      Equal.cong(Nat, Nat, part => Nat.add(part, kept), expected, removed, Equal.sym(Nat, removed, expected, drop_value))))
  pack_weight(base, 2n+fuel, out, Nat.sub(number, removed), kept, reveals_kept(number, removed, kept, total),
    Rank.codec_cap_native_subtract_count_exact(quota, fuel, actual, removed, valid, small, covered(removed, kept, number, total)))

def rewrite_small(+base: Nat, +count: Nat, +next: Nat, same: {count == next : Nat}, small: Laws.FitsScalar(base, count)) ->
  Laws.FitsScalar(base, next):
  %same : Laws.FitsScalar(base, _)
  small

def same_mass(+n: Nat, +state: Diff.State, mass: DropMass(n, state)) -> {Diff.removed_mass(state) == DiffProofs.dropped_count(n, state) : Nat}:
  (same, _) = mass
  same

def walk(~weight: Nat -> Sweep.Cursor -> Digits.Number, +quota: Nat, +fuel: Nat, +n: Nat,
  +cursor: Sweep.Cursor, +state: Diff.State, +removed: Nat, +id: Digits.Number,
  ready: Select.Ready(~weight, 1n+quota, 2n+fuel, n, cursor, Diff.base_table(n, state)),
  evidence: DropReady(n, state), id_ok: Sub.Valid(1n+quota, 2n+fuel, id),
  exact: {DiffProofs.dropped_count(n, state) == removed : Nat}, +small: Laws.FitsScalar(1n+quota, removed)) ->
  {Laws.native(~weight, 1n+quota, n, cursor, state, removed, id) ==
    Codec.select(n, Diff.keep_table(n, state), Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}:
  match n state removed:
    case m Diff.State{_, _, _} 0n:
      %clean_table(m, state, exact) : {Wide.select_at(~weight, 1n+quota, m, cursor, id) ==
        Codec.select(m, _, Values.value(1n+quota, id)) : Maybe<&2, Word(m)>}
      Select.codec_wide_select_exact(~weight, quota, 2n+fuel, m, cursor, Diff.base_table(m, state), id, ready, id_ok)
    case 0n Diff.State{_, _, _} 1n+r:
      excluded_leaf(Diff.base_accept(state), Diff.exclusion(state), r, exact, Values.value(1n+quota, id))
    case 1n++k Diff.State{_, _, _} 1n++r:
      (_, +ready_zero, ready_one) = ready
      (_, +drop_zero, drop_one) = evidence
      +base = {1n+quota : Nat}
      +zero = Sweep.step(k, cursor, False{})
      +one = Sweep.step(k, cursor, True{})
      +zero_state = Diff.step(k, state, False{})
      +one_state = Diff.step(k, state, True{})
      +removed_left = Diff.removed_mass(zero_state)
      +z_count = DiffProofs.dropped_count(k, zero_state)
      +o_count = DiffProofs.dropped_count(k, one_state)
      +removed_right = Nat.sub(1n+r, removed_left)
      +z_weight = drop_weight(k, zero_state, drop_zero)
      +left_exact = same_mass(k, zero_state, z_weight)
      +sum = Equal.trans(Nat, Nat.add(removed_left, o_count), Nat.add(z_count, o_count), 1n+r,
        Equal.cong(Nat, Nat, part => Nat.add(part, o_count), removed_left, z_count, left_exact), exact)
      +right_exact = Walk.remaining(removed_left, o_count, 1n+r, sum)
      +small_left = bounded_child(base, removed_left, Nat.add(removed_left, o_count), 1n+r, sum, NatWide.le_append(removed_left, o_count), small)
      small_right = rewrite_small(base, o_count, removed_right, right_exact, bounded_child(base, o_count, Nat.add(removed_left, o_count), 1n+r, sum, NatWide.le_right_term(removed_left, o_count), small))
      +left = Filter.subtract_count_at(base, weight(k, zero), removed_left)
      WideProofs.choose_counted(quota, 2n+fuel, k, id, left, Diff.keep_table(k, zero_state), Diff.keep_table(k, one_state), id_ok,
        retained_weight(quota, fuel, k, zero_state, weight(k, zero),
          WideProofs.weight_at(~weight, base, 2n+fuel, k, zero, Diff.base_table(k, zero_state), ready_zero), z_weight, small_left),
        i => Laws.native(~weight, base, k, zero, zero_state, removed_left, i),
        i => Laws.native(~weight, base, k, one, one_state, removed_right, i),
        +i => ok => walk(~weight, quota, fuel, k, zero, zero_state, removed_left, i, ready_zero, drop_zero, ok,
          Equal.sym(Nat, removed_left, z_count, left_exact), small_left),
        +i => ok => walk(~weight, quota, fuel, k, one, one_state, removed_right, i, ready_one, drop_one, ok, right_exact, small_right))

def Laws.codec_two_cap_native_select_exact(weight, quota, fuel, n, p, extra_holes, prefix, width, cursor, id, ready, id_ok, small):
  +state = Diff.at_prefix(p, extra_holes, prefix)
  +drop = drop_ready(n, p, extra_holes, prefix, width)
  +removed = Diff.removed_mass(state)
  walk(~weight, quota, fuel, n, cursor, state, removed, id, ready, drop, id_ok,
    Equal.sym(Nat, removed, DiffProofs.dropped_count(n, state), same_mass(n, state, drop_weight(n, state, drop))), small)
