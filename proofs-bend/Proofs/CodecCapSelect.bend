import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapDifference.bend as DiffProofs
import ./CodecCapDifferenceLaws.bend as Diff
import ./CodecCapSelectLaws.bend as Laws
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union
import ./CodecDifference.bend as Counts
import ./CodecDigitsLaws.bend as Values
import ./CodecExclusionSelect.bend as SelectProofs
import ./CodecExclusionSelectLaws.bend as Select

def retained(+n: Nat, +state: Diff.State) -> Codec.Table<n>:
  Select.kept(~Filter.BucketCursor, ~(s => b => Filter.family_step(s, b)), ~Union.accepts_family,
    n, Diff.base_table(n, state), Laws.pattern(state))

def retained_exact(+n: Nat, +state: Diff.State) -> {retained(n, state) == Diff.keep_table(n, state) : Codec.Table<n>}:
  match n state:
    case 0n Diff.State{_, _, _}: {==}
    case 1n+k Diff.State{_, _, _}:
      +zero = Diff.step(k, state, False{})
      +one = Diff.step(k, state, True{})
      +from_left = retained(k, zero)
      +from_right = retained(k, one)
      +to_left = Diff.keep_table(k, zero)
      +to_right = Diff.keep_table(k, one)
      Equal.trans(Codec.Table<n>, Codec.fork(k, from_left, from_right), Codec.fork(k, to_left, from_right), Codec.fork(k, to_left, to_right),
        Equal.cong(Codec.Table<k>, Codec.Table<n>, child => Codec.fork(k, child, from_right), from_left, to_left, retained_exact(k, zero)),
        Equal.cong(Codec.Table<k>, Codec.Table<n>, child => Codec.fork(k, to_left, child), from_right, to_right, retained_exact(k, one)))

def Ready(+n: Nat, +state: Diff.State) -> Data:
  Select.Ready(~Filter.BucketCursor, ~(s => b => Filter.family_step(s, b)), ~Union.accepts_family, ~Filter.family_mass,
    n, Diff.base_table(n, state), Laws.pattern(state))

def measure(+n: Nat, +p: Nat, +extra: Nat, +prefix: Word(p), +width: {Nat.add(p, n) == 200n : Nat}) ->
  Select.Mass(~Filter.BucketCursor, ~(s => b => Filter.family_step(s, b)), ~Union.accepts_family, ~Filter.family_mass,
    n, Diff.base_table(n, Diff.at_prefix(p, extra, prefix)), Laws.pattern(Diff.at_prefix(p, extra, prefix))):
  +state = Diff.at_prefix(p, extra, prefix)
  +base = DiffProofs.base_count(n, state)
  +removed = DiffProofs.dropped_count(n, state)
  +expected = retained(n, state)
  +known = Diff.keep_table(n, state)
  (Union.codec_cap_union_prefix_mass_exact(p, n, prefix, width),
    Equal.trans(Nat, base, Nat.add(removed, Codec.count(n, known)), Nat.add(removed, Codec.count(n, expected)),
      DiffProofs.prefix_partition(n, p, extra, prefix, width),
      Equal.cong(Codec.Table<n>, Nat, t => Nat.add(removed, Codec.count(n, t)), known, expected,
        Equal.sym(Codec.Table<n>, expected, known, retained_exact(n, state)))))

def align(+n: Nat, +from: Diff.State, +to: Diff.State, same: {from == to : Diff.State}, proof: Ready(n, from)) -> Ready(n, to):
  %same : Ready(n, _)
  proof

def ready(+n: Nat, +p: Nat, +extra: Nat, +prefix: Word(p), +width: {Nat.add(p, n) == 200n : Nat}) ->
  Ready(n, Diff.at_prefix(p, extra, prefix)):
  match n:
    case 0n: measure(0n, p, extra, prefix, width)
    case 1n++k:
      +state = Diff.at_prefix(p, extra, prefix)
      +zero = UnionProofs.push(p, prefix, False{})
      +one = UnionProofs.push(p, prefix, True{})
      +next = Counts.next_width(p, k, 200n, width)
      (measure(1n+k, p, extra, prefix, width),
        align(k, Diff.at_prefix(1n+p, extra, zero), Diff.step(k, state, False{}), DiffProofs.prefix_step(p, k, extra, prefix, False{}),
          ready(k, 1n+p, extra, zero, next)),
        align(k, Diff.at_prefix(1n+p, extra, one), Diff.step(k, state, True{}), DiffProofs.prefix_step(p, k, extra, prefix, True{}),
          ready(k, 1n+p, extra, one, next)))

def Laws.codec_two_cap_native_select_exact(weight, quota, fuel, n, p, extra, prefix, width, cursor, id, base_ready, id_ok, small):
  +base : Nat = 1n+quota
  +state = Diff.at_prefix(p, extra, prefix)
  +pattern = Laws.pattern(state)
  +amount = Values.value(base, id)
  +expect = retained(n, state)
  +run = Laws.native(~weight, base, n, cursor, state, Diff.removed_mass(state), id)
  Equal.trans(Maybe<&2, Word(n)>, run, Codec.select(n, expect, amount), Codec.select(n, Diff.keep_table(n, state), amount),
    Select.codec_native_exclusion_select_exact(~Filter.BucketCursor, ~(s => b => Filter.family_step(s, b)), ~Union.accepts_family,
      ~Filter.family_mass, ~weight, quota, fuel, n, cursor, Diff.base_table(n, state), pattern, Diff.removed_mass(state), id, base_ready,
      ready(n, p, extra, prefix, width), id_ok, {==}, small),
    Equal.cong(Codec.Table<n>, Maybe<&2, Word(n)>, table => Codec.select(n, table, amount),
      expect, Diff.keep_table(n, state), retained_exact(n, state)))
