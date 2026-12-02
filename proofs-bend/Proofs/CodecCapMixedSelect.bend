import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./CodecCapMixed.bend as MixedProofs
import ./CodecCapMixedDifference.bend as DiffProofs
import ./CodecCapMixedDifferenceLaws.bend as Diff
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapMixedSelectLaws.bend as Laws
import ./CodecDigitsLaws.bend as Values
import ./CodecExclusionSelect.bend as SelectProofs
import ./CodecExclusionSelectLaws.bend as Select

def kept(+n: Nat, +state: Diff.State) -> Codec.Table<n>:
  Select.kept(~Filter.MixedCursor, ~(s => b => Filter.mixed_step(s, b)), ~Mixed.accepts,
    n, Diff.base_table(n, state), Laws.pattern(state))

def kept_agrees(+n: Nat, +state: Diff.State) -> {kept(n, state) == Diff.kept_table(n, state) : Codec.Table<n>}:
  match n state:
    case 0n Diff.State{_, _, _}: {==}
    case 1n+k Diff.State{_, _, _}:
      +zero = Diff.step(k, state, False{})
      +one = Diff.step(k, state, True{})
      +zl = kept(k, zero)
      +ol = kept(k, one)
      +z = Diff.kept_table(k, zero)
      +o = Diff.kept_table(k, one)
      Equal.trans(Codec.Table<n>, Codec.fork(k, zl, ol), Codec.fork(k, z, ol), Codec.fork(k, z, o),
        Equal.cong(Codec.Table<k>, Codec.Table<n>, child => Codec.fork(k, child, ol), zl, z, kept_agrees(k, zero)),
        Equal.cong(Codec.Table<k>, Codec.Table<n>, child => Codec.fork(k, z, child), ol, o, kept_agrees(k, one)))

def exact_at(+n: Nat, +state: Diff.State, valid: DiffProofs.Valid<n, state>) ->
  {Filter.mixed_mass(Laws.pattern(state)) == MixedProofs.count(n, Laws.pattern(state)) : Nat}:
  match valid:
    case DiffProofs.Valid{_, len, prefix, width, same}:
      %same : {Filter.mixed_mass(Laws.pattern(_)) == MixedProofs.count(n, Laws.pattern(_)) : Nat}
      Mixed.codec_cap_mixed_prefix_count_exact(n, len, prefix, width)

def mass_at(+n: Nat, +state: Diff.State, +valid: DiffProofs.Valid<n, state>) ->
  Select.Mass(~Filter.MixedCursor, ~(s => b => Filter.mixed_step(s, b)), ~Mixed.accepts, ~Filter.mixed_mass,
    n, Diff.base_table(n, state), Laws.pattern(state)):
  match state:
    case Diff.State{_, _, _}:
      +removed = DiffProofs.mixed_count(n, state)
      +refined = Diff.kept_table(n, state)
      +expected = kept(n, state)
      +raw = DiffProofs.base_count(n, state)
      (exact_at(n, state, valid),
        Equal.trans(Nat, raw, Nat.add(removed, Codec.count(n, refined)), Nat.add(removed, Codec.count(n, expected)),
          DiffProofs.partition(n, state, valid),
          Equal.cong(Codec.Table<n>, Nat, x => Nat.add(removed, Codec.count(n, x)), refined, expected,
            Equal.sym(Codec.Table<n>, expected, refined, kept_agrees(n, state)))))

def ready_at(+n: Nat, +state: Diff.State, +valid: DiffProofs.Valid<n, state>) ->
  Select.Ready(~Filter.MixedCursor, ~(s => b => Filter.mixed_step(s, b)), ~Mixed.accepts, ~Filter.mixed_mass,
    n, Diff.base_table(n, state), Laws.pattern(state)):
  match n state:
    case 0n Diff.State{_, _, _}: mass_at(0n, state, valid)
    case 1n+k Diff.State{_, _, _}:
      (mass_at(1n+k, state, valid),
        ready_at(k, Diff.step(k, state, False{}), DiffProofs.descend(k, state, False{}, valid)),
        ready_at(k, Diff.step(k, state, True{}), DiffProofs.descend(k, state, True{}, valid)))

def Laws.codec_cap_mixed_native_select_exact(weight, quota, fuel, n, p, extra, prefix, width, cursor, id, base_ready, id_ok, small):
  +base : Nat = 1n+quota
  +state = Diff.at(p, extra, prefix)
  +pattern = Laws.pattern(state)
  +amount = Values.value(base, id)
  +expect = kept(n, state)
  +run = Laws.native(~weight, base, n, cursor, pattern, id)
  Equal.trans(Maybe<&2, Word(n)>, run, Codec.select(n, expect, amount), Codec.select(n, Diff.kept_table(n, state), amount),
    Select.codec_native_exclusion_select_exact(~Filter.MixedCursor, ~(s => b => Filter.mixed_step(s, b)), ~Mixed.accepts,
      ~Filter.mixed_mass, ~weight, quota, fuel, n, cursor, Diff.base_table(n, state), pattern, Filter.mixed_mass(pattern), id, base_ready,
      ready_at(n, state, DiffProofs.Valid{extra, p, prefix, width, {==}}), id_ok, {==}, small),
    Equal.cong(Codec.Table<n>, Maybe<&2, Word(n)>, table => Codec.select(n, table, amount),
      expect, Diff.kept_table(n, state), kept_agrees(n, state)))
