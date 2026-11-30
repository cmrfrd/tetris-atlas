import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ./Arithmetic.bend as A
import ./BoardCodec.bend as DenseProofs
import ./BoardCodecLaws.bend as Dense
import ./CodecCapDifference.bend as Original
import ./CodecCapEarlier.bend as Earlier
import ./CodecCapMixed.bend as MixedProofs
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapMixedDifferenceLaws.bend as Laws
import ./CodecCapMixedSafety.bend as SafetyProofs
import ./CodecCapMixedSafetyLaws.bend as Safety
import ./CodecCapStatsLaws.bend as Stats
import ./CodecCapUnion.bend as UnionProofs
import ./CodecStateDifference.bend as DifferenceProofs
import ./CodecStateDifferenceLaws.bend as Difference
import ./CodecQuery.bend as Query

type Valid<-remaining: Nat, -state: Laws.State> is Data:
  Valid{extra: Nat, len: Nat, prefix: Word(len), width: {Nat.add(len, remaining) == 200n : Nat},
    exact: {Laws.at(len, extra, prefix) == state : Laws.State}}

def at_step(+n: Nat, +p: Nat, +extra: Nat, +word: Word(p), +bit: Bool) ->
  {Laws.at(1n+p, extra, UnionProofs.push(p, word, bit)) == Laws.step(n, Laws.at(p, extra, word), bit) : Laws.State}:
  +key = Stats.carrier_key(2n+extra)
  +extended = UnionProofs.push(p, word, bit)
  +cursor = Mixed.at(1n+p, extended)
  +pushed = Filter.mixed_step(Mixed.at(p, word), bit)
  +newtrail = Codec.collect(1n+p, [], extended)
  +trail : +List<Bool> = Con{bit, Codec.collect(p, [], word)}
  Equal.trans(Laws.State, Laws.State{key, newtrail, cursor}, Laws.State{key, trail, cursor}, Laws.State{key, trail, pushed},
    Equal.cong(+List<Bool>, Laws.State, bits => Laws.State{key, bits, cursor}, newtrail, trail, Original.collect_appended(p, [], word, bit)),
    Equal.cong(Filter.MixedCursor, Laws.State, scan => Laws.State{key, trail, scan}, cursor, pushed,
      MixedProofs.read_push(p, Filter.mixed_start(), word, bit)))

def descend(+n: Nat, +state: Laws.State, +bit: Bool, valid: Valid<1n+n, state>) -> Valid<n, Laws.step(n, state, bit)>:
  match valid:
    case Valid{+extra, +len, +prefix, width, exact}:
      +extended = UnionProofs.push(len, prefix, bit)
      +from = Laws.step(n, Laws.at(len, extra, prefix), bit)
      +to = Laws.step(n, state, bit)
      Valid{extra, 1n+len, extended, Earlier.next_width(len, n, width),
        Equal.trans(Laws.State, Laws.at(1n+len, extra, extended), from, to, at_step(n, len, extra, prefix, bit),
          Equal.cong(Laws.State, Laws.State, cursor => Laws.step(n, cursor, bit), Laws.at(len, extra, prefix), state, exact))}

def Inside(+p: Nat, +extra: Nat) -> Type:
  @+prefix: Word(p) -> {Laws.drop(Laws.at(p, extra, prefix)) == True{} : Bool} ->
    {Laws.base(Laws.at(p, extra, prefix)) == True{} : Bool}

def at_full_width(+p: Nat, +extra: Nat, width: {p == 200n : Nat}) -> Inside(p, extra):
  %Equal.sym(Nat, p, 200n, width) : Inside(_, extra)
  +prefix => hit => Safety.codec_cap_mixed_inside_catalog(prefix, extra, hit)

def inside(+state: Laws.State, valid: Valid<0n, state>, hit: {Laws.drop(state) == True{} : Bool}) ->
  {Laws.base(state) == True{} : Bool}:
  match valid:
    case Valid{+extra, +len, +prefix, width, +exact}:
      +from = Laws.at(len, extra, prefix)
      +agree = Equal.cong(Laws.State, Bool, Laws.drop, from, state, exact)
      +yes = Equal.trans(Bool, Laws.drop(from), Laws.drop(state), True{}, agree, hit)
      +full = Equal.trans(Nat, len, Nat.add(len, 0n), 200n, Equal.sym(Nat, Nat.add(len, 0n), len, A.add_zero(len)), width)
      %exact : {Laws.base(_) == True{} : Bool}
      at_full_width(len, extra, full, prefix, yes)

def base_count(+n: Nat, state: Laws.State) -> Nat:
  Codec.count(n, Laws.base_table(n, state))

def expanded_base(+n: Nat, state: Laws.State) -> Nat:
  Difference.count_of(~Laws.State, ~(n => state => bit => Laws.step(n, state, bit)), ~Laws.base, n, state)

def base_counts_agree(+n: Nat, +state: Laws.State) -> {expanded_base(n, state) == base_count(n, state) : Nat}:
  match n state:
    case 0n Laws.State{_, _, _}: {==}
    case 1n+k Laws.State{_, _, _}:
      +zero = Laws.step(k, state, False{})
      +one = Laws.step(k, state, True{})
      Query.sum_exact(expanded_base(k, zero), expanded_base(k, one), base_count(k, zero), base_count(k, one),
        base_counts_agree(k, zero), base_counts_agree(k, one))

def dropped_count(+n: Nat, state: Laws.State) -> Nat:
  Difference.count_of(~Laws.State, ~(n => state => bit => Laws.step(n, state, bit)), ~Laws.drop, n, state)

def mixed_count(+n: Nat, state: Laws.State) -> Nat:
  Laws.State{_, _, cursor} = state
  MixedProofs.count(n, cursor)

def drop_counts_agree(+n: Nat, +state: Laws.State) -> {dropped_count(n, state) == mixed_count(n, state) : Nat}:
  match n state:
    case 0n Laws.State{_, _, _}: {==}
    case 1n+k Laws.State{_, _, _}:
      +zero = Laws.step(k, state, False{})
      +one = Laws.step(k, state, True{})
      Query.sum_exact(dropped_count(k, zero), dropped_count(k, one), mixed_count(k, zero), mixed_count(k, one),
        drop_counts_agree(k, zero), drop_counts_agree(k, one))

def subtract_exact(+base: Nat, +mass: Nat, +removed: Nat, +kept: Nat,
  equal_mass: {mass == removed : Nat}, partitions: {base == Nat.add(removed, kept) : Nat}) ->
  {Nat.sub(base, mass) == kept : Nat}:
  %Equal.sym(Nat, mass, removed, equal_mass) : {Nat.sub(base, _) == kept : Nat}
  %Equal.sym(Nat, base, Nat.add(removed, kept), partitions) : {Nat.sub(_, removed) == kept : Nat}
  DenseProofs.shifted_sub(removed, kept)

def kept_count(+n: Nat, state: Laws.State) -> Nat:
  Codec.count(n, Laws.kept_table(n, state))

def Partition(+n: Nat, +state: Laws.State) -> Data:
  {base_count(n, state) == Nat.add(mixed_count(n, state), kept_count(n, state)) : Nat}

def partition(+n: Nat, +state: Laws.State, valid: Valid<n, state>) -> Partition(n, state):
  +base = base_count(n, state)
  +expanded = expanded_base(n, state)
  +kept = kept_count(n, state)
  +removed = dropped_count(n, state)
  +raw = mixed_count(n, state)
  +exact = Difference.codec_state_difference_partition(~Laws.State, ~(n => state => bit => Laws.step(n, state, bit)), ~Laws.base, ~Laws.drop,
    ~(n => state => Valid<n, state>), ~descend, ~inside, n, state, valid)
  Equal.trans(Nat, base, expanded, Nat.add(raw, kept),
    Equal.sym(Nat, expanded, base, base_counts_agree(n, state)),
    Equal.trans(Nat, expanded, Nat.add(removed, kept), Nat.add(raw, kept), exact,
      Equal.cong(Nat, Nat, count => Nat.add(count, kept), removed, raw, drop_counts_agree(n, state))))

def Laws.codec_cap_mixed_retained_prefix_mass_exact(p, n, extra, word, width):
  +state = Laws.at(p, extra, word)
  subtract_exact(base_count(n, state), Filter.mixed_mass(Mixed.at(p, word)), mixed_count(n, state), kept_count(n, state),
    Mixed.codec_cap_mixed_prefix_count_exact(n, p, word, width), partition(n, state, Valid{extra, p, word, width, {==}}))

def counted(+n: Nat, +state: Laws.State) -> Dense.Counted(n, Laws.kept_table(n, state)):
  match n:
    case 0n: {==}
    case 1n+k: ({==}, counted(k, Laws.step(k, state, False{})), counted(k, Laws.step(k, state, True{})))

def Laws.codec_cap_mixed_reference_rank_exact(extra, word):
  +state = Laws.at(0n, extra, WNil{})
  Dense.board_codec_rank_exact(200n, Laws.kept_table(200n, state), word, counted(200n, state))

def Laws.codec_cap_mixed_reference_select_exact(extra, id):
  +state = Laws.at(0n, extra, WNil{})
  Dense.board_codec_select_exact(200n, Laws.kept_table(200n, state), id, counted(200n, state))
