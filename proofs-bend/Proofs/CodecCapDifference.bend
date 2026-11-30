import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./Arithmetic.bend as A
import ./BoardCodec.bend as DenseProofs
import ./BoardCodecLaws.bend as Dense
import ./CodecCapDifferenceLaws.bend as Laws
import ./CodecCapStats.bend as StatsProofs
import ./CodecCapStatsLaws.bend as Stats
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union
import ./CodecDifference.bend as Difference
import ./CodecQuery.bend as Query

def removed_table(+n: Nat, state: Laws.State) -> Codec.Table<n>:
  Laws.State{_, _, cursor} = state
  Union.reference(n, cursor)

def base_count(+n: Nat, state: Laws.State) -> Nat:
  Codec.count(n, Laws.base_table(n, state))

def dropped_count(+n: Nat, state: Laws.State) -> Nat:
  Codec.count(n, removed_table(n, state))

def retained_count(+n: Nat, state: Laws.State) -> Nat:
  Codec.count(n, Laws.keep_table(n, state))

def leaf_partition(+base: Bool, +drop: Bool, inside: {drop == True{} : Bool} -> {base == True{} : Bool}) ->
  {Codec.size(base) == Nat.add(Codec.size(drop), Codec.size(Bool.and(base, Bool.not(drop)))) : Nat}:
  match base drop:
    case False{} False{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: Empty.absurd({0n == 1n : Nat}, A.false_true(inside({==})))

def SubsetAt(+p: Nat, +extra: Nat) -> Type:
  @+word: Word(p) ->
    {Laws.exclusion(Laws.at_prefix(p, extra, word)) == True{} : Bool} ->
    {Laws.base_accept(Laws.at_prefix(p, extra, word)) == True{} : Bool}

def subset_at(+p: Nat, +extra: Nat, width: {p == 200n : Nat}) -> SubsetAt(p, extra):
  %Equal.sym(Nat, p, 200n, width) : SubsetAt(_, extra)
  +word => yes => Stats.codec_two_cap_filter_inside_catalog(word, extra, yes)

def collect_appended(+p: Nat, +prior: +List<Bool>, +word: Word(p), +bit: Bool) ->
  {Codec.collect(1n+p, prior, UnionProofs.push(p, word, bit)) ==
    Con{bit, Codec.collect(p, prior, word)} : +List<Bool>}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, tail}: collect_appended(k, Con{head, prior}, tail, bit)

def scan_appended(+p: Nat, +cursor: Filter.BucketCursor, +word: Word(p), +bit: Bool) ->
  {Union.read_family(1n+p, cursor, UnionProofs.push(p, word, bit)) ==
    Filter.family_step(Union.read_family(p, cursor, word), bit) : Filter.BucketCursor}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, tail}: scan_appended(k, Filter.family_step(cursor, head), tail, bit)

def prefix_step(+p: Nat, +n: Nat, +extra: Nat, +word: Word(p), +bit: Bool) ->
  {Laws.at_prefix(1n+p, extra, UnionProofs.push(p, word, bit)) ==
    Laws.step(n, Laws.at_prefix(p, extra, word), bit) : Laws.State}:
  +key = Stats.carrier_key(2n+extra)
  +cursor = Union.read_family(1n+p, Filter.family_start(), UnionProofs.push(p, word, bit))
  +next_cursor = Filter.family_step(Union.read_family(p, Filter.family_start(), word), bit)
  +trail = Codec.collect(1n+p, [], UnionProofs.push(p, word, bit))
  +next_trail : +List<Bool> = Con{bit, Codec.collect(p, [], word)}
  Equal.trans(Laws.State, Laws.State{key, trail, cursor}, Laws.State{key, next_trail, cursor}, Laws.State{key, next_trail, next_cursor},
    Equal.cong(+List<Bool>, Laws.State, bits => Laws.State{key, bits, cursor}, trail, next_trail, collect_appended(p, [], word, bit)),
    Equal.cong(Filter.BucketCursor, Laws.State, scan => Laws.State{key, next_trail, scan}, cursor, next_cursor,
      scan_appended(p, Filter.family_start(), word, bit)))

def Partition(+n: Nat, +state: Laws.State) -> Data:
  {base_count(n, state) == Nat.add(dropped_count(n, state), retained_count(n, state)) : Nat}

def move_partition(+n: Nat, +source: Laws.State, +target: Laws.State, equality: {source == target : Laws.State},
  proof: Partition(n, source)) -> Partition(n, target):
  %equality : Partition(n, _)
  proof

def fork_partition(+n: Nat, +state: Laws.State, zero_proof: Partition(n, Laws.step(n, state, False{})),
  one_proof: Partition(n, Laws.step(n, state, True{}))) -> Partition(1n+n, state):
  match state:
    case Laws.State{_, _, _}:
      +zero = Laws.step(n, state, False{})
      +one = Laws.step(n, state, True{})
      +zd = dropped_count(n, zero)
      +zr = retained_count(n, zero)
      +od = dropped_count(n, one)
      +orr = retained_count(n, one)
      Equal.trans(Nat, Nat.add(base_count(n, zero), base_count(n, one)), Nat.add(Nat.add(zd, zr), Nat.add(od, orr)),
        Nat.add(Nat.add(zd, od), Nat.add(zr, orr)),
        Query.sum_exact(base_count(n, zero), base_count(n, one), Nat.add(zd, zr), Nat.add(od, orr), zero_proof, one_proof),
        Difference.regroup(zd, zr, od, orr))

def prefix_partition(+n: Nat, +p: Nat, +extra: Nat, +word: Word(p), width: {Nat.add(p, n) == 200n : Nat}) ->
  Partition(n, Laws.at_prefix(p, extra, word)):
  match n:
    case 0n:
      +state = Laws.at_prefix(p, extra, word)
      +full = Equal.trans(Nat, p, Nat.add(p, 0n), 200n, Equal.sym(Nat, Nat.add(p, 0n), p, A.add_zero(p)), width)
      leaf_partition(Laws.base_accept(state), Laws.exclusion(state), yes => subset_at(p, extra, full, word, yes))
    case 1n+k:
      +state = Laws.at_prefix(p, extra, word)
      +z_word = UnionProofs.push(p, word, False{})
      +o_word = UnionProofs.push(p, word, True{})
      +next_width = Equal.trans(Nat, 1n+Nat.add(p, k), Nat.add(p, 1n+k), 200n,
        Equal.sym(Nat, Nat.add(p, 1n+k), 1n+Nat.add(p, k), A.add_succ(p, k)), width)
      fork_partition(k, state,
        move_partition(k, Laws.at_prefix(1n+p, extra, z_word), Laws.step(k, state, False{}),
          prefix_step(p, k, extra, word, False{}), prefix_partition(k, 1n+p, extra, z_word, next_width)),
        move_partition(k, Laws.at_prefix(1n+p, extra, o_word), Laws.step(k, state, True{}),
          prefix_step(p, k, extra, word, True{}), prefix_partition(k, 1n+p, extra, o_word, next_width)))

def Laws.codec_two_cap_retained_prefix_mass_exact(p, n, extra_holes, word, width):
  +state = Laws.at_prefix(p, extra_holes, word)
  +base = base_count(n, state)
  +drop = dropped_count(n, state)
  +kept = retained_count(n, state)
  +native_mass = Laws.removed_mass(state)
  %Equal.sym(Nat, native_mass, drop, Union.codec_cap_union_prefix_mass_exact(p, n, word, width)) :
    {Nat.sub(base, _) == kept : Nat}
  %Equal.sym(Nat, base, Nat.add(drop, kept), prefix_partition(n, p, extra_holes, word, width)) :
    {Nat.sub(_, drop) == kept : Nat}
  DenseProofs.shifted_sub(drop, kept)

def counted_retained(+n: Nat, +state: Laws.State) -> Dense.Counted(n, Laws.keep_table(n, state)):
  match n:
    case 0n: {==}
    case 1n+k:
      ({==}, counted_retained(k, Laws.step(k, state, False{})), counted_retained(k, Laws.step(k, state, True{})))

def Laws.codec_two_cap_reference_rank_exact(extra_holes, word):
  +state = Laws.at_prefix(0n, extra_holes, WNil{})
  Dense.board_codec_rank_exact(200n, Laws.keep_table(200n, state), word, counted_retained(200n, state))

def Laws.codec_two_cap_reference_select_exact(extra_holes, id):
  +state = Laws.at_prefix(0n, extra_holes, WNil{})
  Dense.board_codec_select_exact(200n, Laws.keep_table(200n, state), id, counted_retained(200n, state))
