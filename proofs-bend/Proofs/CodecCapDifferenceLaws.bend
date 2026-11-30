import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecCounting.bend as Counting
import ./BoardCodecLaws.bend as Dense
import ./CodecCapStatsLaws.bend as Stats
import ./CodecCapUnionLaws.bend as Union

# 64. Exact subtraction in the two-cap reference language

type State is Data:
  State{key: Catalog.Key, prefix: +List<Bool>, cursor: Filter.BucketCursor}

def at_prefix(+p: Nat, extra: Nat, +word: Word(p)) -> State:
  State{Stats.carrier_key(2n+extra), Codec.collect(p, [], word), Union.read_family(p, Filter.family_start(), word)}

def base_accept(state: State) -> Bool:
  State{key, prefix, _} = state
  Catalog.structural(key, prefix)

def exclusion(state: State) -> Bool:
  State{_, _, cursor} = state
  Union.accepts_family(cursor)

def keep(+state: State) -> Bool:
  Bool.and(base_accept(state), Bool.not(exclusion(state)))

def step(n: Nat, state: State, +bit: Bool) -> State:
  State{key, prefix, cursor} = state
  State{key, Con{bit, prefix}, Filter.family_step(cursor, bit)}

def base_table(+n: Nat, state: State) -> Codec.Table<n>:
  State{key, prefix, _} = state
  Codec.build(~Catalog.Key, ~Catalog.structural, n, key, prefix)

def keep_table(+n: Nat, state: State) -> Codec.Table<n>:
  Counting.expand(~State, ~(n => state => bit => step(n, state, bit)), ~(state => keep(state)), n, state)

def removed_mass(state: State) -> Nat:
  State{_, _, cursor} = state
  Filter.family_mass(cursor)

# Guarantees: subtracting the actual exclusion mass from the structural reference mass gives the exact number of retained completions at any prefix.
# Why it matters: each remaining branch contains precisely the boards that should receive IDs.
law codec_two_cap_retained_prefix_mass_exact:
  for +p: Nat
  for +n: Nat
  for +extra_holes: Nat
  for +word: Word(p)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {Nat.sub(Codec.count(n, base_table(n, at_prefix(p, extra_holes, word))),
      removed_mass(at_prefix(p, extra_holes, word))) ==
    Codec.count(n, keep_table(n, at_prefix(p, extra_holes, word))) : Nat}

# Guarantees: the scalar reference rank accepts precisely the retained words and selects back the same word at its in-range ID.
# Why it matters: the logical target for the native rank path is a dense bijection.
law codec_two_cap_reference_rank_exact:
  for +extra_holes: Nat
  for +word: Word(200n)
  Dense.Encoding(200n, keep_table(200n, at_prefix(0n, extra_holes, WNil{})), word,
    Codec.rank(200n, keep_table(200n, at_prefix(0n, extra_holes, WNil{})), word))

# Guarantees: every in-range reference ID decodes once and ranks back to itself, and out-of-range IDs are rejected.
# Why it matters: native decode must implement this exact retained interval.
law codec_two_cap_reference_select_exact:
  for +extra_holes: Nat
  for +id: Nat
  Dense.Decoding(200n, keep_table(200n, at_prefix(0n, extra_holes, WNil{})), id,
    Codec.select(200n, keep_table(200n, at_prefix(0n, extra_holes, WNil{})), id))
