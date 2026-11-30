import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecCounting.bend as Count
import ./BoardCodecLaws.bend as Dense
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapStatsLaws.bend as Stats

# 81. Dense IDs after original and split-hole exclusions

type State is Data:
  State{key: Catalog.Key, prefix: +List<Bool>, cursor: Filter.MixedCursor}

def at(+p: Nat, extra: Nat, +word: Word(p)) -> State:
  State{Stats.carrier_key(2n+extra), Codec.collect(p, [], word), Mixed.at(p, word)}

def base(state: State) -> Bool:
  State{key, prefix, _} = state
  Catalog.structural(key, prefix)

def drop(state: State) -> Bool:
  State{_, _, cursor} = state
  Mixed.accepts(cursor)

def keep(+state: State) -> Bool:
  Bool.and(base(state), Bool.not(drop(state)))

def step(n: Nat, state: State, +bit: Bool) -> State:
  State{key, prefix, cursor} = state
  State{key, Con{bit, prefix}, Filter.mixed_step(cursor, bit)}

def base_table(+n: Nat, state: State) -> Codec.Table<n>:
  State{key, prefix, _} = state
  Codec.build(~Catalog.Key, ~Catalog.structural, n, key, prefix)

def kept_table(+n: Nat, state: State) -> Codec.Table<n>:
  Count.expand(~State, ~(n => state => bit => step(n, state, bit)), ~(state => keep(state)), n, state)

# Guarantees: subtracting the native six-bucket mass from the exact catalog branch size gives the exact retained branch size.
# Why it matters: the mixed filter's skip counts preserve every retained word and allocate no IDs to excluded words.
law codec_cap_mixed_retained_prefix_mass_exact:
  for +p: Nat
  for +n: Nat
  for +extra: Nat
  for +word: Word(p)
  for +width: {Nat.add(p, n) == 200n : Nat}
  {Nat.sub(Codec.count(n, base_table(n, at(p, extra, word))), Filter.mixed_mass(Mixed.at(p, word))) ==
    Codec.count(n, kept_table(n, at(p, extra, word))) : Nat}

# Guarantees: reference rank accepts exactly the retained words, and each assigned ID selects the original word.
# Why it matters: the retained catalog has a dense reference encoding for every applicable hole budget.
law codec_cap_mixed_reference_rank_exact:
  for +extra: Nat
  for +word: Word(200n)
  Dense.Encoding(200n, kept_table(200n, at(0n, extra, WNil{})), word,
    Codec.rank(200n, kept_table(200n, at(0n, extra, WNil{})), word))

# Guarantees: every in-range reference ID selects exactly one retained word and ranks back to itself.
# Why it matters: the retained reference count is the precise exclusive upper bound for IDs.
law codec_cap_mixed_reference_select_exact:
  for +extra: Nat
  for +id: Nat
  Dense.Decoding(200n, kept_table(200n, at(0n, extra, WNil{})), id,
    Codec.select(200n, kept_table(200n, at(0n, extra, WNil{})), id))
