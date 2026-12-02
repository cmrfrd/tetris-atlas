import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./CodecCapCompileLaws.bend as Compile
import ./CodecCapDifferenceLaws.bend as Family
import ./CodecCapMixedDifferenceLaws.bend as Mixed
import ./CodecCapStatsLaws.bend as Stats
import ./CodecExclusionRank.bend as Rank

# 418. Public encoding of the compiled two-cap formats

def Encodes(+base: Nat, +key: Catalog.Key, format: Filter.Format, excluded: Nat,
  +table: Codec.Table<Catalog.width(key)>, +word: Word(Catalog.width(key))) -> Type:
  Rank.Correct(base,11n,Filter.encode_at(base,key,Compile.plan_at(base,key,format,excluded),word),
    Codec.rank(Catalog.width(key),table,word))

# Guarantees: the native counted format encodes exactly the retained words and outputs the canonical dense reference rank.
# Why it matters: the real encoder can use one structural rank and one exclusion offset without enumerating retained boards.
law codec_compiled_two_cap_encode_exact:
  for +quota: Nat
  for +extra: Nat
  for +word: Word(Catalog.width(Stats.carrier_key(2n+extra)))
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  Encodes(1n+quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start()),
    Family.keep_table(Catalog.width(key),Family.at_prefix(0n,extra,WNil{})),word)

# Guarantees: the native mixed format encodes exactly the words retained by both exclusions and outputs their canonical dense ranks.
# Why it matters: adding the split-hole exclusions preserves a compact consecutive identifier space.
law codec_compiled_mixed_cap_encode_exact:
  for +quota: Nat
  for +extra: Nat
  for +word: Word(Catalog.width(Stats.carrier_key(2n+extra)))
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  Encodes(1n+quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start()),
    Mixed.kept_table(Catalog.width(key),Mixed.at(0n,extra,WNil{})),word)

# 419. Native round trips of the compiled two-cap formats

def Inverse(+base: Nat,+key: Catalog.Key,+plan: Filter.Codec<key>) -> Type:
  (@+word: Word(Catalog.width(key)) -> @+id: Digits.Number ->
    {Filter.encode_at(base,key,plan,word) == Some{id} : Maybe<&2,Digits.Number>} ->
    {Filter.decode_at(base,key,plan,id) == Some{word} : Maybe<&2,Word(Catalog.width(key))>})
  & (@+word: Word(Catalog.width(key)) -> @+id: Digits.Number ->
    {Filter.decode_at(base,key,plan,id) == Some{word} : Maybe<&2,Word(Catalog.width(key))>} ->
    {Filter.encode_at(base,key,plan,word) == Some{id} : Maybe<&2,Digits.Number>})

# Guarantees: native counted encode and decode are exact inverses on every successful query at the configured radix.
# Why it matters: a returned board or digit sequence can be sent back through the public codec without changing it.
law codec_compiled_two_cap_native_inverse:
  for +quota: Nat
  for +extra: Nat
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  Inverse(1n+quota,key,Compile.plan_at(1n+quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start())))

# Guarantees: native mixed encode and decode are exact inverses after removing both two-cap families.
# Why it matters: the mixed format implements the same dense bijection at the machine digit level.
law codec_compiled_mixed_cap_native_inverse:
  for +quota: Nat
  for +extra: Nat
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  Inverse(1n+quota,key,Compile.plan_at(1n+quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start())))
