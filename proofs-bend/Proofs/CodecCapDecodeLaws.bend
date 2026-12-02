import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./CodecCapCompileLaws.bend as Compile
import ./CodecCapDifferenceLaws.bend as Family
import ./CodecCapMixedDifferenceLaws.bend as Mixed
import ./CodecCapStatsLaws.bend as Stats
import ./CodecDigitsLaws.bend as Values

# 417. Public decoding of the compiled two-cap formats

def expected(+n: Nat, table: Codec.Table<n>, id: Nat, allowed: Bool) -> Maybe<&2, Word(n)>:
  match allowed:
    case False{}: None{}
    case True{}: Codec.select(n, table, id)

def Decodes(+base: Nat, +key: Catalog.Key, format: Filter.Format, excluded: Nat,
  +table: Codec.Table<Catalog.width(key)>, +id: Digits.Number) -> Type:
  {Filter.decode_at(base,key,Compile.plan_at(base,key,format,excluded),id) ==
    expected(Catalog.width(key),table,Values.value(base,id),
      Bool.and(Digits.valid_through_at(base,11n,id),Nat.is_lt(Values.value(base,id),Codec.count(Catalog.width(key),table)))) :
    Maybe<&2, Word(Catalog.width(key))>}

# Guarantees: the actual two-cap decoder rejects malformed and out-of-range IDs and otherwise returns the board at the retained reference rank.
# Why it matters: the public guard, compiled interval, and filtered walk together implement dense decoding.
law codec_compiled_two_cap_decode_exact:
  for +quota: Nat
  for +extra: Nat
  for +id: Digits.Number
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  Decodes(1n+quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start()),
    Family.keep_table(Catalog.width(key),Family.at_prefix(0n,extra,WNil{})),id)

# Guarantees: the actual mixed decoder selects the dense retained reference word, with the same canonical and exact capacity guard.
# Why it matters: adding the split-hole exclusions preserves decoding at every ID.
law codec_compiled_mixed_cap_decode_exact:
  for +quota: Nat
  for +extra: Nat
  for +id: Digits.Number
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  Decodes(1n+quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start()),
    Mixed.kept_table(Catalog.width(key),Mixed.at(0n,extra,WNil{})),id)
