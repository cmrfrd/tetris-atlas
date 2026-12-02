import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecCapDifferenceLaws.bend as Family
import ./CodecCapMixedDifferenceLaws.bend as Mixed
import ./CodecCapStatsLaws.bend as Stats
import ./CodecDigitsLaws.bend as Values
import ./CodecPublicPlanLaws.bend as Structural
import ./CodecWideSelectLaws.bend as Wide

# 415. Certified capacities of the compiled two-cap formats

def plan_at(+base: Nat,+key: Catalog.Key,format: Filter.Format,+excluded: Nat) -> Filter.Codec<key>:
  +size = Structural.size_at(base,key)
  Filter.Filtered{Production.WidePlan{Structural.initial(key),size},Filter.subtract_count_at(base,size,excluded),format,excluded}

def Compiled(+base: Nat,+key: Catalog.Key,+format: Filter.Format,+excluded: Nat,+retained: Nat) -> Type:
  {Filter.compile_format_at(base,key,format,_ => excluded) == Some{plan_at(base,key,format,excluded)} : Maybe<&2,Filter.Codec<key>>}
    & Wide.Weight(base,11n,Filter.capacity(key,plan_at(base,key,format,excluded)),retained)

# Guarantees: the counted two-cap compiler stores the exact number of retained layouts for every applicable hole cap.
# Why it matters: the public guard and native walks can use the exact interval even when the hole cap varies.
law codec_compiled_two_cap_capacity:
  for +quota: Nat
  for +extra: Nat
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  -n = Catalog.width(key)
  Compiled(1n+quota,key,Filter.CountedFamily{},Filter.family_mass(Filter.family_start()),Codec.count(n,Family.keep_table(n,Family.at_prefix(0n,extra,WNil{}))))

# Guarantees: the compiled mixed two-cap format stores the exact retained capacity after excluding both disjoint families.
# Why it matters: capacity and the decoder's upper bound come from the same checked exclusion partition.
law codec_compiled_mixed_cap_capacity:
  for +quota: Nat
  for +extra: Nat
  for +radix: {1n+quota == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}
  -key = Stats.carrier_key(2n+extra)
  -n = Catalog.width(key)
  Compiled(1n+quota,key,Filter.MixedFamily{},Filter.mixed_mass(Filter.mixed_start()),Codec.count(n,Mixed.kept_table(n,Mixed.at(0n,extra,WNil{}))))

# Guarantees: the native bounds check on a certified filtered plan accepts exactly canonical IDs below its retained count.
# Why it matters: the public decoder's guard uses the compiled capacity of the counted format.
law codec_compiled_cap_guard_exact:
  for +quota: Nat
  for +key: Catalog.Key
  for +format: Filter.Format
  for +excluded: Nat
  for +count: Nat
  for +id: Digits.Number
  for compiled: Compiled(1n+quota,key,format,excluded,count)
  {Digits.contains_at(1n+quota,id,Filter.capacity(key,plan_at(1n+quota,key,format,excluded))) ==
    Bool.and(Digits.valid_through_at(1n+quota,11n,id),Nat.is_lt(Values.value(1n+quota,id),count)) : Bool}
