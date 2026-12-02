import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofSpectrumCache.bend as Cache
import ../Tetris/CodecRoofUpper.bend as Upper

# 427. Exact receipts from the adaptive spectrum cache

def Ready(+cap: Nat,+fuel: Nat,cache: Maybe<&2,Spectrum.Plan>) -> Data:
  match cache:
    case None{}: Unit
    case Some{plan}:
      Sigma<&2,&2,+List<Count.Fixed>,source => {plan == Spectrum.prepare_fixed(Cache.key(cap),cap,fuel,source) : Spectrum.Plan}>

def Checked(+cap: Nat,+fuel: Nat,result: Cache.Lookup,expected: Upper.Receipt) -> Data:
  Cache.Looked{cache,receipt} = result
  Sigma<&2,&2,Ready(cap,fuel,cache),_ => {receipt == expected : Upper.Receipt}>

# Guarantees: the cached row-correction step preserves the scope of its one saved plan and returns the native corrected receipt.
# Why it matters: a cache miss, replacement or hit leaves the count and its cutoff behavior unchanged.
law codec_roof_spectrum_cache_corrected_exact:
  for +cache: Maybe<&2,Spectrum.Plan>
  for +base: Nat
  for +cap: Nat
  for +fuel: Nat
  for +fixed: +List<Count.Fixed>
  for ready: Ready(cap,fuel,cache)
  Checked(cap,fuel,Cache.corrected(cache,base,cap,fuel,fixed),
    Bound.correct_rows(~Bound.RowQuery,~Bound.charged_leaf,Bound.RowQuery{Cache.key(cap),fixed,cap,fuel},base,7n,
      Bound.known_rows(fixed,0,0),0,0,0n))

# Guarantees: the adaptive prefix API returns the same complete receipt as the existing charged counter and preserves cache readiness.
# Why it matters: cached correction and native direct or intermediate counting share one rank and select format.
law codec_roof_spectrum_cache_count_exact:
  for +share: Bool
  for +cache: Maybe<&2,Spectrum.Plan>
  for +lower: Nat
  for +upper: Nat
  for +cap: Nat
  for +fuel: Nat
  for +prefix: +List<Bool>
  for ready: Ready(cap,fuel,cache)
  Checked(cap,fuel,Cache.count_at(share,cache,lower,upper,cap,fuel,prefix),
    Bound.exact_domain_with(~Bound.charged_leaf,lower,upper,Cache.key(cap),prefix,fuel,Nat.is_le(List.length(&2,Bool,prefix),200n)))

# Guarantees: the sparse walks share one exact receipt check for reversed prefixes and structurally empty intervals.
# Why it matters: rank and select can thread the cache through the same count API.
law codec_roof_spectrum_cache_query_exact:
  for +empty: Bool
  for +share: Bool
  for +cache: Maybe<&2,Spectrum.Plan>
  for +cap: Nat
  for +fuel: Nat
  for +rev: +List<Bool>
  for ready: Ready(cap,fuel,cache)
  Checked(cap,fuel,Cache.demand(empty,share,cache,cap,fuel,rev),
    Dense.query(~Bound.exact_charged,Cache.key(cap),rev,fuel,empty))
