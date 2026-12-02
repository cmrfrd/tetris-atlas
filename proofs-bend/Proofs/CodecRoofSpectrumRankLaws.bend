import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofSpectrumCache.bend as Cache
import ../Tetris/CodecRoofSpectrumRank.bend as Cached
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofSpectrumCacheLaws.bend as Memo

# 428. Sparse roof ranking with an adaptive spectrum cache

# Guarantees: a ready plan may be retained through every skipped interval without changing the sparse ranking result.
# Why it matters: cached and ordinary ranking return the same digits, rejection and deferral outcomes.
law codec_roof_spectrum_rank_walk_exact:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +cap: Nat
  for +fuel: Nat
  for +cursor: Sweep.Cursor
  for +rev: +List<Bool>
  for +word: Word(n)
  for +cache: Maybe<&2,Spectrum.Plan>
  for +offset: Digits.Number
  for ready: Memo.Ready(cap,fuel,cache)
  {Cached.rank_at(~weight,base,n,cap,fuel,cursor,rev,word,cache,offset) ==
    Rank.rank_at(~Bound.exact_charged,~weight,base,n,Cache.key(cap),fuel,cursor,rev,word,offset) : Dense.Outcome<Digits.Number>}

# Guarantees: both encoders agree for every key, prefix length, fuel budget and word.
# Why it matters: applications can use the reusable spectrum without changing their ID format.
law codec_roof_spectrum_encode_exact:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +word: Word(n)
  {Cached.encode_at(~weight,base,n,key,prefix,fuel,word) ==
    Rank.encode_at(~Bound.exact_charged,~weight,base,n,key,prefix,fuel,word) : Dense.Outcome<Digits.Number>}
