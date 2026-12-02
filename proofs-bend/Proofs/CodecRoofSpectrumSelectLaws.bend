import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofSelect.bend as Select
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofSpectrumCache.bend as Cache
import ../Tetris/CodecRoofSpectrumSelect.bend as Cached
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofSpectrumCacheLaws.bend as Memo

# 429. Sparse roof selection with an adaptive spectrum cache

# Guarantees: selection with any ready cached spectrum agrees with ordinary sparse selection through every branch.
# Why it matters: caching preserves the exact returned word, malformed or out-of-range rejection, and deferral.
law codec_roof_spectrum_select_walk_exact:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +cap: Nat
  for +fuel: Nat
  for +cursor: Sweep.Cursor
  for +rev: +List<Bool>
  for +cache: Maybe<&2,Spectrum.Plan>
  for +id: Digits.Number
  for ready: Memo.Ready(cap,fuel,cache)
  {Cached.select_at(~weight,base,n,cap,fuel,cursor,rev,cache,id) ==
    Select.select_at(~Bound.exact_charged,~weight,base,n,Cache.key(cap),fuel,cursor,rev,id) : Dense.Outcome<Word(n)>}

# Guarantees: both decoders agree for every key, prefix length, fuel budget and ID.
# Why it matters: cached encoding and decoding retain the same dense ID format.
law codec_roof_spectrum_decode_exact:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +id: Digits.Number
  {Cached.decode_at(~weight,base,n,key,prefix,fuel,id) ==
    Select.decode_at(~Bound.exact_charged,~weight,base,n,key,prefix,fuel,id) : Dense.Outcome<Word(n)>}
