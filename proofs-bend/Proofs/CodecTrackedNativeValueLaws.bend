import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeTrackedLaws.bend as Tracked

# 410. Exact values of the native tracked count

# Guarantees: every valid typed live prefix that takes the tracked route returns digits with exactly the original catalog subtree's size.
# Why it matters: the wide and scalar tracked counters implement the same structural board language.
law codec_row_sweep_native_tracked_catalog_value:
  for +radix: Normal.Radix
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  Tracked.TrackedAt(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
    ~Normal.Radix,~Value.value,radix,rows,bottom,suffix,key,prefix,Native.reached(key,prefix))
