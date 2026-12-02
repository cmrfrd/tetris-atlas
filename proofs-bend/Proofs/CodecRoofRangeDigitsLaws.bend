import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofRangeModel.bend as Measure

# 438. Normalized native digits from a range leaf

# Guarantees: the charged range measurement preserves normalized digits at the actual codec radix, including the empty-option route.
# Why it matters: numeric correspondence and the board-count bound can promote a completed range receipt to a canonical leaf count.
law codec_roof_range_measure_normal:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +column: Nat
  for +limit: Nat
  for +cap: Nat
  for +depth: Nat
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth))
