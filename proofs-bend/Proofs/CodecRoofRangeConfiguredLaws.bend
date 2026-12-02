import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRangeCorrectionLaws.bend as Reference
import ./CodecRoofRangeModel.bend as Model
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 443. Exact receipts from the full range counter

# Guarantees: after the public guards, the configured range counter returns the canonical seven-mixed-row count whenever it is exact.
# Why it matters: the counter can supply an exact range for dense rank once the range population is identified with the skipped prefixes.
law codec_roof_range_configured_count:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for ~column: Nat
  for ~limit: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for selected: {Nat.is_lt(column,10n) == True{} : Bool}
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Range.Query,~Reference.items,Model.context(prefix,cap,fuel,column,limit),7n,0,0),Range.count_config(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
      Bound.charged_config(Relaxed.full_height(cap),Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Nat.is_lt(column,10n))),
      prefix,column,limit,fuel))
