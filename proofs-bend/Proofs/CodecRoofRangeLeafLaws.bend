import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRangeCorrectionLaws.bend as Model
import ./CodecRoofRangeModel.bend as Measure
import ./CodecRoofRowPartitionLaws.bend as Row

# 441. Canonical native range correction leaves

# Guarantees: at any forced-row mask and supported scan depth, an exact native range leaf has the row model's canonical count.
# Why it matters: full native range correction can obtain the exact counts required for each difference without trusting an external receipt.
law codec_roof_range_leaf_canonical:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for ~column: Nat
  for ~limit: Nat
  for ~ones: U32
  for ~zeros: U32
  for ~depth: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Range.Query,~Model.items,Measure.context(prefix,cap,fuel,column,limit),0n,ones,zeros),
    Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth))
