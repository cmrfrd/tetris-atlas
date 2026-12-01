import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix

# 304. Canonical digits for the charged masked measure

# Guarantees: every exact output from the charged measure has normalized wide digits.
# Why it matters: the row-correction subtraction can use the exact masked result directly.
law codec_roof_charged_masked_measure_normal:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +depth: Nat
  for +cap: Nat
  for +fuel: Nat
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Bound.result(Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)))
