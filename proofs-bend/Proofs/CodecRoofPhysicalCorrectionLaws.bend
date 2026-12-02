import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofCorrectionPopulationLaws.bend as Population
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

# 430. Canonical physical counts from charged roof correction

# Guarantees: every exact result of the configured charged correction has the canonical weight of the physical excluded boards.
# Why it matters: the native result uses the same prefix and board count as retained rank and select.
law codec_roof_charged_physical_receipt:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Population.physical_count(prefix,cap),
    Bound.corrected_charged_at(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),Relaxed.full_height(cap),prefix,fuel))
