import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRangePhysicalLaws.bend as Physical
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

# 450. Canonical physical board counts from native range receipts

# Guarantees: a completed guarded native upper-range count equals the number of qualifying physical boards at the requested prefix.
# Why it matters: only the efficient native scan needs to run when ranking. The proof supplies its exact physical interpretation.
law codec_roof_range_physical_receipt:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for ~column: Nat
  for ~limit: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for selected: {Nat.is_lt(column,10n) == True{} : Bool}
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Physical.physical(prefix,cap,column,limit),
    Range.count_config(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
      Bound.charged_config(Relaxed.full_height(cap),Bool.and(Nat.is_le(List.length(&2,Bool,prefix),200n),Nat.is_lt(column,10n))),
      prefix,column,limit,fuel))
