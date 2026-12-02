import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofByteOrderLaws.bend as Byte
import ./CodecRoofCorrectionLaws.bend as Receipt
import ./CodecRoofRangeWordMassLaws.bend as Mass
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

# 455. Canonical skipped mass from the guarded native roof-range counter

# Guarantees: at a fitting full-height column boundary, every completed native upper-byte count gives the exact excluded mass skipped by the reference rank walk.
# Why it matters: the encoder can replace eight binary skip decisions with one grouped native count and deduct exactly the same IDs.
law codec_roof_range_rank_receipt:
  for ~left: Nat
  for ~route: Words.Route
  for ~cap: Nat
  for ~column: Nat
  for ~bound: Word(8n)
  for ~fuel: Nat
  for at: {Words.full_size(route,8n+left) == 200n : Nat}
  for aligned: {Nat.mul(column,20n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}
  for inside: {Nat.is_le(List.length(&2,Bool,Interval.forward(route,[])),200n) == True{} : Bool}
  for selected: {Nat.is_lt(column,10n) == True{} : Bool}
  Receipt.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Mass.skipped(left,route,cap,bound),
    Range.count_config(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
      Bound.charged_config(Relaxed.full_height(cap),
        Bool.and(Nat.is_le(List.length(&2,Bool,Interval.forward(route,[])),200n),Nat.is_lt(column,10n))),
      Interval.forward(route,[]),column,Byte.value(8n,bound),fuel))
