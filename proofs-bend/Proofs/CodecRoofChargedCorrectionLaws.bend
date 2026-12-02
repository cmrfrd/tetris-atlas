import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofRowPartitionLaws.bend as Row

# 420. Exact charged roof row correction

# Guarantees: every exact charged mask measurement has the canonical digits of the physical count.
# Why it matters: the faster scan can supply every leaf of the existing exact row correction.
law codec_roof_charged_mask_canonical:
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +count: Nat
  for +proof: {count == Receipt.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),
    prefix,ones,zeros,cap,Frontier.compile()) : Nat}
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,
    Bound.result(Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)))

# Guarantees: every exact result from the configured charged counter counts the same seven-mixed-row model as plain correction.
# Why it matters: grouped scans and the corrected physical count can share one codec exclusion and one definition of ID order.
law codec_roof_charged_corrected_canonical:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0),
    Bound.corrected_charged_at(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),Relaxed.full_height(cap),prefix,fuel))
