import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

# 305. Routing the charged row correction

def prepared(+quota: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat) -> Upper.Receipt:
  Bound.corrected_fixed_with(~Bound.charged_leaf,quota,Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel)

# Guarantees: the charged public guard preserves the exact prepared receipt contract for every fitting prefix at the supplied quota.
# Why it matters: the guarded algorithm can use the correction proof without expanding the native radix to compare the guard branches.
law codec_roof_charged_prefix_guard_sound:
  for +quota: Nat
  for +count: Nat
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for known: Correction.Sound(1n+quota,count,prepared(quota,prefix,cap,fuel))
  Correction.Sound(1n+quota,count,Bound.corrected_charged_at(quota,Relaxed.full_height(cap),prefix,fuel))

# Guarantees: the guarded path rejects overlength prefixes before executing row correction.
# Why it matters: callers can distinguish an unsupported query from a deferred count.
law codec_roof_charged_prefix_guard_rejects:
  for +quota: Nat
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for outside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == False{} : Bool}
  {Bound.corrected_charged_at(quota,Relaxed.full_height(cap),prefix,fuel) == Upper.Unsupported{} : Upper.Receipt}
