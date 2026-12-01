import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofPrefixConsistencyLaws.bend as Limits

# 249. Fixed-limit merge in the adaptive roof counter

# Guarantees: the adaptive middle branch uses the exact same report as the checked fixed-limit merge, with row correction invoked only on deferral.
# Why it matters: the fixed-limit receipt theorem applies to the actual merge fallback path in the public counter.
law codec_roof_adaptive_middle_report:
  for +lower: Nat
  for +upper: Nat
  for +prefix: +List<Bool>
  for +cap: Nat
  for +fuel: Nat
  for +inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  {Bound.query_exact(lower,upper,True{},False{},True{},Limits.key(cap),Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel) ==
    Bound.fallback(Bound.result(Merge.count_limited(Limits.key(cap),prefix,10n,2n,fuel)),
      _ => Bound.corrected_fixed(Bound.correction_quota(upper,lower),Limits.key(cap),Upper.masks(10n,prefix),cap,fuel)) : Upper.Receipt}
