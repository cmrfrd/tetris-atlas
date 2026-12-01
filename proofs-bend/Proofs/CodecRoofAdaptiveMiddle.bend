import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAdaptiveMiddleLaws.bend as Laws
import ./CodecRoofPrefixConsistency.bend as LimitsProof
import ./CodecRoofPrefixConsistencyLaws.bend as Limits

def allowed(b: Bool,inside: {b == True{} : Bool}) -> {Bool.and(b,True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: inside

def Laws.codec_roof_adaptive_middle_report(lower,upper,prefix,cap,fuel,inside):
  +key = Limits.key(cap)
  +fixed = Upper.masks(10n,prefix)
  +supported = Merge.supported(key,prefix,10n,2n,fuel,True{})
  +actual = Merge.count_limited(key,prefix,10n,2n,fuel)
  Equal.cong(Merge.Report,Upper.Receipt,
    report => Bound.fallback(Bound.result(report),_ => Bound.corrected_fixed(Bound.correction_quota(upper,lower),key,fixed,cap,fuel)),
    supported,actual,
    Equal.cong(Bool,Merge.Report,valid => Merge.supported(key,prefix,10n,2n,fuel,valid),
      True{},Limits.admissible(prefix,10n,2n),
      Equal.sym(Bool,Limits.admissible(prefix,10n,2n),True{},allowed(Nat.is_le(List.length(&2,Bool,prefix),200n),inside))))
