import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights

# 423. Fused roof coefficient scaling and shifting

# Guarantees: one scaled shift produces the same coefficient list as scaling every bin then shifting and capping the list.
# Why it matters: discarded bins need no multiplication and kept bins require only one traversal.
law codec_roof_scaled_shift_exact:
  for +ways: Nat
  for bins: +List<Weights.Bin>
  for +extra: Nat
  for +odd: Bool
  for +cap: Nat
  {Weights.shift(Weights.scale_list(~Digits.scale_weight,ways,bins),extra,odd,cap) ==
    Weights.shift_scaled(ways,bins,extra,odd,cap) : +List<Weights.Bin>}

# Guarantees: fused emission produces exactly the same metered target as separate scaling and emission.
# Why it matters: the faster charged scan preserves the coefficients, fuel and capacity cutoffs on both native targets.
law codec_roof_fused_emit_exact:
  for +ways: Nat
  for target: Merge.Target
  for +step: Merge.ScanStep
  for +key: Merge.Key
  for +bins: +List<Weights.Bin>
  for +holes: Nat
  for +odd: Bool
  for +remaining: Nat
  {Merge.emit(~Weights.add,target,step,key,Weights.scale_bins(~Digits.scale_weight,ways,bins),holes,odd,remaining) ==
    Merge.emit_scaled(ways,target,step,key,bins,holes,odd,remaining) : Merge.Metered}
