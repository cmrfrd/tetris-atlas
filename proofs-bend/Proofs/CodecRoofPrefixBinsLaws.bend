import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofNativePrefix.bend as Prefix

# 247. Exact reference and native counts at every reserved prefix label

# Guarantees: the raw reference histogram gives the same count as the compiled packed geometry at every reserved label.
# Why it matters: the native spectrum and explicit physical layouts can be compared without assuming a geometry correspondence.
law codec_roof_prefix_reference_counts:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  Weighted.ReferenceCounts(~prefix,~cap)

# Guarantees: each bin in a completed prefix spectrum carries its exact count under the digit addition equation.
# Why it matters: a closed scheduler run has the expected count for each hole and parity label.
law codec_roof_prefix_packed_counts:
  for ~mass: Digits.Number -> Nat
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~prefix: +List<Bool>
  for ~depth: Nat
  for ~allowance: Nat
  for ~cap: Nat
  for ~fuel: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Weighted.PackedCounts(~mass,~prefix,~cap,~Prefix.spectrum(prefix,depth,allowance,cap,fuel))
