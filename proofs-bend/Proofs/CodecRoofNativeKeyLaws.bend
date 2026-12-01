import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofNativePrefix.bend as Prefix

# 174. Concrete geometry in the native upper spectrum

def spectrum(+prefix: +List<Bool>,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat) -> Merge.Spectrum:
  Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.key),~Merge.key,Upper.columns(Upper.masks(10n,prefix)),
    Merge.layout_limited(depth,allowance),cap,fuel,Frontier.compile())

# Guarantees: the actual compiled merge geometry returns the direct backward count at every reserved label when the scan completes.
# Why it matters: the native per-label result can be compared with the reference query at the production seed.
law codec_roof_native_key_exact:
  for ~mass: Digits.Number -> Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +prefix: +List<Bool>
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  for +fuel: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  for +capped: {Nat.is_le(holes,cap) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for unit: {mass(Digits.single(1n)) == 1n : Nat}
  Sparse.BinMass(~mass,holes,odd,Prefix.count(prefix,cap,holes,odd,Frontier.compile()),spectrum(prefix,depth,allowance,cap,fuel))
