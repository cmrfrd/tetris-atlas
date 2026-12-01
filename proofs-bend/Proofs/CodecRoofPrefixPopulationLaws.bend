import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofPrefixConsistencyLaws.bend as Limits

# 248. Physical board counts in the fixed-limit merge receipt

def Receipt(~mass: Digits.Number -> Nat,+prefix: +List<Bool>,+depth: Nat,+bins: Nat,+cap: Nat,+fuel: Nat) -> Type:
  Weighted.Receipt(~mass,List.length(&2,Population.FullGrid(12n,10n),Population.population(prefix,12n,cap)),fuel,
    Prefix.spectrum(prefix,depth,Limits.allowance(depth,bins),cap,fuel),
    Merge.count_limited(Limits.key(cap),prefix,depth,bins,fuel))

# Guarantees: with digit arithmetic interpreted exactly, a completed fixed-limit merge reports the size of the physical roof population. A cutoff remains deferred with its work and peak counters.
# Why it matters: both band calculations are tied to the board model, with the production arithmetic as the only interpretation premise.
law codec_roof_prefix_population_receipt:
  for ~mass: Digits.Number -> Nat
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for +prefix: +List<Bool>
  for +depth: Nat
  for +bins: Nat
  for +cap: Nat
  for +fuel: Nat
  for +allowed: {Limits.admissible(prefix,depth,bins) == True{} : Bool}
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Receipt(~mass,prefix,depth,bins,cap,fuel)

# Guarantees: the same receipt holds at the production radix using the checked guarded deposit, fused product, and seed values.
# Why it matters: only addition and scaling through the fixed native wrappers still require equations.
law codec_roof_prefix_population_digit_receipt:
  for ~add: @+a: Digits.Number -> @+b: Digits.Number ->
    {Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.add(a,b)) == Nat.add(Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),a),Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number ->
    {Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Weights.native_add(0n,a,b)) == Nat.add(Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),a),Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),b)) : Nat}
  for ~scale: Scatter.Scaled(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),~Digits.scale_weight)
  for +prefix: +List<Bool>
  for +depth: Nat
  for +bins: Nat
  for +cap: Nat
  for +fuel: Nat
  for +allowed: {Limits.admissible(prefix,depth,bins) == True{} : Bool}
  Receipt(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),prefix,depth,bins,cap,fuel)
