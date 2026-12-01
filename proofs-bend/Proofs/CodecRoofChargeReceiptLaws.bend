import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofChargeReferenceLaws.bend as Ref
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofRepresentativeLaws.bend as Rep

# 301. Native counted-charge join with lower rows

def Add(~mass: Digits.Number -> Nat,~add: Digits.Number -> Digits.Number -> Digits.Number) -> Type:
  @+a: Digits.Number -> @+b: Digits.Number -> {mass(add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}

# Guarantees: a masked charged scan with nonempty column options returns the
# physical population after the lower join, or defers with its work counters.
# Why it matters: the optimized counter can supply the exact value of a
# row-correction leaf using its own emitted spectrum and actual digit operations.
law codec_roof_charged_masked_measure:
  for ~mass: Digits.Number -> Nat
  for ~scale: Ref.ExactScale(~mass)
  for ~add: Add(~mass,~Digits.add)
  for ~merge: Add(~mass,~Weights.native_add(0n))
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for ~zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {mass(Digits.single(1n)) == 1n : Nat}
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +legal: {Receipt.allows(prefix,ones,zeros) == True{} : Bool}
  Budget.Counted(~mass,
    Receipt.population(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,
      Rep.border(Frontier.compile()),Receipt.schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(Frontier.compile()))),fuel,
    Receipt.spectrum_with(~Merge.scan_charged,Upper.masks(10n,prefix),ones,zeros,depth,2097152n,cap,fuel,Frontier.compile()),
    Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel))

# Guarantees: every exact charged measure matches the physical masked count, including zero with an empty option column.
# Why it matters: the complete guarded route provides exact leaf values for row correction.
law codec_roof_charged_masked_measure_value:
  for ~mass: Digits.Number -> Nat
  for ~scale: Ref.ExactScale(~mass)
  for ~add: Add(~mass,~Digits.add)
  for ~merge: Add(~mass,~Weights.native_add(0n))
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for ~zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {mass(Digits.single(1n)) == 1n : Nat}
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for allowed: Bool
  for +known: {Receipt.allows(prefix,ones,zeros) == allowed : Bool}
  Budget.ResultValue(~mass,
    Receipt.population(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,
      Rep.border(Frontier.compile()),Receipt.schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(Frontier.compile()))),
    Bound.result(Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)))
