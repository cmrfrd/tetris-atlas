import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as DigitsValue
import ./CodecRoofBandFoldDigitsLaws.bend as Normal
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofMissingOptionsLaws.bend as Dispatch
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row

# 262. Value of production masked roof leaves

def plan_mass(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan) -> Nat:
  Receipt.population(model,cap,Rep.border(plan),Receipt.schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan)))

def measure(~prefix: +List<Bool>,~ones: U32,~zeros: U32,~cap: Nat,~depth: Nat,~fuel: Nat) -> Merge.Report:
  Bound.measure(Relaxed.full_height(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)

def Value(~value: Digits.Number -> Nat,+expected: Nat,receipt: Upper.Receipt) -> Data:
  match receipt:
    case Upper.Exact{digits}: {value(digits) == expected : Nat}
    case _: Unit

# Guarantees: every exact masked scan result has the physical weighted count under the digit equations, including zero for an empty column.
# Why it matters: the physical model now covers both paths through the native option guard.
law codec_roof_masked_scan_value:
  for ~value: Digits.Number -> Nat
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {value(Digits.add(a,b)) == Nat.add(value(a),value(b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {value(Weights.native_add(0n,a,b)) == Nat.add(value(a),value(b)) : Nat}
  for ~scale: Scatter.Scaled(~value,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~value)
  for ~combine: Sum.Combine(~value)
  for ~zero: {value(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {value(Digits.single(1n)) == 1n : Nat}
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for allowed: Bool
  for +known: {Receipt.allows(prefix,ones,zeros) == allowed : Bool}
  Value(~value,plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile()),
    Bound.result(measure(~prefix,~ones,~zeros,~cap,~depth,~fuel)))

# Guarantees: exact normalized digits for the compiled masked reference are canonical for row correction.
# Why it matters: the digit budget now follows from the prepared lower model and the actual forced-row schedule.
law codec_roof_masked_receipt_canonical:
  for ~prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +cap: Nat
  for +plan: Frontier.Plan
  for +count: Nat
  for +receipt: Upper.Receipt
  for measured: {count == plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,plan) : Nat}
  for exact: Value(~DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),count,receipt)
  for normal: Normal.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),receipt)
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,receipt)

# Guarantees: under the digit arithmetic and normalization premises, every exact production masked scan receipt is canonical for the prepared count.
# Why it matters: native scan exactness and the digit budget now compose at the actual report, including the option guard's zero branch.
law codec_roof_masked_scan_canonical:
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.add(a,b)) == Nat.add(DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),a),DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Weights.native_add(0n,a,b)) == Nat.add(DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),a),DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),b)) : Nat}
  for ~scale: Scatter.Scaled(~DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())))
  for ~combine: Sum.Combine(~DigitsValue.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())))
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for allowed: Bool
  for known: {Receipt.allows(prefix,ones,zeros) == allowed : Bool}
  for +count: Nat
  for +measured: {count == plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile()) : Nat}
  for normal: Normal.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(measure(~prefix,~ones,~zeros,~cap,~depth,~fuel)))
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,Bound.result(measure(~prefix,~ones,~zeros,~cap,~depth,~fuel)))

# Guarantees: the fixed native row correction returns canonical counts of the seven-mixed-row population using checked native arithmetic.
# Why it matters: checked normalization of the actual masked measure supplies the leaf invariant at every configured correction depth.
law codec_roof_native_corrected_canonical:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0),
    Bound.corrected_fixed(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),
      Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel))

def CorrectionRoute(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat) -> Data:
  Either<&2,&2,{Dispatch.medium(prefix) == False{} : Bool},
    Sigma<&2,&2,{Dispatch.medium(prefix) == True{} : Bool},_ => {Dispatch.merged(prefix,cap,fuel) == Upper.Deferred{} : Upper.Receipt}>>

# Guarantees: either public correction route returns the canonical weighted mixed-row count whenever the receipt is exact.
# Why it matters: the large option path and merge fallback both inherit the complete native correction proof.
law codec_roof_native_adaptive_correction_canonical:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for ready: {Dispatch.allowed(prefix) == True{} : Bool}
  for big: {Dispatch.small(prefix,fuel) == False{} : Bool}
  for route: CorrectionRoute(prefix,cap,fuel)
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0),
    Bound.exact(Dispatch.key(cap),prefix,fuel))
