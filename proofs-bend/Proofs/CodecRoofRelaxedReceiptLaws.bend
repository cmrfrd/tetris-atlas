import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/Game.bend as Game
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofWeightedPolynomialLaws.bend as Native
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRelaxedBinsLaws.bend as Bins
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofPrefixConsistencyLaws.bend as Limits
import ./CodecRoofRepresentativeLaws.bend as Rep

# 261. Weighted physical totals through the native relaxed join

def schedule(+fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,plans: +List<+List<Game.Shape>>) -> +List<Upper.Stage>:
  Upper.stages(Bound.columns(fixed,ones,zeros),plans)

def spectrum_with(~scan: Merge.StageScan(),+fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan) -> Merge.Spectrum:
  Merge.begin(~scan,~Merge.relaxed_key,Bound.columns(fixed,ones,zeros),
    Merge.layout_limited(depth,allowance),cap,fuel,plan)

def spectrum(+fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan) -> Merge.Spectrum:
  Merge.begin(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),~Merge.relaxed_key,Bound.columns(fixed,ones,zeros),
    Merge.layout_limited(depth,allowance),cap,fuel,plan)

def population(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>) -> Nat:
  Relaxed.mass(Relaxed.from_stages(Relaxed.Query{model,cap,border},stages))

def plan_mass(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan) -> Nat:
  population(model,cap,Rep.border(plan),schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan)))

def Total(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+cap: Nat,+expected: Nat,spectrum: Merge.Spectrum) -> Data:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{terms,_,_}: {Budget.total(~mass,model,120n,cap,2n,terms) == expected : Nat}

# Guarantees: the actual completed masked spectrum has the same weighted value as the physical upper and lower reference population.
# Why it matters: the sparse native join can consume its own emitted terms and still count the specified physical completions.
law codec_roof_native_masked_weighted_total:
  for ~mass: Digits.Number -> Nat
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~fixed: +List<Count.Fixed>
  for ~ones: U32
  for ~zeros: U32
  for ~plans: +List<+List<Game.Shape>>
  for ~border: Frontier.Border
  for ~cap: Nat
  for ~depth: Nat
  for ~allowance: Nat
  for ~fuel: Nat
  for ~ready: Bins.Certified(border,schedule(fixed,ones,zeros,plans))
  for ~width: {Nat.is_le(List.length(&2,Count.Fixed,fixed),10n) == True{} : Bool}
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for ~zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {mass(Digits.single(1n)) == 1n : Nat}
  for +model: Polynomial.Polynomial
  Total(~mass,model,cap,population(model,cap,border,schedule(fixed,ones,zeros,plans)),
    spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border}))

def prepared_report_with(~scan: Merge.StageScan(),+prefix: +List<Bool>,+ones: U32,+zeros: U32,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan) -> Merge.Report:
  +fixed = Upper.masks(10n,prefix)
  Merge.join_count(spectrum_with(~scan,fixed,ones,zeros,depth,allowance,cap,fuel,plan),Native.prepared(12n,10n,cap,fixed),fuel)

def prepared_report(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+depth: Nat,+allowance: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan) -> Merge.Report:
  +fixed = Upper.masks(10n,prefix)
  Merge.join_count(spectrum(fixed,ones,zeros,depth,allowance,cap,fuel,plan),Native.prepared(12n,10n,cap,fixed),fuel)

# Guarantees: the native relaxed join on the prepared lower cache returns the exact physical count, or defers with the scheduler counters.
# Why it matters: the arithmetic equations and the compiler geometry suffice to connect every completed join receipt to physical layouts.
law codec_roof_native_masked_join_receipt:
  for ~mass: Digits.Number -> Nat
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~plans: +List<+List<Game.Shape>>
  for ~border: Frontier.Border
  for ~cap: Nat
  for ~depth: Nat
  for ~allowance: Nat
  for ~fuel: Nat
  for ~ready: Bins.Certified(border,schedule(Upper.masks(10n,prefix),ones,zeros,plans))
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for ~zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {mass(Digits.single(1n)) == 1n : Nat}
  Budget.Counted(~mass,population(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,border,
      schedule(Upper.masks(10n,prefix),ones,zeros,plans)),fuel,
    spectrum(Upper.masks(10n,prefix),ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border}),
    prepared_report(prefix,ones,zeros,depth,allowance,cap,fuel,Frontier.Plan{plans,border}))

def allows(+prefix: +List<Bool>,+ones: U32,+zeros: U32) -> Bool:
  List.all(&2,+List<Upper.Byte>,Upper.nonempty,Bound.columns(Upper.masks(10n,prefix),ones,zeros))

# Guarantees: when all columns have options, the production masked scan has the prepared join's physical count or cutoff and counters.
# Why it matters: the exact receipt uses the production compiler and cache builder at the guarded scan entry point.
law codec_roof_native_masked_measure_receipt:
  for ~mass: Digits.Number -> Nat
  for ~add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~merge_add: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Weights.native_add(0n,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for ~zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {mass(Digits.single(1n)) == 1n : Nat}
  for +legal: {allows(prefix,ones,zeros) == True{} : Bool}
  Budget.Counted(~mass,population(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,
      Rep.border(Frontier.compile()),schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(Frontier.compile()))),fuel,
    spectrum(Upper.masks(10n,prefix),ones,zeros,depth,2097152n,cap,fuel,Frontier.compile()),
    Bound.measure(Limits.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel))
