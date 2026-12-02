import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitPower.bend as PowerProof
import ./CodecDigitPowerLaws.bend as Power
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofChargeReferenceLaws.bend as Ref
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofChargedCorrection.bend as Charged
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofMaskedCanonical.bend as Canonical
import ./CodecRoofRangeCeiling.bend as CeilingProof
import ./CodecRoofRangeCeilingLaws.bend as Ceiling
import ./CodecRoofRangeCorrection.bend as CorrectionProof
import ./CodecRoofRangeCorrectionLaws.bend as Model
import ./CodecRoofRangeDigits.bend as DigitsProof
import ./CodecRoofRangeDigitsLaws.bend as Normal
import ./CodecRoofRangeEmpty.bend as EmptyProof
import ./CodecRoofRangeEmptyLaws.bend as Empty
import ./CodecRoofRangeLeafLaws.bend as Laws
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRangeMeasure.bend as MeasureProof
import ./CodecRoofRangeMeasureLaws.bend as Value
import ./CodecRoofRangeModel.bend as Measure
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentativeLaws.bend as RowPlan
import ./CodecRoofRowPartitionLaws.bend as Row

def zero_value(~mass: Digits.Number -> Nat,+value: Nat,+receipt: Upper.Receipt,
  result: {receipt == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt} & {value == 0n : Nat},
  exact: {mass(Digits.NumberZero{}) == 0n : Nat}) -> Budget.ResultValue(~mass,value,receipt):
  (zero,empty) = result
  %Equal.sym(Nat,value,0n,empty) : Budget.ResultValue(~mass,_,receipt)
  %Equal.sym(Upper.Receipt,receipt,Upper.Exact{Digits.NumberZero{}},zero) : Budget.ResultValue(~mass,0n,_)
  exact

def measure_value(~mass: Digits.Number -> Nat,~scale: Ref.ExactScale(~mass),
  ~add: Scatter.Additive(~mass,~Digits.add),~merge: Scatter.Additive(~mass,~Weights.native_add(0n)),
  ~deposit: Sum.Deposit(~mass),~combine: Sum.Combine(~mass),
  ~zero: {mass(Digits.NumberZero{}) == 0n : Nat},~one: {mass(Digits.single(1n)) == 1n : Nat},
  ~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,~column: Nat,~limit: Nat,~ones: U32,~zeros: U32,~depth: Nat,
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool},allowed: Bool,
  known: {Masks.available(Measure.options(prefix,ones,zeros,column,limit)) == allowed : Bool}) ->
  Budget.ResultValue(~mass,
    Measure.physical(prefix,cap,Measure.options(prefix,ones,zeros,column,limit)),
    Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth)):
  match allowed:
    case True{}:
      Value.codec_roof_range_measure_value(~mass,~scale,~add,~merge,~deposit,~combine,~zero,~one,~prefix,~ones,~zeros,~column,~limit,~cap,~depth,~fuel,~scope,known)
    case False{}:
      +actual = Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth)
      +population = Measure.physical(prefix,cap,Measure.options(prefix,ones,zeros,column,limit))
      zero_value(~mass,population,actual,
        Empty.codec_roof_range_empty(prefix,ones,zeros,column,limit,cap,depth,fuel,known),zero)

def aligned(+fixed: +List<Count.Fixed>,+cap: Nat,+fuel: Nat,+column: Nat,+limit: Nat,+ones: U32,+zeros: U32,plan: Frontier.Plan) ->
  {Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,RowPlan.border(plan)},
      Upper.stages(Range.narrow(column,limit,Bound.columns(fixed,ones,zeros)),RowPlan.checks(plan)))) ==
    Row.count(0n,ones,zeros,Model.items_with(Range.Query{Bound.RowQuery{Relaxed.full_height(cap),fixed,cap,fuel},column,limit},plan)) : Nat}:
  Frontier.Plan{shapes,border} = plan
  Masks.codec_roof_range_forced_mass(fixed,shapes,
    Relaxed.Query{Assembly.assembled_model(12n,10n,fixed),cap,border},column,limit,ones,zeros)

def zero_at(base: Nat) -> {Values.value(base,Digits.NumberZero{}) == 0n : Nat}:
  {==}

def one_at(base: Nat) -> {Values.value(base,Digits.single(1n)) == 1n : Nat}:
  {==}

def configured_value(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,~column: Nat,~limit: Nat,~ones: U32,~zeros: U32,~depth: Nat,
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool},enabled: Bool,
  known: {Masks.available(Measure.options(prefix,ones,zeros,column,limit)) == enabled : Bool}) ->
  Budget.ResultValue(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),
    Measure.physical(prefix,cap,Measure.options(prefix,ones,zeros,column,limit)),
    Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth)):
  measure_value(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),
    ~Charged.scale(),~(a => b => Canonical.native_sum()(a,b)),~(a => b => Canonical.native_merge_sum()(a,b)),
    ~Canonical.configured_deposit(),~Canonical.configured_combine(),
    ~zero_at(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~one_at(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~prefix,~cap,~fuel,~column,~limit,~ones,~zeros,~depth,~scope,
    enabled,known)

def pack_within(+count: Nat,within: {Nat.is_le(count,Nat.pow(2n,291n)) == True{} : Bool}) ->
  Canonical.Pack(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~count):
  number => room => ok => exact =>
    Power.codec_roof_native_leaf_digits_fit(room,number,count,ok,exact,within)

def format(+base: Nat,+count: Nat,+receipt: Upper.Receipt,
  exact: Budget.ResultValue(~Values.value(base),count,receipt),normal: Fold.Output(base,receipt),
  pack: Canonical.Pack(~base,~count)) -> Correction.Sound(base,count,receipt):
  match receipt:
    case Upper.Exact{+number}:
      (room,ready) = normal
      pack(number,room,ready,exact)
    case Upper.Deferred{}: Unit{}
    case Upper.Unsupported{}: Unit{}

def native_sound(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,~column: Nat,~limit: Nat,~ones: U32,~zeros: U32,~depth: Nat,
  ~scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Measure.physical(prefix,cap,Measure.options(prefix,ones,zeros,column,limit)),
    Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth)):
  +query = Measure.context(prefix,cap,fuel,column,limit)
  +actual = Range.measure(query,Bound.Restriction{ones,zeros},depth)
  +physical = Measure.physical(prefix,cap,Measure.options(prefix,ones,zeros,column,limit))
  format(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),physical,actual,configured_value(~prefix,~cap,~fuel,~column,~limit,~ones,~zeros,~depth,~scope,
    Masks.available(Measure.options(prefix,ones,zeros,column,limit)),{==}),
    Normal.codec_roof_range_measure_normal(prefix,ones,zeros,column,limit,cap,depth,fuel,scope),
    pack_within(physical,Ceiling.codec_roof_range_population_bounded(~prefix,ones,zeros,column,limit,cap)))

def leaf_count(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+column: Nat,+limit: Nat,+ones: U32,+zeros: U32) ->
  {Measure.physical(prefix,cap,Measure.options(prefix,ones,zeros,column,limit)) ==
    Row.model(~Range.Query,~Model.items,Measure.context(prefix,cap,fuel,column,limit),0n,ones,zeros) : Nat}:
  aligned(Upper.masks(10n,prefix),cap,fuel,column,limit,ones,zeros,Frontier.compile())

def Laws.codec_roof_range_leaf_canonical(prefix,cap,fuel,column,limit,ones,zeros,depth,scope):
  %leaf_count(prefix,cap,fuel,column,limit,ones,zeros) :
    Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_,
      Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth))
  native_sound(~prefix,~cap,~fuel,~column,~limit,~ones,~zeros,~depth,~scope)
