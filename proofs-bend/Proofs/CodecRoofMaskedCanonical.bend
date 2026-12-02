import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofBandFoldDigitsLaws.bend as Normal
import ./CodecRoofBandDigitsLaws.bend as Native
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRelaxedCeiling.bend as CeilingProof
import ./CodecRoofRelaxedCeilingLaws.bend as Ceiling
import ./CodecRoofWeightedPolynomialLaws.bend as Layout
import ./CodecWideSelectLaws.bend as Wide
import ./CodecRoofBandCount.bend as BandCountProof
import ./CodecRoofBandCountLaws.bend as Counts
import ./CodecRoofFactorBounds.bend as FactorProof
import ./CodecRoofFactorBoundsLaws.bend as Factors
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofPreparedMasks.bend as PreparedProof
import ./CodecRoofPreparedMasksLaws.bend as Prepared
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row

def model_with_slots(+rows: Nat,+width: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,
  same: {1n+Layout.area(rows,width) == slots : Nat}) ->
  {Assembly.assembled_model(rows,width,fixed) ==
    Assembly.sizes(Assembly.assemble(rows,width,slots,fixed,Assembly.Seed{})) : Polynomial.Polynomial}:
  Equal.cong(Nat,Polynomial.Polynomial,n => Assembly.sizes(Assembly.assemble(rows,width,n,fixed,Assembly.Seed{})),
    1n+Layout.area(rows,width),slots,same)

def full_model(+fixed: +List<Count.Fixed>) ->
  {Assembly.assembled_model(12n,10n,fixed) ==
    Assembly.sizes(Assembly.assemble(12n,10n,121n,fixed,Assembly.Seed{})) : Polynomial.Polynomial}:
  model_with_slots(12n,10n,121n,fixed,{==})

def plan_is_raw(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan) ->
  {Receipt.plan_mass(model,prefix,ones,zeros,cap,plan) ==
    Ceiling.raw(model,Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan),cap,Rep.border(plan)) : Nat}:
  {==}

def rebase_count(+before: Polynomial.Polynomial,+after: Polynomial.Polynomial,+prefix: +List<Bool>,
  +ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  model: {before == after : Polynomial.Polynomial},same: {count == Receipt.plan_mass(before,prefix,ones,zeros,cap,plan) : Nat}) ->
  {count == Ceiling.raw(after,Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan),cap,Rep.border(plan)) : Nat}:
  +measured = Receipt.plan_mass(before,prefix,ones,zeros,cap,plan)
  +fixed = Upper.masks(10n,prefix)
  +shapes = Rep.checks(plan)
  +border = Rep.border(plan)
  +old = Ceiling.raw(before,fixed,ones,zeros,shapes,cap,border)
  +new = Ceiling.raw(after,fixed,ones,zeros,shapes,cap,border)
  Equal.trans(Nat,count,measured,new,same,
    Equal.trans(Nat,measured,old,new,plan_is_raw(before,prefix,ones,zeros,cap,plan),
      Equal.cong(Polynomial.Polynomial,Nat,p => Ceiling.raw(p,fixed,ones,zeros,shapes,cap,border),before,after,model)))

def Pack(~base: Nat,~count: Nat) -> Type:
  @+number: Digits.Number -> @+room: Nat -> Sub.Valid(base,room,number) ->
    {Values.value(base,number) == count : Nat} -> Wide.Weight(base,11n,number,count)

def format(~base: Nat,+count: Nat,receipt: Upper.Receipt,
  exact: Budget.ResultValue(~Values.value(base),count,receipt),normalized: Normal.Output(base,receipt),pack: Pack(~base,~count)) ->
  Correction.Sound(base,count,receipt):
  match receipt:
    case Upper.Exact{+number}:
      (room,ready) = normalized
      pack(number,room,ready,exact)
    case Upper.Deferred{}: Unit{}
    case Upper.Unsupported{}: Unit{}

def for_native(~prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  measured: {count == Receipt.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,plan) : Nat}) ->
  Pack(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~count):
  +fixed = Upper.masks(10n,prefix)
  same = rebase_count(Assembly.assembled_model(12n,10n,fixed),Assembly.sizes(Assembly.assemble(12n,10n,121n,fixed,Assembly.Seed{})),
    prefix,ones,zeros,cap,plan,count,full_model(fixed),measured)
  number => room => ready => exact =>
    Ceiling.codec_roof_native_masked_weight(~prefix,ones,zeros,Rep.checks(plan),cap,Rep.border(plan),count,room,number,same,ready,exact)

def rebase_value(~value: Digits.Number -> Nat,+count: Nat,+expected: Nat,+receipt: Upper.Receipt,
  same: {count == expected : Nat},exact: Budget.ResultValue(~value,expected,receipt)) -> Budget.ResultValue(~value,count,receipt):
  %Equal.sym(Nat,count,expected,same) : Budget.ResultValue(~value,_,receipt)
  exact

def depth_bound(fixed: Nat) -> {Nat.is_le(Bound.depth_for(fixed),31n) == True{} : Bool}:
  match fixed:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n+k: {==}

def zero_row_count(+context: Bound.RowQuery,+ones: U32,+zeros: U32) ->
  {Row.count(0n,ones,zeros,Relaxed.prepared(context,Frontier.compile())) ==
    Row.model(~Bound.RowQuery,~Relaxed.population,context,0n,ones,zeros) : Nat}:
  {==}

def count_matches(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+fuel: Nat) ->
  {Receipt.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile()) ==
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},0n,ones,zeros) : Nat}:
  +fixed = Upper.masks(10n,prefix)
  +plan = Frontier.compile()
  +model = Assembly.assembled_model(12n,10n,fixed)
  +context : Bound.RowQuery = Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel}
  +reference = Receipt.plan_mass(model,prefix,ones,zeros,cap,plan)
  +raw = Ceiling.raw(model,fixed,ones,zeros,Rep.checks(plan),cap,Rep.border(plan))
  +prepared = Row.count(0n,ones,zeros,Relaxed.prepared(context,plan))
  +recursive = Row.model(~Bound.RowQuery,~Relaxed.population,context,0n,ones,zeros)
  Equal.trans(Nat,reference,raw,recursive,plan_is_raw(model,prefix,ones,zeros,cap,plan),
    Equal.trans(Nat,raw,prepared,recursive,Prepared.codec_roof_prepared_plan_mass(fixed,cap,fuel,ones,zeros,plan),
      zero_row_count(context,ones,zeros)))

def convert(+before: Nat,+after: Nat,+count: Nat,+actual: Upper.Receipt,+target: Upper.Receipt,
  radix: {before == after : Nat},same: {actual == target : Upper.Receipt},sound: Correction.Sound(before,count,actual)) ->
  Correction.Sound(after,count,target):
  %radix : Correction.Sound(_,count,target)
  %same : Correction.Sound(before,count,_)
  sound

def configured_scale() -> Scatter.Scaled(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~Digits.scale_weight):
  +factor => +number => Factors.codec_roof_native_scale_value(factor,number)

def configured_deposit() -> Sum.Deposit(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))):
  +pass => +prior => +amount => Counts.codec_roof_band_deposit_fixed_exact()(pass,prior,amount)

def configured_combine() -> Sum.Combine(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))):
  +prior => +left => +right => Counts.codec_roof_band_accumulate_fixed_exact()(prior,left,right)

def native_sum() ->
  @+a: Digits.Number -> @+b: Digits.Number ->
    {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.add(a,b)) ==
      Nat.add(Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),a),Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),b)) : Nat}:
  a => b => Native.codec_roof_native_add_value(a,b)

def native_merge_sum() ->
  @+a: Digits.Number -> @+b: Digits.Number ->
    {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Weights.native_add(0n,a,b)) ==
      Nat.add(Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),a),Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),b)) : Nat}:
  a => b => Native.codec_roof_native_merge_add_value(0n,a,b)

def canonical(~prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  +receipt: Upper.Receipt,
  measured: {count == Receipt.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,plan) : Nat},
  exact: Budget.ResultValue(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),count,receipt),
  normal: Normal.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),receipt)) ->
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,receipt):
  format(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,receipt,exact,normal,
    for_native(~prefix,ones,zeros,cap,plan,count,measured))
