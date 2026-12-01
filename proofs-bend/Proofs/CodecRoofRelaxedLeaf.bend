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
import ./CodecRoofBandFoldDigits.bend as NormalProof
import ./CodecRoofBandFoldDigitsLaws.bend as Normal
import ./CodecRoofBandDigitsLaws.bend as Native
import ./CodecRoofHistogramDigits.bend as HistogramProof
import ./CodecRoofHistogramDigitsLaws.bend as Histogram
import ./CodecRoofMissingOptions.bend as DispatchProof
import ./CodecRoofMissingOptionsLaws.bend as Dispatch
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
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
import ./CodecRoofRelaxedEmpty.bend as EmptyOptions
import ./CodecRoofRelaxedLeafLaws.bend as Laws
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRelaxedReceipt.bend as ReceiptProof
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofPreparedMasks.bend as PreparedProof
import ./CodecRoofPreparedMasksLaws.bend as Prepared
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofRowPartitionLaws.bend as Row

def from_report(~digits: Digits.Number -> Nat,+expected: Nat,+receipt: Upper.Receipt,+work: Nat,+peak: Merge.Sizes,+report: Merge.Report,
  same: {report == Merge.Report{receipt,work,peak} : Merge.Report},
  known: Laws.Value(~digits,expected,receipt)) ->
  Laws.Value(~digits,expected,Bound.result(report)):
  %Equal.cong(Merge.Report,Upper.Receipt,Bound.result,Merge.Report{receipt,work,peak},report,
    Equal.sym(Merge.Report,report,Merge.Report{receipt,work,peak},same)) : Laws.Value(~digits,expected,_)
  known

def counted(~digits: Digits.Number -> Nat,+expected: Nat,+fuel: Nat,spectrum: Merge.Spectrum,+report: Merge.Report,
  exact: Budget.Counted(~digits,expected,fuel,spectrum,report)) ->
  Laws.Value(~digits,expected,Bound.result(report)):
  match spectrum:
    case Merge.Cutoff{+remaining,+peak}:
      from_report(~digits,expected,Upper.Deferred{},Nat.sub(fuel,remaining),peak,report,exact,Unit{})
    case Merge.Closed{_,+remaining,+peak}:
      (+number,(same,known)) = exact
      from_report(~digits,expected,Upper.Exact{number},Nat.sub(fuel,remaining),peak,report,same,known)

def absent_mass(+model: Polynomial.Polynomial,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,
  absent: {Receipt.allows(prefix,ones,zeros) == False{} : Bool}) ->
  {Laws.plan_mass(model,prefix,ones,zeros,cap,Frontier.compile()) == 0n : Nat}:
  +plan = Frontier.compile()
  +schedule = Receipt.schedule(Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan))
  +query : Relaxed.Query = Relaxed.Query{model,cap,Rep.border(plan)}
  Equal.cong(+List<Row.Entry>,Nat,Relaxed.mass,Relaxed.from_stages(query,schedule),[],
    EmptyOptions.masked(prefix,ones,zeros,Rep.checks(plan),query,{==},absent))

def zero_scan(~prefix: +List<Bool>,~ones: U32,~zeros: U32,~cap: Nat,~depth: Nat,~fuel: Nat,
  absent: {Receipt.allows(prefix,ones,zeros) == False{} : Bool}) ->
  {Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel) == Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}:
  +key = Relaxed.full_height(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Bound.columns(fixed,ones,zeros)
  Equal.cong(Bool,Merge.Report,legal => Bound.scan(legal,key,fixed,options,depth,cap,fuel),Receipt.allows(prefix,ones,zeros),False{},absent)

def Laws.codec_roof_masked_scan_value(value,add,merge_add,scale,deposit,combine,zero,one,prefix,ones,zeros,cap,depth,fuel,scope,allowed,known):
  match allowed:
    case False{}:
      +model = Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix))
      +report = Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel)
      +expected = Laws.plan_mass(model,prefix,ones,zeros,cap,Frontier.compile())
      from_report(~value,expected,Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n},report,
        zero_scan(~prefix,~ones,~zeros,~cap,~depth,~fuel,known),
        Equal.trans(Nat,value(Digits.NumberZero{}),0n,expected,zero,Equal.sym(Nat,expected,0n,absent_mass(model,prefix,ones,zeros,cap,known))))
    case True{}:
      +fixed = Upper.masks(10n,prefix)
      +model = Assembly.assembled_model(12n,10n,fixed)
      +result = Receipt.spectrum(fixed,ones,zeros,depth,2097152n,cap,fuel,Frontier.compile())
      counted(~value,Laws.plan_mass(model,prefix,ones,zeros,cap,Frontier.compile()),fuel,result,Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel),
        Receipt.codec_roof_native_masked_measure_receipt(~value,~add,~merge_add,~scale,~deposit,~combine,
          ~prefix,~ones,~zeros,~cap,~depth,~fuel,~scope,~zero,~one,known))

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
  {Laws.plan_mass(model,prefix,ones,zeros,cap,plan) ==
    Ceiling.raw(model,Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan),cap,Rep.border(plan)) : Nat}:
  {==}

def rebase_count(+before: Polynomial.Polynomial,+after: Polynomial.Polynomial,+prefix: +List<Bool>,
  +ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  model: {before == after : Polynomial.Polynomial},same: {count == Laws.plan_mass(before,prefix,ones,zeros,cap,plan) : Nat}) ->
  {count == Ceiling.raw(after,Upper.masks(10n,prefix),ones,zeros,Rep.checks(plan),cap,Rep.border(plan)) : Nat}:
  +measured = Laws.plan_mass(before,prefix,ones,zeros,cap,plan)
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
  exact: Laws.Value(~Values.value(base),count,receipt),normalized: Normal.Output(base,receipt),pack: Pack(~base,~count)) ->
  Correction.Sound(base,count,receipt):
  match receipt:
    case Upper.Exact{+number}:
      (room,ready) = normalized
      pack(number,room,ready,exact)
    case Upper.Deferred{}: Unit{}
    case Upper.Unsupported{}: Unit{}

def for_native(~prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+plan: Frontier.Plan,+count: Nat,
  measured: {count == Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,plan) : Nat}) ->
  Pack(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~count):
  +fixed = Upper.masks(10n,prefix)
  same = rebase_count(Assembly.assembled_model(12n,10n,fixed),Assembly.sizes(Assembly.assemble(12n,10n,121n,fixed,Assembly.Seed{})),
    prefix,ones,zeros,cap,plan,count,full_model(fixed),measured)
  number => room => ready => exact =>
    Ceiling.codec_roof_native_masked_weight(~prefix,ones,zeros,Rep.checks(plan),cap,Rep.border(plan),count,room,number,same,ready,exact)

def Laws.codec_roof_masked_receipt_canonical(prefix,ones,zeros,cap,plan,count,receipt,measured,exact,normal):
  format(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,receipt,exact,normal,
    for_native(~prefix,ones,zeros,cap,plan,count,measured))

def rebase_value(~value: Digits.Number -> Nat,+count: Nat,+expected: Nat,+receipt: Upper.Receipt,
  same: {count == expected : Nat},exact: Laws.Value(~value,expected,receipt)) -> Laws.Value(~value,count,receipt):
  %Equal.sym(Nat,count,expected,same) : Laws.Value(~value,_,receipt)
  exact

def Laws.codec_roof_masked_scan_canonical(add,merge_add,scale,deposit,combine,prefix,ones,zeros,cap,depth,fuel,scope,
  allowed,known,count,measured,normal):
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +actual = Bound.result(Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel))
  +expected = Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile())
  Laws.codec_roof_masked_receipt_canonical(~prefix,ones,zeros,cap,Frontier.compile(),count,actual,measured,
    rebase_value(~Values.value(base),count,expected,actual,measured,
      Laws.codec_roof_masked_scan_value(~Values.value(base),~add,~merge_add,~scale,~deposit,~combine,~{==},~{==},
        ~prefix,~ones,~zeros,~cap,~depth,~fuel,~scope,allowed,known)),normal)

def Ready(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat) -> Type:
  @+ones: U32 -> @+zeros: U32 -> @+fixed_rows: Nat ->
  @+count: Nat -> {count == Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile()) : Nat} ->
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),count,
    Bound.result(Laws.measure(~prefix,~ones,~zeros,~cap,~Bound.depth_for(fixed_rows),~fuel)))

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

def row_name(+key: Catalog.Key,+fixed: +List<Count.Fixed>,+cap: Nat,+fuel: Nat,+picked: Bound.Restriction,+depth: Nat) ->
  {Bound.row_leaf(Bound.RowQuery{key,fixed,cap,fuel},picked,depth) ==
    Bound.result(Bound.measure(key,fixed,picked,depth,cap,fuel)) : Upper.Receipt}:
  {==}

def zero_row_count(+context: Bound.RowQuery,+ones: U32,+zeros: U32) ->
  {Row.count(0n,ones,zeros,Relaxed.prepared(context,Frontier.compile())) ==
    Row.model(~Bound.RowQuery,~Relaxed.population,context,0n,ones,zeros) : Nat}:
  {==}

def count_matches(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+cap: Nat,+fuel: Nat) ->
  {Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile()) ==
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},0n,ones,zeros) : Nat}:
  +fixed = Upper.masks(10n,prefix)
  +plan = Frontier.compile()
  +model = Assembly.assembled_model(12n,10n,fixed)
  +context : Bound.RowQuery = Bound.RowQuery{Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fixed,cap,fuel}
  +reference = Laws.plan_mass(model,prefix,ones,zeros,cap,plan)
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

def leaf_view(~prefix: +List<Bool>,~ones: U32,~zeros: U32,~cap: Nat,~depth: Nat,~fuel: Nat) ->
  {Bound.result(Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel)) ==
    Bound.row_leaf(Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},Bound.Restriction{ones,zeros},depth) : Upper.Receipt}:
  +key = Relaxed.full_height(cap)
  +fixed = Upper.masks(10n,prefix)
  +picked : Bound.Restriction = Bound.Restriction{ones,zeros}
  Equal.sym(Upper.Receipt,Bound.row_leaf(Bound.RowQuery{key,fixed,cap,fuel},picked,depth),
    Bound.result(Bound.measure(key,fixed,picked,depth,cap,fuel)),row_name(key,fixed,cap,fuel,picked,depth))

def leaf_sound(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,~ready: Ready(~prefix,~cap,~fuel),
  +ones: U32,+zeros: U32,+fixed: Nat) ->
  Correction.Sound(1n+Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},0n,ones,zeros),
    Bound.row_leaf(Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},Bound.Restriction{ones,zeros},Bound.depth_for(fixed))):
  +context : Bound.RowQuery = Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel}
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +count = Row.model(~Bound.RowQuery,~Relaxed.population,context,0n,ones,zeros)
  +depth = Bound.depth_for(fixed)
  +actual = Bound.result(Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel))
  +target = Bound.row_leaf(context,Bound.Restriction{ones,zeros},depth)
  +prepared = Laws.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile())
  convert(base,1n+Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),count,actual,target,
    Recursive.codec_roof_correction_radix(Digits.upper_quota(),Digits.lower_quota()),
    leaf_view(~prefix,~ones,~zeros,~cap,~depth,~fuel),
    ready(ones,zeros,fixed,count,Equal.sym(Nat,prepared,count,count_matches(prefix,ones,zeros,cap,fuel))))

def corrected_from_leaves(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,~ready: Ready(~prefix,~cap,~fuel)) ->
  Correction.Sound(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel},7n,0,0),
    Bound.corrected_fixed(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),
      Relaxed.full_height(cap),Upper.masks(10n,prefix),cap,fuel)):
  +key = Relaxed.full_height(cap)
  +fixed = Upper.masks(10n,prefix)
  +quota = Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota())
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +count = Row.model(~Bound.RowQuery,~Relaxed.population,Bound.RowQuery{key,fixed,cap,fuel},7n,0,0)
  +receipt = Bound.corrected_fixed(quota,key,fixed,cap,fuel)
  %Equal.sym(Nat,base,1n+quota,Recursive.codec_roof_correction_radix(Digits.upper_quota(),Digits.lower_quota())) :
    Correction.Sound(_,count,receipt)
  Relaxed.codec_roof_corrected_relaxed_population(~quota,~prefix,~cap,~fuel,
    ~(+ones => +zeros => +fixed_rows => leaf_sound(~prefix,~cap,~fuel,~ready,ones,zeros,fixed_rows)),{==})

def configured_scale() -> Scatter.Scaled(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~Digits.scale_weight):
  +factor => +number => Factors.codec_roof_native_scale_value(factor,number)

def configured_deposit() -> Sum.Deposit(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))):
  +pass => +prior => +amount => Counts.codec_roof_band_deposit_fixed_exact()(pass,prior,amount)

def configured_combine() -> Sum.Combine(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))):
  +prior => +left => +right => Counts.codec_roof_band_accumulate_fixed_exact()(prior,left,right)

def leaf_normal(~prefix: +List<Bool>,~ones: U32,~zeros: U32,~cap: Nat,~fuel: Nat,~fixed_rows: Nat) ->
  Normal.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    Bound.result(Laws.measure(~prefix,~ones,~zeros,~cap,~Bound.depth_for(fixed_rows),~fuel))):
  +depth = Bound.depth_for(fixed_rows)
  +source = Bound.measure(Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel)
  NormalProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    source,Laws.measure(~prefix,~ones,~zeros,~cap,~depth,~fuel),{==},
    Histogram.codec_roof_native_masked_measure_normal(prefix,ones,zeros,depth,cap,fuel,depth_bound(fixed_rows)))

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

def Laws.codec_roof_native_corrected_canonical(prefix,cap,fuel):
  corrected_from_leaves(~prefix,~cap,~fuel,
    ~(+ones => +zeros => +fixed_rows => +count => measured =>
      Laws.codec_roof_masked_scan_canonical(~native_sum(),~native_merge_sum(),~configured_scale(),~configured_deposit(),~configured_combine(),
        ~prefix,~ones,~zeros,~cap,~Bound.depth_for(fixed_rows),~fuel,~depth_bound(fixed_rows),
        Receipt.allows(prefix,ones,zeros),{==},count,measured,
        leaf_normal(~prefix,~ones,~zeros,~cap,~fuel,~fixed_rows))))

def transport_sound(+base: Nat,+count: Nat,-observed: Upper.Receipt,-corrected: Upper.Receipt,
  same: {observed == corrected : Upper.Receipt},known: Correction.Sound(base,count,corrected)) ->
  Correction.Sound(base,count,observed):
  %Equal.sym(Upper.Receipt,observed,corrected,same) : Correction.Sound(base,count,_)
  known

def selected(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool},ready: {Dispatch.allowed(prefix) == True{} : Bool},
  big: {Dispatch.small(prefix,fuel) == False{} : Bool},route: Laws.CorrectionRoute(prefix,cap,fuel)) ->
  {Bound.exact(Dispatch.key(cap),prefix,fuel) == Bound.corrected_fixed(Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),Dispatch.key(cap),Upper.masks(10n,prefix),cap,fuel) : Upper.Receipt}:
  match route:
    case Inl{large}: Dispatch.codec_roof_adaptive_large_correction(prefix,cap,fuel,inside,ready,big,large)
    case Inr{pair}:
      (middle,deferred) = pair
      Dispatch.codec_roof_adaptive_deferred_correction(prefix,cap,fuel,inside,ready,big,middle,deferred)

def Laws.codec_roof_native_adaptive_correction_canonical(prefix,cap,fuel,inside,ready,big,route):
  +fixed = Upper.masks(10n,prefix)
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +quota = Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota())
  +context : Bound.RowQuery = Bound.RowQuery{Relaxed.full_height(cap),fixed,cap,fuel}
  +count = Row.model(~Bound.RowQuery,~Relaxed.population,context,7n,0,0)
  +source = Bound.exact(Dispatch.key(cap),prefix,fuel)
  +configured = Bound.corrected_fixed(quota,Dispatch.key(cap),fixed,cap,fuel)
  +modelled = Bound.corrected_fixed(quota,Relaxed.full_height(cap),fixed,cap,fuel)
  transport_sound(base,count,source,modelled,Equal.trans(Upper.Receipt,source,configured,modelled,
    selected(prefix,cap,fuel,inside,ready,big,route),
    Equal.cong(Catalog.Key,Upper.Receipt,key => Bound.corrected_fixed(quota,key,fixed,cap,fuel),Dispatch.key(cap),Relaxed.full_height(cap),{==})),
    Laws.codec_roof_native_corrected_canonical(~prefix,~cap,~fuel))
