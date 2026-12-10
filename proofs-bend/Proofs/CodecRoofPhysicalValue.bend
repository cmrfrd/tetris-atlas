import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofAdaptiveMiddle.bend as Middle
import ./CodecRoofChargeRouteLaws.bend as Route
import ./CodecRoofCorrectionPopulationLaws.bend as Population
import ./CodecRoofDirectPopulation.bend as DirectProof
import ./CodecRoofDirectPopulationLaws.bend as Direct
import ./CodecRoofGridPopulationLaws.bend as Grid
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofMaskedCanonical.bend as Arithmetic
import ./CodecRoofMissingOptions.bend as MissingProof
import ./CodecRoofMissingOptionsLaws.bend as Missing
import ./CodecRoofPhysicalValueLaws.bend as Laws
import ./CodecRoofPrefixConsistencyLaws.bend as Limits
import ./CodecRoofPrefixPopulation.bend as MergeProof
import ./CodecRoofPrefixPopulationLaws.bend as Merged
import ./CodecRoofNativePrefix.bend as Native

def digit(receipt: Upper.Receipt) -> Digits.Number:
  match receipt:
    case Upper.Exact{number}: number
    case _: Digits.NumberZero{}

def receives(receipt: Upper.Receipt) -> Bool:
  match receipt:
    case Upper.Exact{_}: True{}
    case _: False{}

def same_value(-mass: Digits.Number -> Nat,+expected: Nat,+receipt: Upper.Receipt,+first: Digits.Number,
  route: {receipt == Upper.Exact{first} : Upper.Receipt},value: {mass(first) == expected : Nat},
  +output: Digits.Number,observed: {receipt == Upper.Exact{output} : Upper.Receipt}) ->
  {mass(output) == expected : Nat}:
  +l : Upper.Receipt = Upper.Exact{output}
  +r : Upper.Receipt = Upper.Exact{first}
  same = Equal.trans(Upper.Receipt,l,receipt,r,Equal.sym(Upper.Receipt,receipt,l,observed),route)
  %Equal.sym(Digits.Number,output,first,Equal.cong(Upper.Receipt,Digits.Number,digit,l,r,same)) : {mass(_) == expected : Nat}
  value

def direct_result(-mass: Digits.Number -> Nat,+expected: Nat,+receipt: Upper.Receipt,
  evidence: Sigma<&1,&1,Digits.Number,n => {receipt == Upper.Exact{n} : Upper.Receipt} & {mass(n) == expected : Nat}>,
  +output: Digits.Number,observed: {receipt == Upper.Exact{output} : Upper.Receipt}) ->
  {mass(output) == expected : Nat}:
  (+n,(same,value)) = evidence
  same_value(mass,expected,receipt,n,same,value,output,observed)

def direct(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+medium: Bool,+number: Digits.Number,
  observed: {Direct.direct(Digits.lower_quota(),Digits.upper_quota(),prefix,cap,medium,fuel) == Upper.Exact{number} : Upper.Receipt}) ->
  {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number) == Population.physical_count(prefix,cap) : Nat}:
  direct_result(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n),
    Population.physical_count(prefix,cap),Direct.direct(Digits.lower_quota(),Digits.upper_quota(),prefix,cap,medium,fuel),
    Direct.codec_roof_direct_digit_receipt(~Arithmetic.native_sum(),~Arithmetic.configured_scale(),prefix,cap,medium,fuel),
    number,observed)

def carried(~mass: Digits.Number -> Nat,+value: Nat,+fuel: Nat,spectrum: Merge.Spectrum,+report: Merge.Report,
  evidence: Budget.Counted(~mass,value,fuel,spectrum,report),+output: Digits.Number,
  observed: {Bound.result(report) == Upper.Exact{output} : Upper.Receipt}) -> {mass(output) == value : Nat}:
  match spectrum:
    case Merge.Cutoff{+remaining,+peak}:
      +next : Merge.Report = Merge.Report{Upper.Deferred{},Nat.sub(fuel,remaining),peak}
      +receipt = Bound.result(report)
      +path = Equal.cong(Merge.Report,Upper.Receipt,Bound.result,report,next,evidence)
      +impossible = Equal.trans(Upper.Receipt,Bound.result(next),receipt,Upper.Exact{output},
        Equal.sym(Upper.Receipt,receipt,Bound.result(next),path),observed)
      Empty.absurd({mass(output) == value : Nat},
        A.false_true(Equal.cong(Upper.Receipt,Bool,receives,Upper.Deferred{},Upper.Exact{output},impossible)))
    case Merge.Closed{_,+remaining,+peak}:
      (+n,(same,count)) = evidence
      same_value(mass,value,Bound.result(report),n,
        Equal.cong(Merge.Report,Upper.Receipt,Bound.result,report,Merge.Report{Upper.Exact{n},Nat.sub(fuel,remaining),peak},same),
        count,output,observed)

def merged_report(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}) ->
  Laws.PhysicalValue(prefix,cap,Bound.result(Merge.count_limited(Limits.key(cap),prefix,10n,2n,fuel))):
  carried(~(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),Population.physical_count(prefix,cap),fuel,
    Native.spectrum(prefix,10n,Limits.allowance(10n,2n),cap,fuel),Merge.count_limited(Limits.key(cap),prefix,10n,2n,fuel),
    Merged.codec_roof_prefix_population_digit_receipt(~Arithmetic.native_sum(),~Arithmetic.native_merge_sum(),
      ~Arithmetic.configured_scale(),prefix,10n,2n,cap,fuel,Middle.allowed(Nat.is_le(List.length(&2,Bool,prefix),200n),inside)))

def merged(~mass: Digits.Number -> Nat,+count: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  +fits: Bool,same: {Limits.admissible(prefix,10n,2n) == fits : Bool},
  evidence: Laws.Value(~mass,count,Bound.result(Merge.count_limited(Limits.key(cap),prefix,10n,2n,fuel)))) ->
  Laws.Value(~mass,count,Bound.result(Merge.supported(Limits.key(cap),prefix,10n,2n,fuel,fits))):
  %same : Laws.Value(~mass,count,Bound.result(Merge.supported(Limits.key(cap),prefix,10n,2n,fuel,_)))
  evidence

def fallback(~mass: Digits.Number -> Nat,+count: Nat,+receipt: Upper.Receipt,
  -next: Unit -> Upper.Receipt,before: Laws.Value(~mass,count,receipt),after: Laws.Value(~mass,count,next(Unit{}))) ->
  Laws.Value(~mass,count,Bound.fallback(receipt,next)):
  match receipt:
    case Upper.Deferred{}: after
    case Upper.Unsupported{}: before
    case Upper.Exact{_}: before

def empty_count(+prefix: +List<Bool>,+cap: Nat,absent: {Missing.allowed(prefix) == False{} : Bool}) ->
  {0n == Population.physical_count(prefix,cap) : Nat}:
  %Equal.sym(+List<Grid.FullGrid(12n,10n)>,Grid.population(prefix,12n,cap),[],
    Missing.codec_roof_missing_option_population(prefix,cap,absent)) :
    {0n == List.length(&2,Grid.FullGrid(12n,10n),_) : Nat}
  {==}

def empty(+prefix: +List<Bool>,+cap: Nat,absent: {Missing.allowed(prefix) == False{} : Bool}) ->
  Laws.PhysicalValue(prefix,cap,Upper.Exact{Digits.NumberZero{}}):
  same_value(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n),Population.physical_count(prefix,cap),
    Upper.Exact{Digits.NumberZero{}},Digits.NumberZero{},{==},empty_count(prefix,cap,absent))

def dispatch(~mass: Digits.Number -> Nat,+count: Nat,+lower: Nat,+upper: Nat,
  +prefix: +List<Bool>,+cap: Nat,+fuel: Nat,legal: Bool,small: Bool,medium: Bool,
  recorded: {Missing.allowed(prefix) == legal : Bool},
  empty_value: @_: {Missing.allowed(prefix) == False{} : Bool} -> Laws.Value(~mass,count,Upper.Exact{Digits.NumberZero{}}),
  direct_value: @m: Bool -> Laws.Value(~mass,count,Direct.direct(lower,upper,prefix,cap,m,fuel)),
  middle: Laws.Value(~mass,count,Missing.merged(prefix,cap,fuel)),
  charged: Laws.Value(~mass,count,Route.prepared(Bound.correction_quota(upper,lower),prefix,cap,fuel))) ->
  Laws.Value(~mass,count,Bound.query_exact_with(~Bound.charged_leaf,lower,upper,
    legal,small,medium,Limits.key(cap),Upper.masks(10n,prefix),Upper.columns(Upper.masks(10n,prefix)),cap,fuel)):
  match legal small medium:
    case False{} _ _: empty_value(recorded)
    case True{} True{} known: direct_value(known)
    case True{} False{} True{}:
      fallback(~mass,count,Missing.merged(prefix,cap,fuel),
        _ => Route.prepared(Bound.correction_quota(upper,lower),prefix,cap,fuel),middle,charged)
    case True{} False{} False{}: charged

def open_correction(~mass: Digits.Number -> Nat,+count: Nat,+quota: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool},
  charged: Laws.Value(~mass,count,Bound.corrected_charged_at(quota,Limits.key(cap),prefix,fuel))) ->
  Laws.Value(~mass,count,Route.prepared(quota,prefix,cap,fuel)):
  %inside : Laws.Value(~mass,count,Bound.charged_from(quota,Bound.charged_config(Limits.key(cap),_),prefix,fuel))
  charged

def fitted(~mass: Digits.Number -> Nat,+count: Nat,+lower: Nat,+upper: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool},
  absent: @_: {Missing.allowed(prefix) == False{} : Bool} -> Laws.Value(~mass,count,Upper.Exact{Digits.NumberZero{}}),
  direct_value: @m: Bool -> Laws.Value(~mass,count,Direct.direct(lower,upper,prefix,cap,m,fuel)),
  middle: Laws.Value(~mass,count,Missing.merged(prefix,cap,fuel)),
  charged: Laws.Value(~mass,count,Route.prepared(Bound.correction_quota(upper,lower),prefix,cap,fuel))) ->
  Laws.Value(~mass,count,Bound.exact_domain_with(~Bound.charged_leaf,lower,upper,Limits.key(cap),prefix,fuel,
    Nat.is_le(List.length(&2,Bool,prefix),200n))):
  %Equal.sym(Bool,Nat.is_le(List.length(&2,Bool,prefix),200n),True{},inside) :
    Laws.Value(~mass,count,Bound.exact_domain_with(~Bound.charged_leaf,lower,upper,Limits.key(cap),prefix,fuel,_))
  dispatch(~mass,count,lower,upper,prefix,cap,fuel,Missing.allowed(prefix),Missing.small(prefix,fuel),Missing.medium(prefix),
    {==},absent,direct_value,middle,charged)

def Laws.codec_roof_adaptive_physical_value_from_correction(prefix,cap,fuel,inside,charged):
  +count = Population.physical_count(prefix,cap)
  +lower = Digits.lower_quota()
  +upper = Digits.upper_quota()
  fitted(~(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),count,lower,upper,prefix,cap,fuel,inside,
    absent => empty(prefix,cap,absent),m => direct(prefix,cap,fuel,m),
    merged(~(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),count,prefix,cap,fuel,True{},
      Middle.allowed(Nat.is_le(List.length(&2,Bool,prefix),200n),inside),merged_report(prefix,cap,fuel,inside)),
    open_correction(~(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),count,Bound.correction_quota(upper,lower),prefix,cap,fuel,inside,charged))
