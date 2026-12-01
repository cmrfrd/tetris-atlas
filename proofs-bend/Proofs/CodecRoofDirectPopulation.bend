import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecDigitsFactored.bend as DigitProof
import ./CodecDigitsFactoredLaws.bend as Digit
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBandCount.bend as FoldProof
import ./CodecRoofBandCountLaws.bend as Fold
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofDirectPopulationLaws.bend as Laws
import ./CodecRoofDirectTerms.bend as TermsProof
import ./CodecRoofDirectTermsLaws.bend as Terms
import ./CodecRoofGridPopulation.bend as PopulationProof
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofPrefixConsistency.bend as LimitsProof
import ./CodecRoofPrefixConsistencyLaws.bend as Limits
import ./CodecRoofWeightedPolynomialLaws.bend as Cache

def exact_result(~mass: Digits.Number -> Nat,+prefix: +List<Bool>,+cap: Nat,
  +terms: +List<Band.Upper>,+report: Merge.Report,+actual: Upper.Receipt,
  same: {actual == Bound.result(report) : Upper.Receipt},
  evidence: Weighted.Receipt(~mass,List.length(&2,Population.FullGrid(12n,10n),Population.population(prefix,12n,cap)),
    0n,Merge.Closed{terms,0n,Merge.Size{0n,0n}},report)) ->
  Laws.Receipt(~mass,prefix,cap,actual):
  (+n,(status,mass_equal)) = evidence
  (n,(Equal.trans(Upper.Receipt,actual,Bound.result(report),Upper.Exact{n},same,
    Equal.cong(Merge.Report,Upper.Receipt,Bound.result,report,Merge.Report{Upper.Exact{n},0n,Merge.Size{0n,0n}},status)),mass_equal))

def tally_report(pair: Band.Cache & Digits.Number) ->
  {Upper.tally(pair) == Bound.result(Merge.finish_count(pair,0n,Merge.Size{0n,0n})) : Upper.Receipt}:
  (_,_) = pair
  {==}

def cache_report(+lower: Nat,+upper: Nat,+prefix: +List<Bool>,+cap: Nat,+medium: Bool,+fuel: Nat) ->
  {Laws.direct(lower,upper,prefix,cap,medium,fuel) ==
    Bound.result(Merge.join_count(Merge.Closed{Terms.terms(Digits.radix_at(upper,lower),prefix,cap),0n,Merge.Size{0n,0n}},
      Cache.prepared(12n,10n,cap,Upper.masks(10n,prefix)),0n)) : Upper.Receipt}:
  +base = Digits.radix_at(upper,lower)
  +key = Limits.key(cap)
  +fixed = Upper.masks(10n,prefix)
  +options = Upper.columns(fixed)
  -cache = Cache.prepared(12n,10n,cap,fixed)
  +terms = Terms.terms(base,prefix,cap)
  -ready : Maybe<&1,Band.Cache> = Some{cache}
  -summed = Band.sum(terms,cache,Digits.NumberZero{})
  Equal.trans(Upper.Receipt,Laws.direct(lower,upper,prefix,cap,medium,fuel),Upper.tally(summed),
    Bound.result(Merge.join_count(Merge.Closed{terms,0n,Merge.Size{0n,0n}},cache,0n)),
    Equal.cong(Maybe<&1,Band.Cache>,Upper.Receipt,cached => Upper.count_cached(base,cached,cap,options),Band.build(key,12n,fixed),ready,
      LimitsProof.prepared_cache(prefix,cap)),
    tally_report(Band.sum(terms,Cache.prepared(12n,10n,cap,fixed),Digits.NumberZero{})))

def Laws.codec_roof_direct_population_receipt(mass,add,scale,deposit,combine,lower,upper,lift_exact,prefix,cap,medium,fuel,zero,one):
  +base = Digits.radix_at(upper,lower)
  +fixed = Upper.masks(10n,prefix)
  +terms = Terms.terms(base,prefix,cap)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +spectrum : Merge.Spectrum = Merge.Closed{terms,0n,Merge.Size{0n,0n}}
  +report = Merge.join_count(spectrum,Cache.prepared(12n,10n,cap,fixed),0n)
  +actual = Laws.direct(lower,upper,prefix,cap,medium,fuel)
  native = Budget.codec_roof_join_assembly_budget_receipt(~mass,~add,~scale,~deposit,~combine,12n,10n,cap,fixed,spectrum,0n,
    {==},{==},{==},Limits.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),zero,one)
  weighted = Terms.codec_roof_direct_upper_weights(~mass,~(Digits.radix_at(upper,lower)),~lift_exact,prefix,model,Cache.area(12n,10n),cap,Cache.modulus(10n))
  exact_result(~mass,prefix,cap,terms,report,actual,cache_report(lower,upper,prefix,cap,medium,fuel),
    Population.codec_roof_grid_population_receipt(~mass,prefix,12n,cap,0n,spectrum,report,weighted,native))

def Laws.codec_roof_direct_digit_receipt(add,scale,prefix,cap,medium,fuel):
  Laws.codec_roof_direct_population_receipt(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),~add,~scale,
    ~(pass => prior => amount => Fold.codec_roof_band_deposit_fixed_exact()(pass,prior,amount)),
    ~(prior => a => b => Fold.codec_roof_band_accumulate_fixed_exact()(prior,a,b)),
    ~(Digits.lower_quota()),~(Digits.upper_quota()),~(tail => Digit.codec_digits_lift_at_fixed_radix()(1n+tail)),
    prefix,cap,medium,fuel,{==},{==})
