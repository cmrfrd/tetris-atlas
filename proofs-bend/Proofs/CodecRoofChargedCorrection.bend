import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofChargeMeasureDigits.bend as DigitsProof
import ./CodecRoofChargeMeasureDigitsLaws.bend as Normal
import ./CodecRoofChargeReceipt.bend as CountProof
import ./CodecRoofChargeReceiptLaws.bend as Count
import ./CodecRoofChargeReferenceLaws.bend as Reference
import ./CodecRoofChargedCorrectionLaws.bend as Laws
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofMaskedCanonical.bend as Canonical
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive
import ./CodecRoofRelaxedPopulation.bend as PopulationProof
import ./CodecRoofRelaxedPopulationLaws.bend as Population
import ./CodecRoofRelaxedReceiptLaws.bend as Receipt
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofRowPartitionLaws.bend as Row

def scale() -> Reference.ExactScale(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()))):
  factor => number => Canonical.configured_scale()(factor,number)

def add() -> Count.Add(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~Digits.add):
  a => b => Canonical.native_sum()(a,b)

def merge() -> Count.Add(~Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())),~Weights.native_add(0n)):
  a => b => Canonical.native_merge_sum()(a,b)

def Laws.codec_roof_charged_mask_canonical(prefix,ones,zeros,cap,depth,fuel,scope,count,proof):
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +actual = Bound.result(Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel))
  +expected = Receipt.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile())
  Canonical.canonical(~prefix,ones,zeros,cap,Frontier.compile(),count,actual,proof,
    Canonical.rebase_value(~Values.value(base),count,expected,actual,proof,
      Count.codec_roof_charged_masked_measure_value(~Values.value(base),~scale(),~add(),
        ~merge(),~Canonical.configured_deposit(),~Canonical.configured_combine(),~{==},~{==},
        ~prefix,~ones,~zeros,~cap,~depth,~fuel,~scope,Receipt.allows(prefix,ones,zeros),{==})),
    Normal.codec_roof_charged_masked_measure_normal(prefix,ones,zeros,depth,cap,fuel,scope))

def leaf_sound(~prefix: +List<Bool>,~cap: Nat,~fuel: Nat,+ones: U32,+zeros: U32,+fixed_rows: Nat) ->
  Correction.Sound(1n+Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),
    Row.model(~Bound.RowQuery,~Population.population,Bound.RowQuery{Population.full_height(cap),Upper.masks(10n,prefix),cap,fuel},0n,ones,zeros),
    Bound.charged_leaf(Bound.RowQuery{Population.full_height(cap),Upper.masks(10n,prefix),cap,fuel},Bound.Restriction{ones,zeros},Bound.depth_for(fixed_rows))):
  +context : Bound.RowQuery = Bound.RowQuery{Population.full_height(cap),Upper.masks(10n,prefix),cap,fuel}
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +count = Row.model(~Bound.RowQuery,~Population.population,context,0n,ones,zeros)
  +depth = Bound.depth_for(fixed_rows)
  +actual = Bound.result(Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),Upper.masks(10n,prefix),Bound.Restriction{ones,zeros},depth,cap,fuel))
  +target = Bound.charged_leaf(context,Bound.Restriction{ones,zeros},depth)
  +prepared = Receipt.plan_mass(Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),prefix,ones,zeros,cap,Frontier.compile())
  Canonical.convert(base,1n+Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota()),count,actual,target,
    Recursive.codec_roof_correction_radix(Digits.upper_quota(),Digits.lower_quota()),{==},
    Laws.codec_roof_charged_mask_canonical(~prefix,~ones,~zeros,~cap,~depth,~fuel,~Canonical.depth_bound(fixed_rows),count,
      Equal.sym(Nat,prepared,count,Canonical.count_matches(prefix,ones,zeros,cap,fuel))))

def from_prefix(+quota: Nat,+cap: Nat,+prefix: +List<Bool>,+fuel: Nat,
  inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}) ->
  {Bound.corrected_charged_at(quota,Population.full_height(cap),prefix,fuel) ==
    Bound.corrected_fixed_with(~Bound.charged_leaf,quota,Population.full_height(cap),Upper.masks(10n,prefix),cap,fuel) : Upper.Receipt}:
  %Equal.sym(Bool,Nat.is_le(List.length(&2,Bool,prefix),200n),True{},inside) :
    {Bound.charged_from(quota,Bound.charged_config(Population.full_height(cap),_),prefix,fuel) ==
      Bound.corrected_fixed_with(~Bound.charged_leaf,quota,Population.full_height(cap),Upper.masks(10n,prefix),cap,fuel) : Upper.Receipt}
  {==}

def Laws.codec_roof_charged_corrected_canonical(prefix,cap,fuel,inside):
  +key = Population.full_height(cap)
  +fixed = Upper.masks(10n,prefix)
  +quota = Bound.correction_quota(Digits.upper_quota(),Digits.lower_quota())
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +count = Row.model(~Bound.RowQuery,~Population.population,Bound.RowQuery{key,fixed,cap,fuel},7n,0,0)
  +actual = Bound.corrected_charged_at(quota,key,prefix,fuel)
  +equivalent = Bound.corrected_fixed_with(~Bound.charged_leaf,quota,key,fixed,cap,fuel)
  Canonical.convert(1n+quota,base,count,equivalent,actual,
    Equal.sym(Nat,base,1n+quota,Recursive.codec_roof_correction_radix(Digits.upper_quota(),Digits.lower_quota())),
    Equal.sym(Upper.Receipt,actual,equivalent,from_prefix(quota,cap,prefix,fuel,inside)),
    Population.codec_roof_charged_corrected_relaxed_population(~quota,~prefix,~cap,~fuel,
      ~(+ones => +zeros => +fixed_rows => leaf_sound(~prefix,~cap,~fuel,ones,zeros,fixed_rows)),{==}))
