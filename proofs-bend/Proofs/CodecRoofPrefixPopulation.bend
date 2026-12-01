import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBandCount.bend as CountProof
import ./CodecRoofBandCountLaws.bend as Count
import ./CodecRoofGridPopulation.bend as PopulationProof
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofNativePrefix.bend as Prefix
import ./CodecRoofPrefixBins.bend as BinsProof
import ./CodecRoofPrefixBinsLaws.bend as Bins
import ./CodecRoofPrefixConsistency.bend as LimitsProof
import ./CodecRoofPrefixConsistencyLaws.bend as Limits
import ./CodecRoofPrefixPopulationLaws.bend as Laws
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ./Equality.bend as Eq

def table_scope(+prefix: +List<Bool>,+depth: Nat,+bins: Nat,allowed: {Limits.admissible(prefix,depth,bins) == True{} : Bool}) ->
  {Nat.is_le(depth,31n) == True{} : Bool}:
  +prefix_ok = Nat.is_le(List.length(&2,Bool,prefix),200n)
  +low = Nat.is_le(1n,depth)
  +high = Nat.is_le(depth,20n)
  +bin_ok = Bool.and(Nat.is_le(1n,bins),Nat.is_le(bins,8n))
  +dimensions = Eq.and_right(prefix_ok,Bool.and(Bool.and(low,high),bin_ok),allowed)
  +bounds = Eq.and_left(Bool.and(low,high),bin_ok,dimensions)
  A.le_trans(depth,20n,31n,Eq.and_right(low,high,bounds),{==})

def Laws.codec_roof_prefix_population_receipt(mass,add,merge_add,scale,deposit,combine,prefix,depth,bins,cap,fuel,allowed,zero,one):
  +allowance = Limits.allowance(depth,bins)
  +model = Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix))
  +report = Merge.count_limited(Limits.key(cap),prefix,depth,bins,fuel)
  +spectrum = Prefix.spectrum(prefix,depth,allowance,cap,fuel)
  +scope = table_scope(prefix,depth,bins,allowed)
  weighted = Weighted.codec_roof_packed_joint_layout_total(~mass,~prefix,~depth,~allowance,~cap,~fuel,
    ~Bins.codec_roof_prefix_reference_counts(~prefix,~cap),
    ~Bins.codec_roof_prefix_packed_counts(~mass,~add,~merge_add,~prefix,~depth,~allowance,~cap,~fuel,scope,zero,one),
    model,Join.area(12n,10n),Join.modulus(10n),zero)
  native = Limits.codec_roof_prefix_merge_assembly_receipt(~mass,~(a => b => add(a,b)),~scale,~deposit,~combine,prefix,depth,bins,cap,fuel,allowed,zero,one)
  Population.codec_roof_grid_population_receipt(~mass,prefix,12n,cap,fuel,spectrum,report,weighted,native)

def Laws.codec_roof_prefix_population_digit_receipt(add,merge_add,scale,prefix,depth,bins,cap,fuel,allowed):
  Laws.codec_roof_prefix_population_receipt(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),~add,~merge_add,~scale,
    ~(pass => prior => amount => Count.codec_roof_band_deposit_fixed_exact()(pass,prior,amount)),
    ~(prior => a => b => Count.codec_roof_band_accumulate_fixed_exact()(prior,a,b)),prefix,depth,bins,cap,fuel,allowed,{==},{==})
