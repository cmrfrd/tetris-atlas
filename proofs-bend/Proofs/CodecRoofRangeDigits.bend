import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofBandFoldDigits.bend as FoldProof
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofChargeDigits.bend as Charge
import ./CodecRoofChargeLimitLaws.bend as Limit
import ./CodecRoofChargeMeasureDigits.bend as Join
import ./CodecRoofHistogramDigits.bend as Native
import ./CodecRoofBinDigitsLaws.bend as Bins
import ./CodecRoofLayerSupportLaws.bend as Layer
import ./CodecRoofLowerDigits.bend as LowerProof
import ./CodecRoofLowerDigitsLaws.bend as Lower
import ./CodecRoofRangeDigitsLaws.bend as Laws
import ./CodecRoofRangeModel.bend as Measure
import ./CodecRoofRangeMasks.bend as MaskProof
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRepresentative.bend as RepProof
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofBandDigitsLaws.bend as Number

def counts(-stages: +List<Upper.Stage>,bounds: Budget.Fits(0n,stages) & (Budget.StageFit(stages) &
  Limit.StagesFit(240n,stages))) -> Limit.StagesFit(240n,stages):
  (_,(_,limits)) = bounds
  limits

def normal_spectrum(+base: Nat,+same: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  options: +List<+List<Upper.Byte>>,+depth: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan,
  scope: {Nat.is_le(depth,31n) == True{} : Bool},seed: Number.Normal(base,Digits.single(1n)),
  fit: Limit.StagesFit(240n,Upper.stages(options,Rep.checks(plan)))) ->
  Fold.Ready(base,Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,options,Merge.layout_limited(depth,2097152n),cap,fuel,plan)):
  Frontier.Plan{plans,border} = plan
  +key = Merge.relaxed_key(Upper.initial())
  +layout = Merge.layout_limited(depth,2097152n)
  Charge.schedule_normal(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),~Join.scales(),~Native.native_merge(),~LowerProof.native_add(),
    base,same,depth,2097152n,cap,border,Upper.stages(options,plans),Merge.seeded_layer(layout,key),fuel,Merge.Size{1n,1n},
    scope,fit,Layer.codec_roof_seeded_checked(~Bins.Bins,layout,key,base,((seed,(0n,{==})),Unit{})))

def complete(+base: Nat,+same: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  seed: Number.Normal(base,Digits.single(1n)),allowed: Bool,+prefix: +List<Bool>,+cap: Nat,+depth: Nat,+fuel: Nat,
  +options: +List<+List<Upper.Byte>>,scope: {Nat.is_le(depth,31n) == True{} : Bool},
  fit: Limit.StagesFit(240n,Upper.stages(options,Rep.checks(Frontier.compile())))) ->
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(Bound.scan_with(~Merge.scan_charged,
    allowed,Prefix.key(cap),Upper.masks(10n,prefix),options,depth,cap,fuel))):
  match allowed:
    case False{}: (0n,{==})
    case True{}:
      +fixed = Upper.masks(10n,prefix)
      +layout = Merge.layout_limited(depth,2097152n)
      +spectrum = Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,options,layout,cap,fuel,Frontier.compile())
      cache = Band.build(Prefix.key(cap),12n,fixed)
      -query = Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,cache,options,layout,cap,fuel)
      -report = Bound.scan_with(~Merge.scan_charged,True{},Prefix.key(cap),fixed,options,depth,cap,fuel)
      FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),query,report,{==},
        Join.query_normal(cache,options,layout,cap,fuel,Lower.codec_roof_native_prefix_cache_normal(prefix,cap),
          Join.rebase_spectrum(base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),spectrum,same,
            normal_spectrum(base,same,options,depth,cap,fuel,Frontier.compile(),scope,seed,fit))))

def raw_receipt(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+column: Nat,+limit: Nat,+cap: Nat,+depth: Nat,+fuel: Nat) ->
  {Bound.result(Bound.scan_with(~Merge.scan_charged,Masks.available(Measure.options(prefix,ones,zeros,column,limit)),
    Prefix.key(cap),Upper.masks(10n,prefix),Measure.options(prefix,ones,zeros,column,limit),depth,cap,fuel)) ==
   Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth) : Upper.Receipt}:
  {==}

def Laws.codec_roof_range_measure_normal(prefix,ones,zeros,column,limit,cap,depth,fuel,scope):
  +options = Measure.options(prefix,ones,zeros,column,limit)
  +plans = Rep.checks(Frontier.compile())
  %raw_receipt(prefix,ones,zeros,column,limit,cap,depth,fuel) : Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_)
  complete(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),{==},LowerProof.native_one(),
    Masks.available(options),prefix,cap,depth,fuel,options,scope,
    counts(Upper.stages(options,plans),Masks.codec_roof_range_scheduler_bounds(prefix,ones,zeros,column,limit,plans)))
