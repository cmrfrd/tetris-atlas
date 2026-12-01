import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofBandDigitsLaws.bend as Number
import ./CodecRoofBandFoldDigits.bend as FoldProof
import ./CodecRoofBandFoldDigitsLaws.bend as Fold
import ./CodecRoofChargeDigits.bend as UpperProof
import ./CodecRoofChargeDigitsLaws.bend as UpperDigits
import ./CodecRoofChargeMeasureDigitsLaws.bend as Laws
import ./CodecRoofFactorBounds.bend as FactorProof
import ./CodecRoofFactorBoundsLaws.bend as Factor
import ./CodecRoofHistogramDigits.bend as Native
import ./CodecRoofLowerDigits.bend as LowerProof
import ./CodecRoofLowerDigitsLaws.bend as Lower
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix

def scales() -> UpperDigits.Scaled(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())):
  +ways => +value => fit => ready =>
    Factor.codec_roof_native_row_scale_normal(ways,value,A.le_trans(ways,240n,1716n,fit,{==}),ready)

def spectrum_normal(+base: Nat,+same: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  seed: Number.Normal(base,Digits.single(1n)),+prefix: +List<Bool>,+ones: U32,+zeros: U32,+depth: Nat,+cap: Nat,+fuel: Nat,plan: Frontier.Plan,
  scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Fold.Ready(base,Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,
    Bound.columns(Upper.masks(10n,prefix),ones,zeros),Merge.layout_limited(depth,2097152n),cap,fuel,plan)):
  Frontier.Plan{plans,border} = plan
  UpperDigits.codec_roof_charged_masked_spectrum_normal(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),
    ~scales(),~Native.native_merge(),~LowerProof.native_add(),base,same,Upper.masks(10n,prefix),ones,zeros,depth,2097152n,cap,fuel,plans,border,scope,seed)

def rebase_spectrum(+before: Nat,+after: Nat,-spectrum: Merge.Spectrum,
  same: {before == after : Nat},valid: Fold.Ready(before,spectrum)) -> Fold.Ready(after,spectrum):
  %same : Fold.Ready(_,spectrum)
  valid

def query_normal(cache: Maybe<&1,Band.Cache>,+columns: +List<+List<Upper.Byte>>,+plan: Merge.Layout,+cap: Nat,+fuel: Nat,
  lower: Lower.Cache(~Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),cache),
  upper: Fold.Ready(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,columns,plan,cap,fuel,Frontier.compile()))) ->
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(
    Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,cache,columns,plan,cap,fuel))):
  match cache:
    case None{}: (0n,{==})
    case Some{table}:
      +spectrum = Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,columns,plan,cap,fuel,Frontier.compile())
      FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.join_count(spectrum,table,fuel),
        Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,Some{table},columns,plan,cap,fuel),{==},
        Fold.codec_roof_join_cache_normal(table,spectrum,fuel,lower,upper))

def normal(+base: Nat,+same: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  seed: Number.Normal(base,Digits.single(1n)),allowed: Bool,+prefix: +List<Bool>,+ones: U32,+zeros: U32,+depth: Nat,+cap: Nat,+fuel: Nat,scope: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  Fold.Output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Bound.result(Bound.scan_with(~Merge.scan_charged,
    allowed,Prefix.key(cap),Upper.masks(10n,prefix),Bound.columns(Upper.masks(10n,prefix),ones,zeros),depth,cap,fuel))):
  match allowed:
    case False{}: (0n,{==})
    case True{}:
      +fixed = Upper.masks(10n,prefix)
      +columns = Bound.columns(fixed,ones,zeros)
      +plan = Merge.layout_limited(depth,2097152n)
      cache = Band.build(Prefix.key(cap),12n,fixed)
      -query = Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,cache,columns,plan,cap,fuel)
      -report = Bound.scan_with(~Merge.scan_charged,True{},Prefix.key(cap),fixed,columns,depth,cap,fuel)
      FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),query,report,{==},
        query_normal(cache,columns,plan,cap,fuel,Lower.codec_roof_native_prefix_cache_normal(prefix,cap),
          rebase_spectrum(base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Merge.begin(~Merge.scan_charged,~Merge.relaxed_key,columns,plan,cap,fuel,Frontier.compile()),
            same,spectrum_normal(base,same,seed,prefix,ones,zeros,depth,cap,fuel,Frontier.compile(),scope))))

def Laws.codec_roof_charged_masked_measure_normal(prefix,ones,zeros,depth,cap,fuel,scope):
  +fixed = Upper.masks(10n,prefix)
  +columns = Bound.columns(fixed,ones,zeros)
  +legal = List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns)
  -report = Bound.measure_with(~Merge.scan_charged,Prefix.key(cap),fixed,Bound.Restriction{ones,zeros},depth,cap,fuel)
  -scan = Bound.scan_with(~Merge.scan_charged,legal,Prefix.key(cap),fixed,columns,depth,cap,fuel)
  FoldProof.transport_output(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),scan,report,{==},
    normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),{==},LowerProof.native_one(),legal,prefix,ones,zeros,depth,cap,fuel,scope))
