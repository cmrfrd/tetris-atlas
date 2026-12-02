import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ./CodecTrackedNativeValue.bend as ValueProof
import ./CodecTrackedNativeDigits.bend as DigitProof
import ./CodecCatalogDigitBudget.bend as BudgetProof
import ./CodecCatalogDigitBudgetLaws.bend as Budget
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecFreeNativeDigitsLaws.bend as Count
import ./CodecRoofBandDigitsLaws.bend as Band
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Wide
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeTrackedLaws.bend as Tracked
import ./CodecTrackedNativeDigitsLaws.bend as DigitsLaw
import ./CodecTrackedNativeValueLaws.bend as ValueLaw
import ./CodecTrackedNativeWeightLaws.bend as Laws

def env(+base: Nat,radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) -> Normal.Radix:
  Normal.Radix{base,Nat.pow(2n,14n),radix,{==}}

def fit(+base: Nat,+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+number: Digits.Number,
  valid: {Catalog.valid(key) == True{} : Bool},fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  normal: Band.Normal(base,number),exact: {Values.value(base,number) == Codec.count(n,Budget.table(n,key,prefix)) : Nat}) ->
  Wide.Weight(base,11n,number,Codec.count(n,Budget.table(n,key,prefix))):
  (+limbs,canonical) = normal
  BudgetProof.fit_at(base,n,key,prefix,number,limbs,valid,fits,radix,canonical,exact)

def given(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(List.length(&2,Bool,prefix),Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix)) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  normal: DigitsLaw.NormalAt(base,Nat.add(seen,1n+bottom),bottom,suffix,key,state),
  exact: Tracked.TrackedAt(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
    ~Normal.Radix,~Value.value,env(base,radix),Nat.add(seen,1n+bottom),bottom,suffix,key,prefix,state)) ->
  Laws.ReadyAt(base,Nat.add(seen,1n+bottom),bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{_,_,_,_,_}:
      +rows = Nat.add(seen,1n+bottom)
      +n = Call.remaining(rows,bottom,suffix)
      +number = Count.count(rows,bottom,suffix,key,state)
      +enabled => fit(base,n,key,prefix,number,valid,fits,radix,normal(enabled),exact(enabled))

def Laws.codec_row_sweep_native_tracked_weight(base,seen,bottom,suffix,playable,cap,done,upper,valid,radix):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  given(base,seen,bottom,suffix,key,prefix,Native.reached(key,prefix),valid,
    Live.codec_row_sweep_live_prefix_width(seen,bottom,suffix,done,upper),radix,
    DigitsLaw.codec_row_sweep_native_tracked_normal(base,seen,bottom,suffix,playable,cap,done,upper,valid,radix),
    ValueLaw.codec_row_sweep_native_tracked_catalog_value(env(base,radix),seen,bottom,suffix,playable,cap,done,upper,valid))
