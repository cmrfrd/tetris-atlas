import Base
import ./CodecTrackedNativeWeight.bend as TrackedProof
import ./CodecTrackedNativeWeightLaws.bend as Tracked
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecCatalogDigitBudget.bend as BudgetProof
import ./CodecCatalogDigitBudgetLaws.bend as Budget
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecFreeNativeDigitsLaws.bend as Count
import ./CodecFreeNativeWeight.bend as PublicProof
import ./CodecFreeNativeWeightLaws.bend as Public
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecPublicPrefix.bend as RawProof
import ./CodecPublicPrefixLaws.bend as Raw
import ./CodecPublicWideFrame.bend as FrameProof
import ./CodecFreeNativeValue.bend as FreeValueProof
import ./CodecFreeNativeValueLaws.bend as FreeExact
import ./CodecPublicWeightsLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call

# Relate the two table expressions before applying the wide digit proofs.
def same_count(+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>) ->
  {Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(prefix,Words.Root{})))) == Codec.count(n,Budget.table(n,key,prefix)) : Nat}:
  {==}

def untracked_weight(+base: Nat,+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+number: Digits.Number,
  valid: {Catalog.valid(key) == True{} : Bool},fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  shape: Normal.Ready(Normal.native_radix(),number),
  exact: {Value.value(Normal.native_radix(),number) == Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(prefix,Words.Root{})))) : Nat}) ->
  Wide.Weight(base,11n,number,Codec.count(n,Budget.table(n,key,prefix))):
  (+limbs,canonical) = shape
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +target = Codec.count(n,Budget.table(n,key,prefix))
  +saved = Words.seen(Route.grow(prefix,Words.Root{}))
  +reference = Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key,saved))
  PublicProof.transfer_radix(fixed,base,number,target,Equal.sym(Nat,base,fixed,radix),
    Budget.codec_catalog_prefix_digits_fit(n,key,prefix,limbs,number,valid,fits,canonical,
      PublicProof.fixed_value(Normal.native_radix(),number,target,
        Equal.trans(Nat,Value.value(Normal.native_radix(),number),reference,target,exact,same_count(n,key,prefix)))))

def wide_from_state(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(List.length(&2,Bool,prefix),Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix)) == Catalog.width(key) : Nat},
  long: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == False{} : Bool},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  tracked: Tracked.ReadyAt(base,Nat.add(seen,1n+bottom),bottom,suffix,key,prefix,state),
  free_normal: Count.NormalAt(Nat.add(seen,1n+bottom),bottom,suffix,key,state),
  free_exact: FreeExact.ValueAt(seen,bottom,suffix,key,prefix,state)) ->
  Public.ScalarAt(base,seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +n = Call.remaining(rows,bottom,suffix)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +track = Call.tracks(rows,bottom,current,left,factors)
      +number = Count.count(rows,bottom,suffix,key,state)
      +public = Production.count_at(base,Residual.rules(key),n,state)
      +target = Codec.count(n,Budget.table(n,key,prefix))
      +observed = PublicProof.public_call(base,Residual.rules(key),n,common,occupied,current,left,residue,long)
      +expanded_count = Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(prefix,Words.Root{}))))
      PublicProof.replace_count(base,public,target,expanded_count,Equal.sym(Nat,expanded_count,target,same_count(n,key,prefix)),
        PublicProof.transfer_weight(base,11n,public,number,target,observed,
          PublicProof.branch_count(Wide.Weight(base,11n,number,target),track,track,{==},
            enabled => tracked(enabled),
            +disabled => untracked_weight(base,n,key,prefix,number,valid,fits,radix,free_normal(disabled),free_exact(disabled)))))

def typed_wide() -> FrameProof.TypedWide(~RawProof.At):
  +base => +seen => +bottom => +suffix => +playable => +cap => +done => +upper => +valid => +long => +radix =>
    +rows = Nat.add(seen,1n+bottom)
    +key = Live.key(rows,suffix,done,playable,cap)
    +prefix = Live.prefix_bits(rows,seen,done,upper)
    wide_from_state(base,seen,bottom,suffix,key,prefix,Native.reached(key,prefix),valid,
      Live.codec_row_sweep_live_prefix_width(seen,bottom,suffix,done,upper),long,radix,
      Tracked.codec_row_sweep_native_tracked_weight(base,seen,bottom,suffix,playable,cap,done,upper,valid,radix),
      Count.codec_row_sweep_native_untracked_normal(seen,bottom,suffix,playable,cap,done,upper,valid),
      FreeExact.codec_row_sweep_native_untracked_catalog_value(seen,bottom,suffix,playable,cap,done,upper,valid))

def prefix_weight(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,
  +valid: {Catalog.valid(key) == True{} : Bool},+fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  roomy: {Nat.is_lt(16n,base) == True{} : Bool}) -> Raw.Weight(base,key,prefix,n):
  +test = Nat.is_le(n,47n)
  PublicProof.branch_count(Raw.Weight(base,key,prefix,n),test,test,{==},
    short => RawProof.bounded(base,key,prefix,n,valid,fits,short,radix,roomy),
    long => RawProof.resolve(base,key,prefix,n,Native.reached(key,prefix),{==},valid,fits,
      FrameProof.wide_at(~RawProof.At,~typed_wide(),base,key,prefix,n,valid,fits,long,radix)))

def radix_room(+base: Nat, radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  {Nat.is_lt(16n,base) == True{} : Bool}:
  %Equal.sym(Nat,base,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),radix) : {Nat.is_lt(16n,_) == True{} : Bool}
  {==}

def Laws.codec_row_sweep_public_prefix_weight(key,prefix,n,valid,fits):
  prefix_weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,n,valid,fits,{==},{==})
