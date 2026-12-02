import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./CodecCatalogDigitBudget.bend as BudgetProof
import ./CodecCatalogDigitBudgetLaws.bend as Budget
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecFreeNativeWeight.bend as PublicProof
import ./CodecFreeNativeWeightLaws.bend as Public
import ./CodecFreeNativeValueLaws.bend as Exact
import ./CodecFreeNativeDigitsLaws.bend as DigitCount
import ./CodecPublicUntrackedLaws.bend as Laws
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecPublicPrefix.bend as RawProof
import ./CodecPublicPrefixLaws.bend as Raw
import ./CodecPublicWideFrame.bend as WideFrame
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCall.bend as CallProof
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

def fit(+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+number: Digits.Number,+table: Codec.Table<n>,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  +same: {Codec.count(n,Budget.table(n,key,prefix)) == Codec.count(n,table) : Nat},
  normal: Normal.Ready(Normal.native_radix(),number),
  exact: {Value.value(Normal.native_radix(),number) == Codec.count(n,table) : Nat}) ->
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,number,Codec.count(n,table)):
  (limbs,canonical) = normal
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +measured = Value.value(Normal.native_radix(),number)
  +actual = Codec.count(n,table)
  +target = Codec.count(n,Budget.table(n,key,prefix))
  %same : Wide.Weight(base,11n,number,_)
  Budget.codec_catalog_prefix_digits_fit(n,key,prefix,limbs,number,valid,fits,canonical,
    PublicProof.fixed_value(Normal.native_radix(),number,target,
      Equal.trans(Nat,measured,actual,target,exact,Equal.sym(Nat,target,actual,same))))

def at_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(List.length(&2,Bool,prefix),Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix)) == Catalog.width(key) : Nat},
  normal: DigitCount.NormalAt(Nat.add(seen,1n+bottom),bottom,suffix,key,state),
  exact: Exact.ValueAt(seen,bottom,suffix,key,prefix,state)) ->
  Public.WeightAt(seen,bottom,suffix,key,prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{_,_,_,_,_}:
      +rows = Nat.add(seen,1n+bottom)
      +n = Call.remaining(rows,bottom,suffix)
      +number = DigitCount.count(rows,bottom,suffix,key,state)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +table = Codec.build(~Catalog.Key,~Catalog.structural,n,key,saved)
      +disabled => fit(n,key,prefix,number,table,valid,fits,{==},normal(disabled),exact(disabled))

def Laws.codec_row_sweep_public_untracked_full_wide_weight(base,seen,bottom,suffix,playable,cap,done,upper,valid,long):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(key,prefix)
  PublicProof.public_at(base,seen,bottom,suffix,key,prefix,state,long,
    at_state(seen,bottom,suffix,key,prefix,state,valid,
      Live.codec_row_sweep_live_prefix_width(seen,bottom,suffix,done,upper),
      DigitCount.codec_row_sweep_native_untracked_normal(seen,bottom,suffix,playable,cap,done,upper,valid),
      Exact.codec_row_sweep_native_untracked_catalog_value(seen,bottom,suffix,playable,cap,done,upper,valid)))

def Guarded(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,+state: Residual.State) -> Type:
  @_:{Laws.tracks(key,n,state) == False{} : Bool} -> Public.ScalarPrefixAt(base,key,prefix,n,state)

def At(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat) -> Type:
  Guarded(base,key,prefix,n,Native.reached(key,prefix))

def typed_tracks(+seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,
  +common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32) ->
  {Laws.tracks(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},
    Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),Residual.Live{common,occupied,current,left,residue}) ==
    Call.tracks(Nat.add(seen,1n+bottom),bottom,current,left,Call.factors(Nat.add(seen,1n+bottom),bottom,suffix,
      Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},common,occupied,current,left,residue)) : Bool}:
  +rows = Nat.add(seen,1n+bottom)
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  Equal.cong(Nat & Nat,Bool,Laws.track_split(rows,key,common,occupied,current,left,residue),
    Residual.split_remaining(rows,Nat.add(bottom,Nat.mul(suffix,rows))),(suffix,bottom),CallProof.typed_split(seen,bottom,suffix))

def use_dispatch(+base: Nat,+seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+prefix: +List<Bool>,
  state: Residual.State,radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  weight: Public.PublicAt(base,seen,bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,state)) ->
  Guarded(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),state):
  match state:
    case Residual.Rejected{}: _ => Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +n = Call.remaining(rows,bottom,suffix)
      +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
      +number = Production.count_at(base,Residual.rules(key),n,state)
      +saved = Words.seen(Route.grow(prefix,Words.Root{}))
      +target = Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key,saved))
      +raw = Laws.tracks(key,n,state)
      +typed = Call.tracks(rows,bottom,current,left,Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue))
      disabled =>
        PublicProof.transfer_radix(fixed,base,number,target,Equal.sym(Nat,base,fixed,radix),
          weight(Equal.trans(Bool,typed,raw,False{},
            Equal.sym(Bool,raw,typed,typed_tracks(seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue)),disabled)))

def untracked_typed() -> WideFrame.TypedWide(~At):
  +base => +seen => +bottom => +suffix => +playable => +cap => +done => +word => valid => long => radix =>
    +rows = Nat.add(seen,1n+bottom)
    +key = Live.key(rows,suffix,done,playable,cap)
    +prefix = Live.prefix_bits(rows,seen,done,word)
    use_dispatch(base,seen,bottom,suffix,Live.columns(rows,suffix,done),playable,cap,prefix,Native.reached(key,prefix),radix,
      Laws.codec_row_sweep_public_untracked_full_wide_weight(base,seen,bottom,suffix,playable,cap,done,word,valid,long))

def prefix_weight(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,
  +valid: {Catalog.valid(key) == True{} : Bool},+fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  roomy: {Nat.is_lt(16n,base) == True{} : Bool},
  disabled: {Laws.tracks(key,n,Native.reached(key,prefix)) == False{} : Bool}) -> Raw.Weight(base,key,prefix,n):
  +test = Nat.is_le(n,47n)
  PublicProof.branch_count(Raw.Weight(base,key,prefix,n),test,test,{==},
    short => RawProof.bounded(base,key,prefix,n,valid,fits,short,radix,roomy),
    long => RawProof.resolve(base,key,prefix,n,Native.reached(key,prefix),{==},valid,fits,
      WideFrame.wide_at(~At,~untracked_typed(),base,key,prefix,n,valid,fits,long,radix)(disabled)))

def Laws.codec_row_sweep_public_untracked_prefix_weight(key,prefix,n,valid,fits,disabled):
  prefix_weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,n,valid,fits,{==},{==},disabled)
