import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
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

def restore(+base: Nat,+from: Catalog.Key,+key: Catalog.Key,+before: +List<Bool>,+prefix: +List<Bool>,+unread: Nat,+n: Nat,
  geometry: {from == key : Catalog.Key},bits: {before == prefix : +List<Bool>},span: {unread == n : Nat},
  checked: At(base,from,before,unread)) -> At(base,key,prefix,n):
  %geometry : At(base,_,prefix,n)
  %bits : At(base,from,_,n)
  %span : At(base,from,before,_)
  checked

def columns_at(+base: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+n: Nat,+prefix: +List<Bool>,
  +seen: Nat,+bottom: Nat,+suffix: Nat,+word: Word(seen),
  found: Frame.Columns<Nat.add(seen,1n+bottom),columns,n,prefix,seen,bottom,suffix,word>,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap}) == True{} : Bool},
  long: {Nat.is_le(n,47n) == False{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  At(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,n):
  Frame.Columns{+done,+width,+span,read} = found
  +rows = Nat.add(seen,1n+bottom)
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +w = Live.columns(rows,suffix,done)
  +typed = Live.key(rows,suffix,done,playable,cap)
  +before = Live.prefix_bits(rows,seen,done,word)
  +unread = Call.remaining(rows,bottom,suffix)
  +geometry = Equal.cong(Nat,Catalog.Key,d => Catalog.CodecKey{Catalog.Dimensions{d,playable},rows,cap},w,columns,width)
  +typed_valid = Equal.trans(Bool,Catalog.valid(typed),Catalog.valid(key),True{},
    Equal.cong(Catalog.Key,Bool,Catalog.valid,typed,key,geometry),valid)
  restore(base,typed,key,before,prefix,unread,n,geometry,read,span,
    use_dispatch(base,seen,bottom,suffix,w,playable,cap,before,Native.reached(typed,before),radix,
      Laws.codec_row_sweep_public_untracked_full_wide_weight(base,seen,bottom,suffix,playable,cap,done,word,typed_valid,
        RawProof.at_test(unread,n,47n,False{},span,long))))

def frame_at(+base: Nat,+rows: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+n: Nat,+prefix: +List<Bool>,
  frame: Frame.Frame<rows,columns,n,prefix>,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}) == True{} : Bool},
  long: {Nat.is_le(n,47n) == False{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  At(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},prefix,n):
  Frame.Frame{+seen,+bottom,+suffix,+word,+span,found} = frame
  +height = Nat.add(seen,1n+bottom)
  +shape = RawProof.move_columns(rows,height,columns,n,prefix,seen,bottom,suffix,word,Equal.sym(Nat,height,rows,span),found)
  +from : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},height,cap}
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +same = Equal.cong(Nat,Catalog.Key,h => Catalog.CodecKey{Catalog.Dimensions{columns,playable},h,cap},height,rows,span)
  +typed_valid = Equal.trans(Bool,Catalog.valid(from),Catalog.valid(key),True{},
    Equal.cong(Catalog.Key,Bool,Catalog.valid,from,key,same),valid)
  restore(base,from,key,prefix,prefix,n,n,same,{==},{==},
    columns_at(base,columns,playable,cap,n,prefix,seen,bottom,suffix,word,shape,typed_valid,long,radix))

def wide_at(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,
  valid: {Catalog.valid(key) == True{} : Bool},fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat},
  long: {Nat.is_le(n,47n) == False{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) -> At(base,key,prefix,n):
  match key n:
    case Catalog.CodecKey{Catalog.Dimensions{_,_},_,_} 0n:
      Empty.absurd(At(base,key,prefix,0n),A.false_true(Equal.sym(Bool,True{},False{},long)))
    case Catalog.CodecKey{Catalog.Dimensions{+columns,playable},+rows,cap} 1n++left:
      frame_at(base,rows,columns,playable,cap,1n+left,prefix,
        Frame.codec_prefix_frame(columns,rows,left,prefix,fits),valid,long,radix)

def prefix_weight(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,
  +valid: {Catalog.valid(key) == True{} : Bool},+fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  roomy: {Nat.is_lt(16n,base) == True{} : Bool},
  disabled: {Laws.tracks(key,n,Native.reached(key,prefix)) == False{} : Bool}) -> Raw.Weight(base,key,prefix,n):
  +test = Nat.is_le(n,47n)
  PublicProof.branch_count(Raw.Weight(base,key,prefix,n),test,test,{==},
    short => RawProof.bounded(base,key,prefix,n,valid,fits,short,radix,roomy),
    long => RawProof.resolve(base,key,prefix,n,Native.reached(key,prefix),{==},valid,fits,
      wide_at(base,key,prefix,n,valid,fits,long,radix)(disabled)))

def Laws.codec_row_sweep_public_untracked_prefix_weight(key,prefix,n,valid,fits,disabled):
  prefix_weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,n,valid,fits,{==},{==},disabled)
