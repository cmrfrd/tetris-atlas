import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweepWide.bend as Production
import ./Arithmetic.bend as A
import ./CodecCatalogShort.bend as ShortProof
import ./CodecCatalogShortLaws.bend as Short
import ./CodecFreeNativeWeight.bend as Public
import ./CodecFreeNativeWeightLaws.bend as Weight
import ./CodecPrefixFrame.bend as FrameProof
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecPublicPrefixLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call

def At(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat) -> Type:
  Weight.ScalarPrefixAt(base,key,prefix,remaining,Native.reached(key,prefix))

def restore_at(+base: Nat,+source: Catalog.Key,+key: Catalog.Key,+before: +List<Bool>,+prefix: +List<Bool>,+unread: Nat,+remaining: Nat,
  geometry: {source == key : Catalog.Key},bits: {before == prefix : +List<Bool>},span: {unread == remaining : Nat},
  ready: At(base,source,before,unread)) -> At(base,key,prefix,remaining):
  %geometry : At(base,_,prefix,remaining)
  %bits : At(base,source,_,remaining)
  %span : At(base,source,before,_)
  ready

def at_test(+before: Nat,+remaining: Nat,+cutoff: Nat,+answer: Bool,
  span: {before == remaining : Nat},tested: {Nat.is_le(remaining,cutoff) == answer : Bool}) ->
  {Nat.is_le(before,cutoff) == answer : Bool}:
  Equal.trans(Bool,Nat.is_le(before,cutoff),Nat.is_le(remaining,cutoff),answer,
    Equal.cong(Nat,Bool,n => Nat.is_le(n,cutoff),before,remaining,span),tested)

def use_columns(+base: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+remaining: Nat,+prefix: +List<Bool>,
  +seen: Nat,+bottom: Nat,+suffix: Nat,+word: Word(seen),
  found: Frame.Columns<Nat.add(seen,1n+bottom),columns,remaining,prefix,seen,bottom,suffix,word>,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap}) == True{} : Bool},
  after_short: {Nat.is_le(remaining,4n) == False{} : Bool},
  small: {Nat.is_le(remaining,47n) == True{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  At(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,remaining):
  Frame.Columns{+done,+width,+span,read} = found
  +rows = Nat.add(seen,1n+bottom)
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +typed = Live.key(rows,suffix,done,playable,cap)
  +before = Live.prefix_bits(rows,seen,done,word)
  +unread = Call.remaining(rows,bottom,suffix)
  +geometry = Equal.cong(Nat,Catalog.Key,n => Catalog.CodecKey{Catalog.Dimensions{n,playable},rows,cap},
    Live.columns(rows,suffix,done),columns,width)
  +typed_valid = Equal.trans(Bool,Catalog.valid(typed),Catalog.valid(key),True{},
    Equal.cong(Catalog.Key,Bool,Catalog.valid,typed,key,geometry),valid)
  restore_at(base,typed,key,before,prefix,unread,remaining,geometry,read,span,
    Public.scalar_call_at(base,seen,bottom,suffix,playable,cap,done,word,typed_valid,
      at_test(unread,remaining,4n,False{},span,after_short),at_test(unread,remaining,47n,True{},span,small),radix))

def move_columns(+old: Nat,+new: Nat,+columns: Nat,+remaining: Nat,+prefix: +List<Bool>,
  +seen: Nat,+bottom: Nat,+suffix: Nat,+word: Word(seen),span: {old == new : Nat},
  found: Frame.Columns<old,columns,remaining,prefix,seen,bottom,suffix,word>) ->
  Frame.Columns<new,columns,remaining,prefix,seen,bottom,suffix,word>:
  %span : Frame.Columns<_,columns,remaining,prefix,seen,bottom,suffix,word>
  found

def frame_at(+base: Nat,+rows: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+remaining: Nat,+prefix: +List<Bool>,
  frame: Frame.Frame<rows,columns,remaining,prefix>,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}) == True{} : Bool},
  after_short: {Nat.is_le(remaining,4n) == False{} : Bool},
  small: {Nat.is_le(remaining,47n) == True{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  At(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},prefix,remaining):
  Frame.Frame{+seen,+bottom,+suffix,+word,+span,found} = frame
  +height = Nat.add(seen,1n+bottom)
  +shape = move_columns(rows,height,columns,remaining,prefix,seen,bottom,suffix,word,Equal.sym(Nat,height,rows,span),found)
  +from : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},height,cap}
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +same = Equal.cong(Nat,Catalog.Key,n => Catalog.CodecKey{Catalog.Dimensions{columns,playable},n,cap},height,rows,span)
  +typed_valid = Equal.trans(Bool,Catalog.valid(from),Catalog.valid(key),True{},
    Equal.cong(Catalog.Key,Bool,Catalog.valid,from,key,same),valid)
  restore_at(base,from,key,prefix,prefix,remaining,remaining,same,{==},{==},
    use_columns(base,columns,playable,cap,remaining,prefix,seen,bottom,suffix,word,shape,typed_valid,after_short,small,radix))

def scalar_at(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(Frame.length(prefix),remaining) == Catalog.width(key) : Nat},
  after_short: {Nat.is_le(remaining,4n) == False{} : Bool},small: {Nat.is_le(remaining,47n) == True{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) -> At(base,key,prefix,remaining):
  match key remaining:
    case Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap} 0n:
      Empty.absurd(At(base,key,prefix,0n),A.false_true(Equal.sym(Bool,True{},False{},after_short)))
    case Catalog.CodecKey{Catalog.Dimensions{+columns,playable},+rows,cap} 1n++left:
      frame_at(base,rows,columns,playable,cap,1n+left,prefix,
        Frame.codec_prefix_frame(columns,rows,left,prefix,fits),valid,after_short,small,radix)

def resolve(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,state: Residual.State,
  same: {Native.reached(key,prefix) == state : Residual.State},
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(Frame.length(prefix),remaining) == Catalog.width(key) : Nat},
  ready: Weight.ScalarPrefixAt(base,key,prefix,remaining,state)) -> Laws.Weight(base,key,prefix,remaining):
  match state:
    case Residual.Rejected{}: Short.codec_row_sweep_public_rejected_catalog_weight(base,base,key,prefix,remaining,valid,fits,same)
    case Residual.Live{_,_,_,_,_}:
      +rules = Residual.rules(key)
      +reached = Native.reached(key,prefix)
      Public.transfer_weight(base,11n,Production.count_at(base,rules,remaining,reached),Production.count_at(base,rules,remaining,state),
        Laws.Count(key,prefix,remaining),
        Equal.cong(Residual.State,Digits.Number,s => Production.count_at(base,rules,remaining,s),reached,state,same),ready)

def bounded(+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+remaining: Nat,
  +valid: {Catalog.valid(key) == True{} : Bool},
  +fits: {Nat.add(Frame.length(prefix),remaining) == Catalog.width(key) : Nat},
  small: {Nat.is_le(remaining,47n) == True{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  roomy: {Nat.is_lt(16n,base) == True{} : Bool}) -> Laws.Weight(base,key,prefix,remaining):
  +test = Nat.is_le(remaining,4n)
  Public.branch_count(Laws.Weight(base,key,prefix,remaining),test,test,{==},
    short => Short.codec_row_sweep_public_short_catalog_weight(base,base,key,prefix,remaining,valid,fits,short,roomy),
    longer => resolve(base,key,prefix,remaining,Native.reached(key,prefix),{==},valid,fits,
      scalar_at(base,key,prefix,remaining,valid,fits,longer,small,radix)))

def Laws.codec_row_sweep_public_scalar_prefix_weight(key,prefix,remaining,valid,fits,small):
  bounded(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),key,prefix,remaining,valid,fits,small,{==},{==})
