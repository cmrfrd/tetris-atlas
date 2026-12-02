import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./CodecPrefixFrameLaws.bend as Frame
import ./CodecPublicPrefix.bend as RawProof
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call

def TypedWide(~P: @+b: Nat -> @+k: Catalog.Key -> @+p: +List<Bool> -> @+n: Nat -> Type) -> Type:
  @+base: Nat -> @+seen: Nat -> @+bottom: Nat -> @+suffix: Nat -> @+playable: Nat -> @+cap: Nat ->
  @+done: +List<Word(Nat.add(seen,1n+bottom))> -> @+upper: Word(seen) ->
  @valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool} ->
  @long: {Nat.is_le(Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix),47n) == False{} : Bool} ->
  @radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat} ->
  P(base,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),Call.remaining(Nat.add(seen,1n+bottom),bottom,suffix))

def restore(~P: @+b: Nat -> @+k: Catalog.Key -> @+p: +List<Bool> -> @+n: Nat -> Type,+base: Nat,+from: Catalog.Key,+key: Catalog.Key,+before: +List<Bool>,+prefix: +List<Bool>,+unread: Nat,+n: Nat,
  geometry: {from == key : Catalog.Key},bits: {before == prefix : +List<Bool>},span: {unread == n : Nat},
  checked: P(base,from,before,unread)) -> P(base,key,prefix,n):
  %geometry : P(base,_,prefix,n)
  %bits : P(base,from,_,n)
  %span : P(base,from,before,_)
  checked

def columns_at(~P: @+b: Nat -> @+k: Catalog.Key -> @+p: +List<Bool> -> @+n: Nat -> Type,~checked: TypedWide(~P),+base: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+n: Nat,+prefix: +List<Bool>,
  +seen: Nat,+bottom: Nat,+suffix: Nat,+word: Word(seen),
  found: Frame.Columns<Nat.add(seen,1n+bottom),columns,n,prefix,seen,bottom,suffix,word>,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap}) == True{} : Bool},
  long: {Nat.is_le(n,47n) == False{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  P(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,n):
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
  restore(~P,base,typed,key,before,prefix,unread,n,geometry,read,span,
    checked(base,seen,bottom,suffix,playable,cap,done,word,typed_valid,
      RawProof.at_test(unread,n,47n,False{},span,long),radix))

def frame_at(~P: @+b: Nat -> @+k: Catalog.Key -> @+p: +List<Bool> -> @+n: Nat -> Type,~checked: TypedWide(~P),+base: Nat,+rows: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+n: Nat,+prefix: +List<Bool>,
  frame: Frame.Frame<rows,columns,n,prefix>,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}) == True{} : Bool},
  long: {Nat.is_le(n,47n) == False{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  P(base,Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},prefix,n):
  Frame.Frame{+seen,+bottom,+suffix,+word,+span,found} = frame
  +height = Nat.add(seen,1n+bottom)
  +shape = RawProof.move_columns(rows,height,columns,n,prefix,seen,bottom,suffix,word,Equal.sym(Nat,height,rows,span),found)
  +from : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},height,cap}
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +same = Equal.cong(Nat,Catalog.Key,h => Catalog.CodecKey{Catalog.Dimensions{columns,playable},h,cap},height,rows,span)
  +typed_valid = Equal.trans(Bool,Catalog.valid(from),Catalog.valid(key),True{},
    Equal.cong(Catalog.Key,Bool,Catalog.valid,from,key,same),valid)
  restore(~P,base,from,key,prefix,prefix,n,n,same,{==},{==},
    columns_at(~P,~checked,base,columns,playable,cap,n,prefix,seen,bottom,suffix,word,shape,typed_valid,long,radix))

def wide_at(~P: @+b: Nat -> @+k: Catalog.Key -> @+p: +List<Bool> -> @+n: Nat -> Type,~checked: TypedWide(~P),+base: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+n: Nat,
  valid: {Catalog.valid(key) == True{} : Bool},fits: {Nat.add(Frame.length(prefix),n) == Catalog.width(key) : Nat},
  long: {Nat.is_le(n,47n) == False{} : Bool},
  radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) -> P(base,key,prefix,n):
  match key n:
    case Catalog.CodecKey{Catalog.Dimensions{_,_},_,_} 0n:
      Empty.absurd(P(base,key,prefix,0n),A.false_true(Equal.sym(Bool,True{},False{},long)))
    case Catalog.CodecKey{Catalog.Dimensions{+columns,playable},+rows,cap} 1n++left:
      frame_at(~P,~checked,base,rows,columns,playable,cap,1n+left,prefix,
        Frame.codec_prefix_frame(columns,rows,left,prefix,fits),valid,long,radix)
