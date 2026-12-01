import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofSlice.bend as Slice
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./BoardCodecLaws.bend as Table
import ./CodecRoofDenseSelectLaws.bend as Select
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecWideSelectLaws.bend as Wide

# 288. Resolved native prefix intervals

def left_weight(base: Nat,fork: Dense.Fork) -> Digits.Number:
  Dense.Fork{zero,_} = fork
  Dense.kept(base,zero)

def Ready(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+key: Catalog.Key,+fuel: Nat,+p: Nat,+n: Nat,
  prefix: Word(p),position: Slice.Position,table: Codec.Table<Nat.add(p,n)>) -> Type:
  match p prefix position table:
    case 0n WNil{} Slice.Position{+cursor,_} suffix:
      Select.Ready(~count,~weight,base,key,fuel,n,cursor,suffix) &
      Wide.Weight(base,11n,Dense.capacity_at(base,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,suffix))
    case 1n++k WCon{+bit,+rest} Slice.Position{Dense.Cursor{+state,+reverse,+mass},+offset} Codec.Table{_,Codec.Fork{+zero,+one}}:
      +r = Nat.add(k,n)
      +query = Slice.parts(~count,~weight,base,r,key,fuel,Sweep.step(r,state,False{}),reverse,mass)
      Sigma<&2,&1,Dense.Fork,fork =>
        ({query == Dense.Found{fork} : Dense.Outcome<Dense.Fork>} &
         ({Values.value(base,left_weight(base,fork)) == Codec.count(r,zero) : Nat} &
          Ready(~count,~weight,base,key,fuel,k,n,rest,Slice.advance(base,r,state,reverse,bit,fork,offset),
            Bool.pick(Codec.Table<r>,bit,one,zero))))>

def Resolved(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+entry: Prefix.Jump<n>,+start: Nat,slice: Slice.Slice<n>) -> Type:
  Slice.Slice{Dense.Plan{key,fuel,cursor},offset} = slice
  +suffix = Prefix.suffix(n,entry)
  {Values.value(base,offset) == Nat.add(start,Prefix.base(n,entry)) : Nat} &
  (Select.Ready(~count,~weight,base,key,fuel,n,cursor,suffix) &
   Wide.Weight(base,11n,Dense.capacity_at(base,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,suffix)))

# Guarantees: verified branch splits produce a warmed suffix with the original reference offset and capacity.
# Why it matters: reusing the prepared interval preserves the enclosing ID space.
law codec_roof_slice_prepare_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +p: Nat
  for +n: Nat
  for +prefix: Word(p)
  for +cursor: Dense.Cursor
  for +table: Codec.Table<Nat.add(p,n)>
  for ready: Ready(~count,~weight,1n+quota,key,fuel,p,n,prefix,Slice.Position{cursor,Digits.NumberZero{}},table)
  Sigma<&2,&1,Slice.Slice<n>,slice =>
    ({Slice.warm(~count,~weight,1n+quota,p,n,prefix,Dense.Plan{key,fuel,cursor}) == Dense.Found{slice} : Dense.Outcome<Slice.Slice<n>>} &
     Resolved(~count,~weight,1n+quota,n,Prefix.entry(p,n,table,prefix),0n,slice))>

# Guarantees: a resolved slice encodes its suffix to the original full-word reference ID.
# Why it matters: skipping an already resolved prefix can never compact or renumber the remaining IDs.
law codec_roof_slice_encode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +p: Nat
  for +n: Nat
  for +prefix: Word(p)
  for +table: Codec.Table<Nat.add(p,n)>
  for +slice: Slice.Slice<n>
  for +word: Word(n)
  for resolved: Resolved(~count,~weight,1n+quota,n,Prefix.entry(p,n,table,prefix),0n,slice)
  {Rank.value(1n+quota,Slice.encode_with_at(~count,~weight,1n+quota,n,slice,word)) ==
    Dense.lift(Nat,Codec.rank(Nat.add(p,n),table,Prefix.join(p,n,prefix,word))) : Dense.Outcome<Nat>}

def offset(-n: Nat,slice: Slice.Slice<n>) -> Digits.Number:
  Slice.Slice{_,before} = slice
  before

def select_interval(+n: Nat,+table: Codec.Table<n>,below: Bool,index: Nat,start: Nat) -> Dense.Outcome<Word(n)>:
  match below:
    case True{}: Dense.Missing{}
    case False{}: Dense.lift(Word(n),Codec.select(n,table,Nat.sub(index,start)))

# Guarantees: a resolved slice decodes canonical IDs in its original interval and rejects those outside.
# Why it matters: the widened ID is translated to a local suffix ID only after checking the lower bound.
law codec_roof_slice_decode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +entry: Prefix.Jump<n>
  for +slice: Slice.Slice<n>
  for +id: Digits.Number
  for resolved: Resolved(~count,~weight,1n+quota,n,entry,0n,slice)
  for counted: Table.Counted(n,Prefix.suffix(n,entry))
  for +id_ok: Sub.Valid(1n+quota,11n,id)
  for +offset_ok: Sub.Valid(1n+quota,11n,offset(n,slice))
  {Slice.decode_with_at(~count,~weight,1n+quota,n,slice,id) ==
    select_interval(n,Prefix.suffix(n,entry),Nat.is_lt(Values.value(1n+quota,id),Prefix.base(n,entry)),
      Values.value(1n+quota,id),Prefix.base(n,entry)) : Dense.Outcome<Word(n)>}
