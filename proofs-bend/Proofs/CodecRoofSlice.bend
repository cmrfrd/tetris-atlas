import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofSlice.bend as Slice
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as Arithmetic
import ./CodecDigits.bend as DigitProof
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./BoardCodecLaws.bend as Table
import ./CodecRoofDenseSelect.bend as SelectProof
import ./CodecRoofDenseSelectLaws.bend as Select
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWideRoute.bend as Route
import ./CodecOptimization.bend as PrefixProof
import ./CodecOptimizationLaws.bend as Reference
import ./CodecRoofDenseRank.bend as RankProof
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecRoofSliceLaws.bend as Laws

def first(position: Slice.Position) -> Digits.Number:
  Slice.Position{_,offset} = position
  offset

def Verified(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+entry: Prefix.Jump<n>,+start: Nat,result: Dense.Outcome<Slice.Slice<n>>) -> Type:
  Sigma<&2,&1,Slice.Slice<n>,slice =>
    ({result == Dense.Found{slice} : Dense.Outcome<Slice.Slice<n>>} & Laws.Resolved(~count,~weight,base,n,entry,start,slice))>

def resolve_bind(+n: Nat,+fork: Dense.Fork,-query: Dense.Outcome<Dense.Fork>,
  -next: @+f: Dense.Fork -> Dense.Outcome<Slice.Slice<n>>,+slice: Slice.Slice<n>,
  chosen: {query == Dense.Found{fork} : Dense.Outcome<Dense.Fork>},
  found: {next(fork) == Dense.Found{slice} : Dense.Outcome<Slice.Slice<n>>}) ->
  {Dense.bind(Dense.Fork,Slice.Slice<n>,query,next) == Dense.Found{slice} : Dense.Outcome<Slice.Slice<n>>}:
  %Equal.sym(Dense.Outcome<Dense.Fork>,query,Dense.Found{fork},chosen) : {Dense.bind(Dense.Fork,Slice.Slice<n>,_,next) == Dense.Found{slice} : Dense.Outcome<Slice.Slice<n>>}
  found

def shift_right(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+old: Nat,+skip: Nat,+next: Nat,entry: Prefix.Jump<n>,slice: Slice.Slice<n>,
  added: {next == Nat.add(old,skip) : Nat},
  ready: Laws.Resolved(~count,~weight,base,n,entry,next,slice)) ->
  Laws.Resolved(~count,~weight,base,n,Prefix.shift(n,skip,entry),old,slice):
  match entry slice:
    case Prefix.At{+relative,+table} Slice.Slice{Dense.Plan{+key,+fuel,+cursor},+offset}:
      (exact,rest) = ready
      +a = Values.value(base,offset)
      +b = Nat.add(next,relative)
      +c = Nat.add(Nat.add(old,skip),relative)
      +d = Nat.add(old,Nat.add(skip,relative))
      (Equal.trans(Nat,a,b,d,exact,Equal.trans(Nat,b,c,d,
        Equal.cong(Nat,Nat,m => Nat.add(m,relative),next,Nat.add(old,skip),added),Arithmetic.add_assoc(old,skip,relative))),rest)

def shifted_value(+quota: Nat,+before: Digits.Number,+child: Digits.Number,+skip: Nat,
  exact: {Values.value(1n+quota,child) == skip : Nat}) ->
  {Values.value(1n+quota,Digits.add_at(1n+quota,before,child)) == Nat.add(Values.value(1n+quota,before),skip) : Nat}:
  +base : Nat = 1n+quota
  +old = Values.value(base,before)
  +n = Values.value(base,child)
  Equal.trans(Nat,Values.value(base,Digits.add_at(base,before,child)),Nat.add(old,n),Nat.add(old,skip),
    Values.codec_digits_add_exact(quota,before,child),Equal.cong(Nat,Nat,k => Nat.add(old,k),n,skip,exact))

def finish_step(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+child: Prefix.Jump<n>,+parent: Prefix.Jump<n>,+inner: Nat,+outer: Nat,
  +fork: Dense.Fork,-query: Dense.Outcome<Dense.Fork>,-next: @+f: Dense.Fork -> Dense.Outcome<Slice.Slice<n>>,
  read: {query == Dense.Found{fork} : Dense.Outcome<Dense.Fork>},
  checked: Verified(~count,~weight,base,n,child,inner,next(fork)),
  promote: @+slice: Slice.Slice<n> -> Laws.Resolved(~count,~weight,base,n,child,inner,slice) ->
    Laws.Resolved(~count,~weight,base,n,parent,outer,slice)) ->
  Verified(~count,~weight,base,n,parent,outer,Dense.bind(Dense.Fork,Slice.Slice<n>,query,next)):
  (+slice,(found,verified)) = checked
  (slice,(resolve_bind(n,fork,query,next,slice,read,found),promote(slice,verified)))

def descend(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +quota: Nat,+key: Catalog.Key,+fuel: Nat,p: Nat,+n: Nat,prefix: Word(p),
  +position: Slice.Position,table: Codec.Table<Nat.add(p,n)>,
  evidence: Laws.Ready(~count,~weight,1n+quota,key,fuel,p,n,prefix,position,table)) ->
  Verified(~count,~weight,1n+quota,n,Prefix.entry(p,n,table,prefix),Values.value(1n+quota,first(position)),
    Slice.descend(~count,~weight,1n+quota,p,n,prefix,key,fuel,position)):
  match p prefix position table:
    case 0n WNil{} Slice.Position{+cursor,+offset} table:
      +base : Nat = 1n+quota
      +old = Values.value(base,offset)
      (Slice.Slice{Dense.Plan{key,fuel,cursor},offset},({==},(Equal.sym(Nat,Nat.add(old,0n),old,Arithmetic.add_zero(old)),evidence)))
    case 1n++k WCon{False{},+rest} Slice.Position{Dense.Cursor{+state,+reverse,+mass},+offset} Codec.Table{_,Codec.Fork{+zero,_}}:
      (Dense.Fork{+l,+r_child},(read,(_,next_ready))) = evidence
      +fork : Dense.Fork = Dense.Fork{l,r_child}
      +base : Nat = 1n+quota
      +r = Nat.add(k,n)
      +query = Slice.parts(~count,~weight,base,r,key,fuel,Sweep.step(r,state,False{}),reverse,mass)
      -launch : @+f: Dense.Fork -> Dense.Outcome<Slice.Slice<n>> = +f => Slice.descend(~count,~weight,base,k,n,rest,key,fuel,Slice.advance(base,r,state,reverse,False{},f,offset))
      +entry = Prefix.entry(k,n,zero,rest)
      +before = Values.value(base,offset)
      finish_step(~count,~weight,base,n,entry,entry,before,before,fork,query,launch,read,
        descend(~count,~weight,quota,key,fuel,k,n,rest,Slice.advance(base,r,state,reverse,False{},fork,offset),zero,next_ready),
        _ => known => known)
    case 1n++k WCon{True{},+rest} Slice.Position{Dense.Cursor{+state,+reverse,+mass},+offset} Codec.Table{_,Codec.Fork{+zero,+one}}:
      (Dense.Fork{+l,+r_child},(read,(left,next_ready))) = evidence
      +fork : Dense.Fork = Dense.Fork{l,r_child}
      +base : Nat = 1n+quota
      +r = Nat.add(k,n)
      +query = Slice.parts(~count,~weight,base,r,key,fuel,Sweep.step(r,state,False{}),reverse,mass)
      -launch : @+f: Dense.Fork -> Dense.Outcome<Slice.Slice<n>> = +f => Slice.descend(~count,~weight,base,k,n,rest,key,fuel,Slice.advance(base,r,state,reverse,True{},f,offset))
      +after = Slice.advance(base,r,state,reverse,True{},fork,offset)
      +entry = Prefix.entry(k,n,one,rest)
      +skip = Codec.count(r,zero)
      +before = Values.value(base,offset)
      +next = Values.value(base,first(after))
      finish_step(~count,~weight,base,n,entry,Prefix.shift(n,skip,entry),next,before,fork,query,launch,read,
        descend(~count,~weight,quota,key,fuel,k,n,rest,after,one,next_ready),
        +slice => known => shift_right(~count,~weight,base,n,before,skip,next,entry,slice,
          shifted_value(quota,offset,Laws.left_weight(base,fork),skip,left),known))

def Laws.codec_roof_slice_prepare_exact(count,weight,quota,key,fuel,p,n,prefix,cursor,table,ready):
  descend(~count,~weight,quota,key,fuel,p,n,prefix,Slice.Position{cursor,Digits.NumberZero{}},table,ready)

def jump_rank(+n: Nat,entry: Prefix.Jump<n>,+word: Word(n)) ->
  {Codec.offset(Prefix.base(n,entry),Codec.rank(n,Prefix.suffix(n,entry),word)) == Prefix.rank_tail(n,entry,word) : Maybe<&2,Nat>}:
  match entry:
    case Prefix.At{_,_}: {==}

def Laws.codec_roof_slice_encode_exact(count,weight,quota,p,n,prefix,table,slice,word,resolved):
  Slice.Slice{Dense.Plan{+key,+fuel,+cursor},+offset} = slice
  (delta,(ready,_)) = resolved
  +base : Nat = 1n+quota
  +entry = Prefix.entry(p,n,table,prefix)
  +suffix = Prefix.suffix(n,entry)
  +before = Prefix.base(n,entry)
  +raw = Dense.rank_at(~count,~weight,base,n,key,fuel,cursor,word,offset)
  +local = Codec.rank(n,suffix,word)
  +actual = Dense.lift(Nat,Codec.offset(Values.value(base,offset),local))
  +expected = Dense.lift(Nat,Codec.rank(Nat.add(p,n),table,Prefix.join(p,n,prefix,word)))
  +shifted = Codec.offset(before,local)
  +jump = Prefix.rank_tail(n,entry,word)
  +full = Codec.rank(Nat.add(p,n),table,Prefix.join(p,n,prefix,word))
  Equal.trans(Dense.Outcome<Nat>,Rank.value(base,raw),actual,expected,
    Rank.codec_roof_dense_rank_at_exact(~count,~weight,quota,n,key,fuel,cursor,suffix,word,offset,ready),
    Equal.trans(Dense.Outcome<Nat>,actual,Dense.lift(Nat,shifted),expected,
      Equal.cong(Nat,Dense.Outcome<Nat>,skip => Dense.lift(Nat,Codec.offset(skip,local)),Values.value(base,offset),before,delta),
      Equal.cong(Maybe<&2,Nat>,Dense.Outcome<Nat>,id => Dense.lift(Nat,id),shifted,full,
        Equal.trans(Maybe<&2,Nat>,shifted,jump,full,jump_rank(n,entry,word),Reference.codec_prefix_rank_exact(p,n,table,prefix,word)))))

def decode_translated(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +quota: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+cursor: Dense.Cursor,+table: Codec.Table<n>,
  +id: Digits.Number,+before: Digits.Number,
  translated: Route.RightIndex(1n+quota,11n,id,before,Digits.subtract_at(1n+quota,id,before,0n)),
  ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table),
  exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table)),
  checked: Table.Counted(n,table)) ->
  {Dense.decode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},Digits.subtract_at(1n+quota,id,before,0n)) ==
    Dense.lift(Word(n),Codec.select(n,table,Nat.sub(Values.value(1n+quota,id),Values.value(1n+quota,before)))) : Dense.Outcome<Word(n)>}:
  (same,ok) = translated
  +base : Nat = 1n+quota
  +local = Digits.subtract_at(base,id,before,0n)
  +index = Values.value(base,local)
  +scalar = Nat.sub(Values.value(base,id),Values.value(base,before))
  Equal.trans(Dense.Outcome<Word(n)>,Dense.decode_with_at(~count,~weight,base,n,Dense.Plan{key,fuel,cursor},local),
    Dense.lift(Word(n),Codec.select(n,table,index)),Dense.lift(Word(n),Codec.select(n,table,scalar)),
    Select.codec_roof_dense_decode_exact(~count,~weight,quota,n,key,fuel,cursor,table,local,exact,ready,checked,ok),
    Equal.cong(Nat,Dense.Outcome<Word(n)>,k => Dense.lift(Word(n),Codec.select(n,table,k)),index,scalar,same))

def picked_decode(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +quota: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+cursor: Dense.Cursor,+table: Codec.Table<n>,
  +id: Digits.Number,+before: Digits.Number,below: Bool,
  order: {Nat.is_lt(Values.value(1n+quota,id),Values.value(1n+quota,before)) == below : Bool},
  id_ok: Sub.Valid(1n+quota,11n,id),offset_ok: Sub.Valid(1n+quota,11n,before),
  ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table),
  exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table)),
  checked: Table.Counted(n,table)) ->
  {Slice.decode_from(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},id,before,Bool.not(below)) ==
    Laws.select_interval(n,table,below,Values.value(1n+quota,id),Values.value(1n+quota,before)) : Dense.Outcome<Word(n)>}:
  match below:
    case True{}: {==}
    case False{}:
      decode_translated(~count,~weight,quota,n,key,fuel,cursor,table,id,before,
        Route.shifted_index(quota,11n,id,before,id_ok,offset_ok,order),ready,exact,checked)

def Laws.codec_roof_slice_decode_exact(count,weight,quota,n,entry,slice,id,resolved,counted,id_ok,offset_ok):
  Prefix.At{+base_id,+suffix} = entry
  Slice.Slice{Dense.Plan{+key,+fuel,+cursor},+before} = slice
  (delta,(ready,exact)) = resolved
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +index = Values.value(base,id)
  +lo = Values.value(base,before)
  +below = Nat.is_lt(index,lo)
  +same = Equal.cong(Cmp,Bool,Cmp.is_lt,Digits.cmp(id,before),Nat.cmp(index,lo),
    Values.codec_digits_compare_exact(quota,11n,id,before,id_ok,offset_ok))
  %Equal.sym(Bool,Digits.valid_through_at(base,11n,id),True{},id_ok) :
    {Slice.decode_from(~count,~weight,base,n,plan,id,before,Bool.and(_,Bool.not(Digits.lt(id,before)))) ==
      Laws.select_interval(n,suffix,Nat.is_lt(index,base_id),index,base_id) : Dense.Outcome<Word(n)>}
  %Equal.sym(Bool,Digits.lt(id,before),below,same) :
    {Slice.decode_from(~count,~weight,base,n,plan,id,before,Bool.not(_)) ==
      Laws.select_interval(n,suffix,Nat.is_lt(index,base_id),index,base_id) : Dense.Outcome<Word(n)>}
  %delta :
    {Slice.decode_from(~count,~weight,base,n,plan,id,before,Bool.not(below)) ==
      Laws.select_interval(n,suffix,Nat.is_lt(index,_),index,_) : Dense.Outcome<Word(n)>}
  picked_decode(~count,~weight,quota,n,key,fuel,cursor,suffix,id,before,below,{==},id_ok,offset_ok,ready,exact,counted)
