import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Native
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Ref
import ./BoardCodecLaws.bend as Table
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDense.bend as SplitProofs
import ./CodecRoofDenseLaws.bend as Split
import ./CodecRoofDenseSelectLaws.bend as Laws
import ./CodecWideRoute.bend as Route
import ./CodecWideSelect.bend as Select
import ./CodecWideSelectLaws.bend as Wide

def lift_prepend(+n: Nat, +bit: Bool, word: Maybe<&2,Word(n)>) ->
  {Dense.prepend(n,bit,Dense.lift(Word(n),word)) ==
    Dense.lift(Word(1n+n),Codec.prepend(n,bit,word)) : Dense.Outcome<Word(1n+n)>}:
  match word:
    case None{}: {==}
    case Some{_}: {==}

def attach(+n: Nat, +bit: Bool, -native: Dense.Outcome<Word(n)>, +reference: Maybe<&2,Word(n)>,
  exact: {native == Dense.lift(Word(n),reference) : Dense.Outcome<Word(n)>}) ->
  {Dense.prepend(n,bit,native) == Dense.lift(Word(1n+n),Codec.prepend(n,bit,reference)) : Dense.Outcome<Word(1n+n)>}:
  %Equal.sym(Dense.Outcome<Word(n)>,native,Dense.lift(Word(n),reference),exact) :
    {Dense.prepend(n,bit,_) == Dense.lift(Word(1n+n),Codec.prepend(n,bit,reference)) : Dense.Outcome<Word(1n+n)>}
  lift_prepend(n,bit,reference)

def shifted(+quota: Nat, +n: Nat, +id: Digits.Number, +left: Digits.Number,
  -one: Digits.Number -> Dense.Outcome<Word(n)>, scalar: Nat -> Maybe<&2,Word(n)>,
  exact: @+i: Digits.Number -> Sub.Valid(1n+quota,11n,i) ->
    {one(i) == Dense.lift(Word(n),scalar(Values.value(1n+quota,i))) : Dense.Outcome<Word(n)>},
  shift: Route.RightIndex(1n+quota,11n,id,left,Digits.subtract_at(1n+quota,id,left,0n))) ->
  {Dense.prepend(n,True{},one(Digits.subtract_at(1n+quota,id,left,0n))) ==
    Dense.lift(Word(1n+n),Codec.prepend(n,True{},scalar(Nat.sub(Values.value(1n+quota,id),Values.value(1n+quota,left))))) :
      Dense.Outcome<Word(1n+n)>}:
  (value,valid) = shift
  +base : Nat = 1n+quota
  +out = Digits.subtract_at(base,id,left,0n)
  %value : {Dense.prepend(n,True{},one(out)) ==
    Dense.lift(Word(1n+n),Codec.prepend(n,True{},scalar(_))) : Dense.Outcome<Word(1n+n)>}
  attach(n,True{},one(out),scalar(Values.value(base,out)),exact(out,valid))

def choose_branch(+inside: Bool, +quota: Nat, +n: Nat, +id: Digits.Number, +left: Digits.Number,
  id_ok: Sub.Valid(1n+quota,11n,id), left_ok: Sub.Valid(1n+quota,11n,left),
  same: {Nat.is_lt(Values.value(1n+quota,id),Values.value(1n+quota,left)) == inside : Bool},
  -zero: Digits.Number -> Dense.Outcome<Word(n)>, -one: Digits.Number -> Dense.Outcome<Word(n)>,
  scalar_zero: Nat -> Maybe<&2,Word(n)>, scalar_one: Nat -> Maybe<&2,Word(n)>,
  zero_exact: @+i: Digits.Number -> Sub.Valid(1n+quota,11n,i) ->
    {zero(i) == Dense.lift(Word(n),scalar_zero(Values.value(1n+quota,i))) : Dense.Outcome<Word(n)>},
  one_exact: @+i: Digits.Number -> Sub.Valid(1n+quota,11n,i) ->
    {one(i) == Dense.lift(Word(n),scalar_one(Values.value(1n+quota,i))) : Dense.Outcome<Word(n)>}) ->
  {Dense.choose_branch(n,1n+quota,inside,id,left,zero,one) ==
    Dense.lift(Word(1n+n),Codec.select_branch(n,
      Codec.route_if(inside,Values.value(1n+quota,left),Values.value(1n+quota,id)),scalar_zero,scalar_one)) : Dense.Outcome<Word(1n+n)>}:
  match inside:
    case True{}: attach(n,False{},zero(id),scalar_zero(Values.value(1n+quota,id)),zero_exact(id,id_ok))
    case False{}: shifted(quota,n,id,left,one,scalar_one,one_exact,Route.shifted_index(quota,11n,id,left,id_ok,left_ok,same))

def choose_counted(+quota: Nat, +n: Nat, +id: Digits.Number, +left: Digits.Number, +zt: Codec.Table<n>, +ot: Codec.Table<n>,
  +id_ok: Sub.Valid(1n+quota,11n,id), kept_left: Wide.Weight(1n+quota,11n,left,Codec.count(n,zt)),
  -zero: Digits.Number -> Dense.Outcome<Word(n)>, -one: Digits.Number -> Dense.Outcome<Word(n)>,
  zero_exact: @+i: Digits.Number -> Sub.Valid(1n+quota,11n,i) ->
    {zero(i) == Dense.lift(Word(n),Codec.select(n,zt,Values.value(1n+quota,i))) : Dense.Outcome<Word(n)>},
  one_exact: @+i: Digits.Number -> Sub.Valid(1n+quota,11n,i) ->
    {one(i) == Dense.lift(Word(n),Codec.select(n,ot,Values.value(1n+quota,i))) : Dense.Outcome<Word(n)>}) ->
  {Dense.choose_at(n,1n+quota,id,left,zero,one) ==
    Dense.lift(Word(1n+n),Codec.select(1n+n,Codec.fork(n,zt,ot),Values.value(1n+quota,id))) : Dense.Outcome<Word(1n+n)>}:
  (exact,+left_ok) = kept_left
  +base : Nat = 1n+quota
  +i = Values.value(base,id)
  +l = Values.value(base,left)
  +comp = Equal.cong(Cmp,Bool,result => Cmp.is_lt(result),Digits.cmp(id,left),Nat.cmp(i,l),
    Values.codec_digits_compare_exact(quota,11n,id,left,id_ok,left_ok))
  %exact :
    {Dense.choose_at(n,base,id,left,zero,one) ==
      Dense.lift(Word(1n+n),Codec.select_branch(n,Codec.route(_,i),v => Codec.select(n,zt,v),v => Codec.select(n,ot,v))) :
        Dense.Outcome<Word(1n+n)>}
  %Equal.sym(Bool,Digits.lt(id,left),Nat.is_lt(i,l),comp) :
    {Dense.choose_branch(n,base,_,id,left,zero,one) ==
      Dense.lift(Word(1n+n),Codec.select_branch(n,Codec.route(l,i),v => Codec.select(n,zt,v),v => Codec.select(n,ot,v))) :
        Dense.Outcome<Word(1n+n)>}
  choose_branch(Nat.is_lt(i,l),quota,n,id,left,id_ok,left_ok,{==},zero,one,
    v => Codec.select(n,zt,v),v => Codec.select(n,ot,v),zero_exact,one_exact)

def structural(~weight: Nat -> Sweep.Cursor -> Digits.Number, +quota: Nat, +n: Nat, +cursor: Sweep.Cursor,
  +table: Codec.Table<n>, +id: Digits.Number, ready: Wide.Ready(~weight,1n+quota,11n,n,cursor,table),
  id_ok: Sub.Valid(1n+quota,11n,id)) ->
  {Dense.lift(Word(n),Native.select_at(~weight,1n+quota,n,cursor,id)) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}:
  +base : Nat = 1n+quota
  Equal.cong(Maybe<&2,Word(n)>,Dense.Outcome<Word(n)>,word => Dense.lift(Word(n),word),
    Native.select_at(~weight,base,n,cursor,id),Codec.select(n,table,Values.value(base,id)),
    Wide.codec_wide_select_exact(~weight,quota,11n,n,cursor,table,id,ready,id_ok))

def Laws.codec_roof_dense_select_ready(count,weight,quota,n,key,fuel,cursor,table,id,ready,id_ok):
  match n cursor table:
    case 0n Dense.Cursor{+current,_,Dense.Mass{_,Digits.NumberZero{}}} Codec.Table{_,_}:
      structural(~weight,quota,0n,current,table,id,ready,id_ok)
    case 1n+k Dense.Cursor{+current,_,Dense.Mass{_,Digits.NumberZero{}}} Codec.Table{_,Codec.Fork{_,_}}:
      structural(~weight,quota,1n+k,current,table,id,ready,id_ok)
    case 0n Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberDigit{_,_}}} Codec.Table{_,accept}:
      %Equal.sym(Bool,accept,False{},ready) :
        {Dense.Missing{} == Dense.lift(Word(0n),Codec.leaf_select(_,Values.value(1n+quota,id))) : Dense.Outcome<Word(0n)>}
      {==}
    case 1n++k Dense.Cursor{+structural,+reversed,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}} Codec.Table{_,Codec.Fork{+zero,+one}}:
      (+l,(+r,(found,(left_weight,(z_ready,o_ready))))) = ready
      +base : Nat = 1n+quota
      +zc = Sweep.step(k,structural,False{})
      +oc = Sweep.step(k,structural,True{})
      +zl : Dense.Cursor = Dense.Cursor{zc,Con{False{},reversed},l}
      +or : Dense.Cursor = Dense.Cursor{oc,Con{True{},reversed},r}
      +kept = Dense.kept(base,l)
      +parts : Dense.Fork = Dense.Fork{l,r}
      +query = Dense.children_at(~count,~weight,base,k,key,fuel,zc,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}})
      %Equal.sym(Dense.Outcome<Dense.Fork>,query,Dense.Found{parts},found) :
        {Dense.bind(Dense.Fork,Word(1n+k),_,
          +fork => Dense.select_fork(k,base,id,fork,
            mass => i => Dense.select_at(~count,~weight,base,k,key,fuel,Dense.Cursor{zc,Con{False{},reversed},mass},i),
            mass => i => Dense.select_at(~count,~weight,base,k,key,fuel,Dense.Cursor{oc,Con{True{},reversed},mass},i))) ==
          Dense.lift(Word(1n+k),Codec.select(1n+k,Codec.fork(k,zero,one),Values.value(base,id))) : Dense.Outcome<Word(1n+k)>}
      choose_counted(quota,k,id,kept,zero,one,id_ok,left_weight,
        i => Dense.select_at(~count,~weight,base,k,key,fuel,zl,i),
        i => Dense.select_at(~count,~weight,base,k,key,fuel,or,i),
        +i => ok => Laws.codec_roof_dense_select_ready(~count,~weight,quota,k,key,fuel,zl,zero,i,z_ready,ok),
        +i => ok => Laws.codec_roof_dense_select_ready(~count,~weight,quota,k,key,fuel,or,one,i,o_ready,ok))

def outside(+n: Nat, +table: Codec.Table<n>, +value: Nat, result: Maybe<&2,Word(n)>,
  proof: Table.Decoding(n,table,value,result), out: {Nat.is_lt(value,Codec.count(n,table)) == False{} : Bool}) ->
  {Dense.Missing{} == Dense.lift(Word(n),result) : Dense.Outcome<Word(n)>}:
  match result:
    case None{}: {==}
    case Some{_}:
      (inside,_) = proof
      +ok = Nat.is_lt(value,Codec.count(n,table))
      Empty.absurd({Dense.Missing{} == Dense.lift(Word(n),result) : Dense.Outcome<Word(n)>},
        A.false_true(Equal.trans(Bool,False{},ok,True{},Equal.sym(Bool,ok,False{},out),inside)))

def guarded(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat, +n: Nat, +key: Catalog.Key, +fuel: Nat, +cursor: Dense.Cursor, +table: Codec.Table<n>, +id: Digits.Number,
  inside: Bool, out: {Nat.is_lt(Values.value(base,id),Codec.count(n,table)) == inside : Bool},
  counted: Table.Counted(n,table),
  walk: {Dense.select_at(~count,~weight,base,n,key,fuel,cursor,id) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(base,id))) : Dense.Outcome<Word(n)>}) ->
  {Dense.decode_at_if(~count,~weight,base,n,Dense.Plan{key,fuel,cursor},id,inside) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(base,id))) : Dense.Outcome<Word(n)>}:
  match inside:
    case True{}: walk
    case False{}:
      +value = Values.value(base,id)
      outside(n,table,value,Codec.select(n,table,value),Table.board_codec_select_exact(n,table,value,counted),out)

def Laws.codec_roof_dense_decode_exact(count,weight,quota,n,key,fuel,cursor,table,id,exact,ready,counted,id_ok):
  (size,canonical) = exact
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +cap = Dense.capacity_at(base,n,plan)
  +value = Values.value(base,id)
  +i = Nat.is_lt(value,Codec.count(n,table))
  +cmp = Equal.cong(Cmp,Bool,result => Cmp.is_lt(result),Digits.cmp(id,cap),Nat.cmp(value,Values.value(base,cap)),
    Values.codec_digits_compare_exact(quota,11n,id,cap,id_ok,canonical))
  +lt = Equal.trans(Bool,Digits.lt(id,cap),Nat.is_lt(value,Values.value(base,cap)),i,cmp,
    Equal.cong(Nat,Bool,lim => Nat.is_lt(value,lim),Values.value(base,cap),Codec.count(n,table),size))
  %Equal.sym(Bool,Digits.valid_through_at(base,11n,id),True{},id_ok) :
    {Dense.decode_at_if(~count,~weight,base,n,plan,id,Bool.and(_,Digits.lt(id,cap))) ==
      Dense.lift(Word(n),Codec.select(n,table,value)) : Dense.Outcome<Word(n)>}
  %Equal.sym(Bool,Digits.lt(id,cap),i,lt) :
    {Dense.decode_at_if(~count,~weight,base,n,plan,id,_) ==
      Dense.lift(Word(n),Codec.select(n,table,value)) : Dense.Outcome<Word(n)>}
  guarded(~count,~weight,base,n,key,fuel,cursor,table,id,i,{==},counted,
    Laws.codec_roof_dense_select_ready(~count,~weight,quota,n,key,fuel,cursor,table,id,ready,id_ok))

def matched_receipt(-P: Type, +base: Nat, +whole: Dense.Mass, +left: Digits.Number, +receipt: Upper.Receipt, +zdrop: Digits.Number,
  +fork: Dense.Fork,
  exact: {receipt == Upper.Exact{zdrop} : Upper.Receipt},
  split: {Dense.split_at(base,whole,left,Upper.Exact{zdrop}) == Dense.Found{fork} : Dense.Outcome<Dense.Fork>} & P) ->
  {Dense.split_at(base,whole,left,receipt) == Dense.Found{fork} : Dense.Outcome<Dense.Fork>}:
  (found,_) = split
  %Equal.sym(Upper.Receipt,receipt,Upper.Exact{zdrop},exact) : {Dense.split_at(base,whole,left,_) == Dense.Found{fork} : Dense.Outcome<Dense.Fork>}
  found

def Laws.codec_roof_dense_ready_fork(count,weight,quota,key,fuel,n,cursor,reversed,all,low,high,zdrop,zt,ot,dz,dr,
  all_ok,loss_ok,zero_ok,zdrop_ok,receipt,ready_zero,ready_one):
  +base : Nat = 1n+quota
  +loss : Digits.Number = Digits.NumberDigit{low,high}
  +left = weight(n,Sweep.step(n,cursor,False{}))
  +zero : Dense.Mass = Dense.Mass{left,zdrop}
  +one : Dense.Mass = Dense.Mass{Digits.subtract_at(base,all,left,0n),Digits.subtract_at(base,loss,zdrop,0n)}
  +whole : Dense.Mass = Dense.Mass{all,loss}
  +fork : Dense.Fork = Dense.Fork{zero,one}
  +query = Dense.query(~count,key,Con{False{},reversed},fuel,Digits.is_zero(left))
  (zero,(one,(matched_receipt(
    Wide.Weight(base,11n,Digits.subtract_at(base,all,left,0n),Nat.add(Codec.count(n,ot),dr)) &
      Wide.Weight(base,11n,Digits.subtract_at(base,loss,zdrop,0n),dr),
    base,whole,left,query,zdrop,fork,receipt,
    Split.codec_roof_dense_split_exact(quota,all,loss,left,zdrop,Codec.count(n,zt),dz,Codec.count(n,ot),dr,
      all_ok,loss_ok,zero_ok,zdrop_ok)),
    (Split.codec_roof_dense_kept_exact(quota,left,zdrop,Codec.count(n,zt),dz,zero_ok,zdrop_ok),(ready_zero,ready_one)))))
