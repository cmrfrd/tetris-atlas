import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSelect.bend as Sparse
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./BoardCodecLaws.bend as Table
import ./CodecRoofDenseBudget.bend as Budget
import ./CodecDigitSubtract.bend as Sub
import ./CodecRoofDenseLaws.bend as Interval
import ./CodecRoofDenseSelect.bend as DenseProof
import ./CodecRoofRank.bend as RankProof
import ./CodecRoofRankLaws.bend as RankLaws
import ./CodecRoofDenseRankLaws.bend as ValuesRank
import ./CodecRoofSelectLaws.bend as Laws
import ./CodecWideSelect.bend as SelectProof
import ./CodecWideSelectLaws.bend as Wide

def leaf_zero(~count: Dense.Counter(),+key: Catalog.Key,+fuel: Nat,+rev: +List<Bool>,admitted: Bool,retained: Bool,
  ready: RankLaws.Leaf(~count,key,fuel,rev,admitted,retained)) ->
  {Sparse.leaf(~count,key,fuel,rev,admitted,Digits.NumberZero{}) ==
    Dense.lift(Word(0n),Codec.leaf_select(retained,0n)) : Dense.Outcome<Word(0n)>}:
  match admitted retained:
    case False{} False{}: {==}
    case False{} True{}: Empty.absurd({Dense.Missing{} == Dense.Found{WNil{}} : Dense.Outcome<Word(0n)>},ready)
    case True{} False{}:
      %Equal.sym(Upper.Receipt,Dense.query(~count,key,rev,fuel,False{}),Upper.Exact{Digits.NumberDigit{1n,Digits.NumberZero{}}},ready) :
        {Dense.bind(Digits.Number,Word(0n),Rank.accept_leaf(Digits.NumberZero{},_),_ => Dense.Found{WNil{}}) ==
          Dense.Missing{} : Dense.Outcome<Word(0n)>}
      {==}
    case True{} True{}:
      %Equal.sym(Upper.Receipt,Dense.query(~count,key,rev,fuel,False{}),Upper.Exact{Digits.NumberZero{}},ready) :
        {Dense.bind(Digits.Number,Word(0n),Rank.accept_leaf(Digits.NumberZero{},_),_ => Dense.Found{WNil{}}) ==
          Dense.Found{WNil{}} : Dense.Outcome<Word(0n)>}
      {==}

def leaf(~count: Dense.Counter(),+quota: Nat,+key: Catalog.Key,+fuel: Nat,+rev: +List<Bool>,+admit: Bool,+retained: Bool,
  id: Digits.Number, id_ok: Sub.Valid(1n+quota,11n,id),ready: RankLaws.Leaf(~count,key,fuel,rev,admit,retained)) ->
  {Sparse.leaf(~count,key,fuel,rev,admit,id) ==
    Dense.lift(Word(0n),Codec.leaf_select(retained,Values.value(1n+quota,id))) : Dense.Outcome<Word(0n)>}:
  match id:
    case Digits.NumberZero{}: leaf_zero(~count,key,fuel,rev,admit,retained,ready)
    case Digits.NumberDigit{_,_}:
      Equal.cong(Maybe<&2,Word(0n)>,Dense.Outcome<Word(0n)>,out => Dense.lift(Word(0n),out),None{},
        Codec.leaf_select(retained,Values.value(1n+quota,id)),SelectProof.leaf(quota,11n,retained,id,id_ok))

def left(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,+quota: Nat,+n: Nat,
  +key: Catalog.Key,+fuel: Nat,+cursor: Sweep.Cursor,+rev: +List<Bool>,+table: Codec.Table<n>,loss: Digits.Number,
  +id: Digits.Number,-read: Digits.Number -> Dense.Outcome<Word(n)>,id_ok: Sub.Valid(1n+quota,11n,id),
  ready: Laws.Ready(~count,~weight,Digits.is_zero(loss),1n+quota,n,key,fuel,cursor,rev,table),
  resume: Laws.Ready(~count,~weight,False{},1n+quota,n,key,fuel,cursor,rev,table) ->
    {read(id) == Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}) ->
  {Sparse.zero_path(~weight,1n+quota,n,cursor,loss,id,read) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}:
  match loss:
    case Digits.NumberZero{}: DenseProof.structural(~weight,quota,n,cursor,table,id,ready,id_ok)
    case Digits.NumberDigit{_,_}: resume(ready)

def zero_add(base: Nat,value: Digits.Number) -> {Digits.add_at(base,Digits.NumberZero{},value) == value : Digits.Number}:
  match value:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{_,_}: {==}

def shift_zero(+quota: Nat,+all: Digits.Number,+loss: Digits.Number,+kept: Nat,+removed: Nat,
  all_ok: Wide.Weight(1n+quota,11n,all,Nat.add(kept,removed)),loss_ok: Wide.Weight(1n+quota,11n,loss,removed)) ->
  {Rank.shift(1n+quota,all,Digits.NumberZero{},Upper.Exact{loss}) ==
    Dense.Found{Dense.kept(1n+quota,Dense.Mass{all,loss})} : Dense.Outcome<Digits.Number>}:
  +base : Nat = 1n+quota
  %zero_add(base,Dense.kept(base,Dense.Mass{all,loss})) :
    {Rank.shift(base,all,Digits.NumberZero{},Upper.Exact{loss}) == Dense.Found{_} : Dense.Outcome<Digits.Number>}
  RankLaws.codec_roof_sparse_shift_exact(quota,all,loss,Digits.NumberZero{},kept,removed,all_ok,loss_ok)

def Laws.codec_roof_sparse_select_exact(count,weight,quota,n,key,fuel,cursor,rev,table,id,id_ok,ready):
  match n table:
    case 0n Codec.Table{_,retained}:
      leaf(~count,quota,key,fuel,rev,Sweep.accepts(cursor),retained,id,id_ok,ready)
    case 1n++k Codec.Table{_,Codec.Fork{+zt,+ot}}:
      (+removed,(+loss,(found,(+all_ok,(+loss_ok,(z_ok,o_ok)))))) = ready
      +base : Nat = 1n+quota
      +z = Sweep.step(k,cursor,False{})
      +o = Sweep.step(k,cursor,True{})
      +rz : +List<Bool> = Con{False{},rev}
      +ro : +List<Bool> = Con{True{},rev}
      +all = weight(k,z)
      +query = Dense.query(~count,key,rz,fuel,Digits.is_zero(all))
      +kept = Codec.count(k,zt)
      +cut = Dense.kept(base,Dense.Mass{all,loss})
      -zread : Digits.Number -> Dense.Outcome<Word(k)> = i => Sparse.select_at(~count,~weight,base,k,key,fuel,z,rz,i)
      -oread : Digits.Number -> Dense.Outcome<Word(k)> = i => Sparse.select_at(~count,~weight,base,k,key,fuel,o,ro,i)
      -zgo : Digits.Number -> Dense.Outcome<Word(k)> = i => Sparse.zero_path(~weight,base,k,z,loss,i,zread)
      +ref = Codec.select(1n+k,Codec.fork(k,zt,ot),Values.value(base,id))
      %Equal.sym(Upper.Receipt,query,Upper.Exact{loss},found) :
        {Sparse.route(base,k,id,all,_,d => i => Sparse.zero_path(~weight,base,k,z,d,i,zread),oread) ==
          Dense.lift(Word(1n+k),ref) : Dense.Outcome<Word(1n+k)>}
      %Equal.sym(Dense.Outcome<Digits.Number>,Rank.shift(base,all,Digits.NumberZero{},Upper.Exact{loss}),Dense.Found{cut},
        shift_zero(quota,all,loss,kept,removed,all_ok,loss_ok)) :
        {Dense.bind(Digits.Number,Word(1n+k),_,value => Dense.choose_at(k,base,id,value,zgo,oread)) ==
          Dense.lift(Word(1n+k),ref) : Dense.Outcome<Word(1n+k)>}
      DenseProof.choose_counted(quota,k,id,cut,zt,ot,id_ok,
        Interval.codec_roof_dense_kept_exact(quota,all,loss,kept,removed,all_ok,loss_ok),zgo,oread,
        +i => +valid => left(~count,~weight,quota,k,key,fuel,z,rz,zt,loss,i,zread,valid,z_ok,
          child => Laws.codec_roof_sparse_select_exact(~count,~weight,quota,k,key,fuel,z,rz,zt,i,valid,child)),
        +i => valid => Laws.codec_roof_sparse_select_exact(~count,~weight,quota,k,key,fuel,o,ro,ot,i,valid,o_ok))

def Laws.codec_roof_sparse_decode_exact(count,weight,quota,n,cap,prefix,fuel,table,id,fits,id_ok,ready):
  +base : Nat = 1n+quota
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +shape = Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n)
  +canonical = Digits.valid_through_at(base,11n,id)
  +ref = Codec.select(n,table,Values.value(base,id))
  %Equal.sym(Bool,shape,True{},fits) :
    {Sparse.decode_if(~count,~weight,base,n,key,prefix,fuel,id,_,canonical) == Dense.lift(Word(n),ref) : Dense.Outcome<Word(n)>}
  %Equal.sym(Bool,canonical,True{},id_ok) :
    {Sparse.decode_if(~count,~weight,base,n,key,prefix,fuel,id,True{},_) == Dense.lift(Word(n),ref) : Dense.Outcome<Word(n)>}
  Laws.codec_roof_sparse_select_exact(~count,~weight,quota,n,key,fuel,Rank.root(key,prefix),List.reverse(&2,Bool,prefix),table,id,id_ok,ready)

def Laws.codec_roof_sparse_round_trip_word(count,weight,quota,n,cap,prefix,fuel,table,word,id,capacity,shared,encoded):
  (+enough,(+fits,(+rank_ready,(decode_ready,(+counted,exact))))) = shared
  +base : Nat = 1n+quota
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +value = Values.value(base,id)
  +ranked = Rank.encode_at(~count,~weight,base,n,key,prefix,fuel,word)
  +decoded = Sparse.decode_at(~count,~weight,base,n,key,prefix,fuel,id)
  +selected = Codec.select(n,table,value)
  id_ok = Budget.result_digits(base,ranked,id,encoded,RankLaws.codec_roof_sparse_encode_budget(~count,~weight,quota,n,cap,prefix,fuel,
    table,word,capacity,enough,fits,rank_ready,counted,exact))
  numeric = Budget.follows_rank(base,ranked,id,Codec.rank(n,table,word),encoded,
    RankLaws.codec_roof_sparse_encode_exact(~count,~weight,quota,n,cap,prefix,fuel,table,word,fits,rank_ready))
  eq = Budget.selects_word(n,table,word,value,Budget.checked_encoding(n,table,word,value,counted,numeric))
  Equal.trans(Dense.Outcome<Word(n)>,decoded,Dense.lift(Word(n),selected),Dense.Found{word},
    Laws.codec_roof_sparse_decode_exact(~count,~weight,quota,n,cap,prefix,fuel,table,id,fits,id_ok,decode_ready),
    Equal.cong(Maybe<&2,Word(n)>,Dense.Outcome<Word(n)>,out => Dense.lift(Word(n),out),selected,Some{word},eq))

def Laws.codec_roof_sparse_round_trip_id(count,weight,quota,n,cap,prefix,fuel,table,word,id,capacity,shared,id_ok,decoded):
  (enough,(+fits,(+rank_ready,(decode_ready,(+counted,exact))))) = shared
  +base : Nat = 1n+quota
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +value = Values.value(base,id)
  +ranked = Rank.encode_at(~count,~weight,base,n,key,prefix,fuel,word)
  +actual = Sparse.decode_at(~count,~weight,base,n,key,prefix,fuel,id)
  +selected = Codec.select(n,table,value)
  +ref = Codec.rank(n,table,word)
  evidence = Equal.trans(Dense.Outcome<Word(n)>,Dense.Found{word},actual,Dense.lift(Word(n),selected),
    Equal.sym(Dense.Outcome<Word(n)>,actual,Dense.Found{word},decoded),
    Laws.codec_roof_sparse_decode_exact(~count,~weight,quota,n,cap,prefix,fuel,table,id,fits,id_ok,decode_ready))
  decoded_ref = Budget.as_decoded(n,table,value,word,Budget.lifted_found(Word(n),selected,word,evidence),
    Table.board_codec_select_exact(n,table,value,counted))
  numeric = Equal.trans(Dense.Outcome<Nat>,ValuesRank.value(base,ranked),Dense.lift(Nat,ref),Dense.Found{value},
    RankLaws.codec_roof_sparse_encode_exact(~count,~weight,quota,n,cap,prefix,fuel,table,word,fits,rank_ready),
    Equal.cong(Maybe<&2,Nat>,Dense.Outcome<Nat>,out => Dense.lift(Nat,out),ref,Some{value},Budget.returned_rank(n,table,value,word,decoded_ref)))
  Budget.exact_id(quota,id,ranked,RankLaws.codec_roof_sparse_encode_budget(~count,~weight,quota,n,cap,prefix,fuel,
    table,word,capacity,enough,fits,rank_ready,counted,exact),id_ok,numeric)

def Laws.codec_roof_sparse_decode_bad_id(count,weight,base,n,cap,prefix,fuel,id,fits,malformed):
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +shape = Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n)
  +canonical = Digits.valid_through_at(base,11n,id)
  %Equal.sym(Bool,shape,True{},fits) :
    {Sparse.decode_if(~count,~weight,base,n,key,prefix,fuel,id,_,canonical) == Dense.Missing{} : Dense.Outcome<Word(n)>}
  %Equal.sym(Bool,canonical,False{},malformed) :
    {Sparse.decode_if(~count,~weight,base,n,key,prefix,fuel,id,True{},_) == Dense.Missing{} : Dense.Outcome<Word(n)>}
  {==}
