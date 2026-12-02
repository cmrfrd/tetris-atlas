import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Sparse
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDense.bend as Intervals
import ./CodecRoofDenseLaws.bend as IntervalLaws
import ./CodecRoofDenseRank.bend as RankProof
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecRoofRankLaws.bend as Laws
import ./CodecRoofDenseBudget.bend as BudgetProof
import ./CodecRoofDenseBudgetLaws.bend as Budget
import ./CodecDigitAddition.bend as Add
import ./CodecDigitSubtract.bend as Sub
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWide.bend as NatOrder

def Laws.codec_roof_sparse_shift_exact(quota,all,loss,offset,kept,removed,all_ok,loss_ok):
  +base : Nat = 1n+quota
  +guard = Intervals.canonical(base,loss,removed,loss_ok)
  +fits = Intervals.bound_order(quota,all,loss,Nat.add(kept,removed),removed,all_ok,loss_ok,NatOrder.le_right_term(kept,removed))
  +shift = Digits.add_at(base,offset,Dense.kept(base,Dense.Mass{all,loss}))
  %Equal.sym(Bool,Digits.valid_through_at(base,11n,loss),True{},guard) :
    {Sparse.add_kept(base,all,loss,offset,Bool.and(_,Bool.not(Digits.lt(all,loss)))) ==
      Dense.Found{shift} : Dense.Outcome<Digits.Number>}
  %Equal.sym(Bool,Digits.lt(all,loss),False{},fits) :
    {Sparse.add_kept(base,all,loss,offset,Bool.not(_)) == Dense.Found{shift} : Dense.Outcome<Digits.Number>}
  {==}

def leaf(~count: Dense.Counter(),+base: Nat,+key: Catalog.Key,+fuel: Nat,+rev: +List<Bool>,+offset: Digits.Number,
  accepted: Bool, retained: Bool, proof: Laws.Leaf(~count,key,fuel,rev,accepted,retained)) ->
  {Rank.value(base,Sparse.finish(~count,key,fuel,rev,offset,accepted)) ==
    Dense.lift(Nat,Codec.offset(Values.value(base,offset),Codec.leaf_rank(retained))) : Dense.Outcome<Nat>}:
  match accepted retained:
    case False{} False{}: {==}
    case False{} True{}:
      Empty.absurd({Dense.Missing{} == Dense.Found{Nat.add(Values.value(base,offset),0n)} : Dense.Outcome<Nat>},proof)
    case True{} False{}:
      %Equal.sym(Upper.Receipt,Dense.query(~count,key,rev,fuel,False{}),Upper.Exact{Digits.NumberDigit{1n,Digits.NumberZero{}}},proof) :
        {Rank.value(base,Sparse.accept_leaf(offset,_)) == Dense.Missing{} : Dense.Outcome<Nat>}
      {==}
    case True{} True{}:
      %Equal.sym(Upper.Receipt,Dense.query(~count,key,rev,fuel,False{}),Upper.Exact{Digits.NumberZero{}},proof) :
        {Rank.value(base,Sparse.accept_leaf(offset,_)) == Dense.Found{Nat.add(Values.value(base,offset),0n)} : Dense.Outcome<Nat>}
      %Equal.sym(Nat,Nat.add(Values.value(base,offset),0n),Values.value(base,offset),A.add_zero(Values.value(base,offset))) : {Dense.Found{Values.value(base,offset)} == Dense.Found{_} : Dense.Outcome<Nat>}
      {==}

def Laws.codec_roof_sparse_rank_exact(count,weight,quota,n,key,fuel,cursor,rev,table,word,offset,ready):
  match n table word:
    case 0n Codec.Table{_,retained} WNil{}:
      leaf(~count,1n+quota,key,fuel,rev,offset,Sweep.accepts(cursor),retained,ready)
    case 1n+k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},tail}:
      Laws.codec_roof_sparse_rank_exact(~count,~weight,quota,k,key,fuel,Sweep.step(k,cursor,False{}),Con{False{},rev},zero,tail,offset,ready)
    case 1n++k Codec.Table{_,Codec.Fork{+zero,+one}} WCon{True{},+tail}:
      (+removed,(+loss,(found,(+all_ok,(+loss_ok,later))))) = ready
      +base : Nat = 1n+quota
      +all = weight(k,Sweep.step(k,cursor,False{}))
      +kept = Codec.count(k,zero)
      +query = Dense.query(~count,key,Con{False{},rev},fuel,Digits.is_zero(all))
      +next = Sweep.step(k,cursor,True{})
      +seen : +List<Bool> = Con{True{},rev}
      +more = Codec.rank(k,one,tail)
      +first = Values.value(base,offset)
      +shift = Dense.kept(base,Dense.Mass{all,loss})
      +index = Digits.add_at(base,offset,shift)
      %Equal.sym(Upper.Receipt,query,Upper.Exact{loss},found) :
        {Rank.value(base,Dense.bind(Digits.Number,Digits.Number,Sparse.shift(base,all,offset,_),
          i => Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,i))) ==
          Dense.lift(Nat,Codec.offset(first,Codec.offset(kept,more))) : Dense.Outcome<Nat>}
      %Equal.sym(Dense.Outcome<Digits.Number>,Sparse.shift(base,all,offset,Upper.Exact{loss}),Dense.Found{index},
        Laws.codec_roof_sparse_shift_exact(quota,all,loss,offset,kept,removed,all_ok,loss_ok)) :
        {Rank.value(base,Dense.bind(Digits.Number,Digits.Number,_,i => Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,i))) ==
          Dense.lift(Nat,Codec.offset(first,Codec.offset(kept,more))) : Dense.Outcome<Nat>}
      RankProof.join_right(quota,offset,shift,kept,more,Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,index),
        IntervalLaws.codec_roof_dense_kept_exact(quota,all,loss,kept,removed,all_ok,loss_ok),
        Laws.codec_roof_sparse_rank_exact(~count,~weight,quota,k,key,fuel,next,seen,one,tail,index,later))

def Laws.codec_roof_sparse_encode_exact(count,weight,quota,n,cap,prefix,fuel,table,word,fits,ready):
  +base : Nat = 1n+quota
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +valid = Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n)
  +walk = Sparse.rank_at(~count,~weight,base,n,key,fuel,Sparse.root(key,prefix),List.reverse(&2,Bool,prefix),word,Digits.NumberZero{})
  +rank = Codec.rank(n,table,word)
  %Equal.sym(Bool,valid,True{},fits) :
    {Rank.value(base,Sparse.encode_if(~count,~weight,base,n,key,prefix,fuel,word,_)) ==
      Dense.lift(Nat,rank) : Dense.Outcome<Nat>}
  Equal.trans(Dense.Outcome<Nat>,Rank.value(base,walk),Dense.lift(Nat,Codec.offset(0n,rank)),Dense.lift(Nat,rank),
    Laws.codec_roof_sparse_rank_exact(~count,~weight,quota,n,key,fuel,Sparse.root(key,prefix),List.reverse(&2,Bool,prefix),
      table,word,Digits.NumberZero{},ready),RankProof.lift_zero(rank))

def receipt_valid(+base: Nat,+digits: Nat,+offset: Digits.Number,receipt: Upper.Receipt,
  offset_ok: Sub.Valid(base,digits,offset)) -> Budget.Valid(base,digits,Sparse.accept_leaf(offset,receipt)):
  match receipt:
    case Upper.Exact{Digits.NumberZero{}}: offset_ok
    case Upper.Exact{Digits.NumberDigit{1n,Digits.NumberZero{}}}: Unit{}
    case Upper.Exact{Digits.NumberDigit{0n,_}}: Unit{}
    case Upper.Exact{Digits.NumberDigit{2n+_,_}}: Unit{}
    case Upper.Exact{Digits.NumberDigit{1n,Digits.NumberDigit{_,_}}}: Unit{}
    case Upper.Deferred{}: Unit{}
    case Upper.Unsupported{}: Unit{}

def finish_valid(~count: Dense.Counter(),+base: Nat,+digits: Nat,+key: Catalog.Key,+fuel: Nat,+rev: +List<Bool>,
  +offset: Digits.Number,valid: Bool,offset_ok: Sub.Valid(base,digits,offset)) ->
  Budget.Valid(base,digits,Sparse.finish(~count,key,fuel,rev,offset,valid)):
  match valid:
    case False{}: Unit{}
    case True{}: receipt_valid(base,digits,offset,Dense.query(~count,key,rev,fuel,False{}),offset_ok)

def Laws.codec_roof_sparse_rank_wide_budget(count,weight,quota,n,extra,key,fuel,cursor,rev,table,word,offset,enough,offset_ok,ready):
  match n table word:
    case 0n Codec.Table{_,_} WNil{}:
      finish_valid(~count,1n+quota,12n+extra,key,fuel,rev,offset,Sweep.accepts(cursor),
        Add.extend(1n+quota,11n+extra,offset,offset_ok))
    case 1n++k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},+tail}:
      +base : Nat = 1n+quota
      +next = Sweep.step(k,cursor,False{})
      +seen : +List<Bool> = Con{False{},rev}
      %A.add_succ(k,11n+extra) :
        Budget.Valid(base,1n+_,Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,offset))
      Laws.codec_roof_sparse_rank_wide_budget(~count,~weight,quota,k,1n+extra,key,fuel,next,seen,zero,tail,offset,enough,
        Add.extend(base,11n+extra,offset,offset_ok),ready)
    case 1n++k Codec.Table{_,Codec.Fork{+zero,one}} WCon{True{},+tail}:
      (+removed,(+loss,(found,(+all_ok,(+loss_ok,later))))) = ready
      +base : Nat = 1n+quota
      +all = weight(k,Sweep.step(k,cursor,False{}))
      +kept = Codec.count(k,zero)
      +query = Dense.query(~count,key,Con{False{},rev},fuel,Digits.is_zero(all))
      +next = Sweep.step(k,cursor,True{})
      +seen : +List<Bool> = Con{True{},rev}
      +shift = Dense.kept(base,Dense.Mass{all,loss})
      +index = Digits.add_at(base,offset,shift)
      +digits : Nat = 1n+Nat.add(1n+k,11n+extra)
      %Equal.sym(Upper.Receipt,query,Upper.Exact{loss},found) :
        Budget.Valid(base,digits,Dense.bind(Digits.Number,Digits.Number,Sparse.shift(base,all,offset,_),
          i => Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,i)))
      %Equal.sym(Dense.Outcome<Digits.Number>,Sparse.shift(base,all,offset,Upper.Exact{loss}),Dense.Found{index},
        Laws.codec_roof_sparse_shift_exact(quota,all,loss,offset,kept,removed,all_ok,loss_ok)) :
        Budget.Valid(base,digits,Dense.bind(Digits.Number,Digits.Number,_,i => Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,i)))
      %A.add_succ(k,11n+extra) :
        Budget.Valid(base,1n+_,Sparse.rank_at(~count,~weight,base,k,key,fuel,next,seen,tail,index))
      +weight_ok = IntervalLaws.codec_roof_dense_kept_exact(quota,all,loss,kept,removed,all_ok,loss_ok)
      Laws.codec_roof_sparse_rank_wide_budget(~count,~weight,quota,k,1n+extra,key,fuel,next,seen,one,tail,index,enough,
        BudgetProof.add_offset(quota,extra,offset,shift,enough,offset_ok,Intervals.canonical(base,shift,kept,weight_ok)),later)

def Laws.codec_roof_sparse_encode_budget(count,weight,quota,n,cap,prefix,fuel,table,word,capacity,enough,fits,ready,counted,exact):
  +base : Nat = 1n+quota
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +cursor = Sparse.root(key,prefix)
  +rev = List.reverse(&2,Bool,prefix)
  +valid = Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n)
  +result = Sparse.rank_at(~count,~weight,base,n,key,fuel,cursor,rev,word,Digits.NumberZero{})
  +ref = Codec.rank(n,table,word)
  %Equal.sym(Bool,valid,True{},fits) : Budget.Valid(base,11n,Sparse.encode_if(~count,~weight,base,n,key,prefix,fuel,word,_))
  BudgetProof.canonical_result(quota,n,table,word,capacity,result,exact,counted,
    Laws.codec_roof_sparse_rank_wide_budget(~count,~weight,quota,n,0n,key,fuel,cursor,rev,table,word,
      Digits.NumberZero{},enough,Sub.zero_valid(base,11n),ready),
    Equal.trans(Dense.Outcome<Nat>,Rank.value(base,result),Dense.lift(Nat,Codec.offset(0n,ref)),Dense.lift(Nat,ref),
      Laws.codec_roof_sparse_rank_exact(~count,~weight,quota,n,key,fuel,cursor,rev,table,word,Digits.NumberZero{},ready),
      RankProof.lift_zero(ref)))
