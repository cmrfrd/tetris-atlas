import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Native
import ./Arithmetic.bend as A
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseRankLaws.bend as Laws
import ./CodecRoofDenseSelect.bend as SelectProofs
import ./CodecWideRank.bend as Rank
import ./CodecWideRankLaws.bend as RankLaws
import ./CodecWideSelectLaws.bend as Wide

def lift_value(+base: Nat, rank: Maybe<&2,Digits.Number>) ->
  {Laws.value(base,Dense.lift(Digits.Number,rank)) == Dense.lift(Nat,RankLaws.value(base,rank)) : Dense.Outcome<Nat>}:
  match rank:
    case None{}: {==}
    case Some{_}: {==}

def structural(~weight: Nat -> Sweep.Cursor -> Digits.Number, +quota: Nat, +n: Nat, +cursor: Sweep.Cursor,
  +table: Codec.Table<n>, +word: Word(n), +offset: Digits.Number, ready: Wide.Ready(~weight,1n+quota,11n,n,cursor,table)) ->
  {Laws.value(1n+quota,Dense.lift(Digits.Number,Native.offset_at(1n+quota,offset,Native.rank_at(~weight,1n+quota,n,cursor,word)))) ==
    Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.rank(n,table,word))) : Dense.Outcome<Nat>}:
  +base : Nat = 1n+quota
  +rank = Native.rank_at(~weight,base,n,cursor,word)
  +ref = Codec.rank(n,table,word)
  +shift = Values.value(base,offset)
  +moved = Native.offset_at(base,offset,rank)
  %RankLaws.codec_wide_native_rank_value_exact(~weight,quota,11n,n,cursor,table,word,ready) :
    {Laws.value(base,Dense.lift(Digits.Number,moved)) == Dense.lift(Nat,Codec.offset(shift,_)) : Dense.Outcome<Nat>}
  Equal.trans(Dense.Outcome<Nat>,Laws.value(base,Dense.lift(Digits.Number,moved)),Dense.lift(Nat,RankLaws.value(base,moved)),
    Dense.lift(Nat,Codec.offset(shift,RankLaws.value(base,rank))),lift_value(base,moved),
    Equal.cong(Maybe<&2,Nat>,Dense.Outcome<Nat>,m => Dense.lift(Nat,m),RankLaws.value(base,moved),
      Codec.offset(shift,RankLaws.value(base,rank)),Rank.rank_offset(quota,offset,shift,rank,{==})))

def add_left_weight(+quota: Nat, +offset: Digits.Number, +left: Digits.Number, +count: Nat,
  exact: {Values.value(1n+quota,left) == count : Nat}) ->
  {Values.value(1n+quota,Digits.add_at(1n+quota,offset,left)) == Nat.add(Values.value(1n+quota,offset),count) : Nat}:
  +base : Nat = 1n+quota
  +a = Values.value(base,offset)
  +b = Values.value(base,left)
  Equal.trans(Nat,Values.value(base,Digits.add_at(base,offset,left)),Nat.add(a,b),Nat.add(a,count),
    Values.codec_digits_add_exact(quota,offset,left),Equal.cong(Nat,Nat,l => Nat.add(a,l),b,count,exact))

def offset_pair(+offset: Nat, +left: Nat, rest: Maybe<&2,Nat>) ->
  {Dense.lift(Nat,Codec.offset(Nat.add(offset,left),rest)) == Dense.lift(Nat,Codec.offset(offset,Codec.offset(left,rest))) :
    Dense.Outcome<Nat>}:
  match rest:
    case None{}: {==}
    case Some{+value}:
      Equal.cong(Nat,Dense.Outcome<Nat>,id => Dense.Found{id},Nat.add(Nat.add(offset,left),value),
        Nat.add(offset,Nat.add(left,value)),A.add_assoc(offset,left,value))

def join_right(+quota: Nat, +offset: Digits.Number, +left: Digits.Number, +count: Nat, +rank: Maybe<&2,Nat>,
  -actual: Dense.Outcome<Digits.Number>, weight: Wide.Weight(1n+quota,11n,left,count),
  tail: {Laws.value(1n+quota,actual) == Dense.lift(Nat,Codec.offset(Values.value(1n+quota,Digits.add_at(1n+quota,offset,left)),rank)) :
    Dense.Outcome<Nat>}) ->
  {Laws.value(1n+quota,actual) == Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.offset(count,rank))) :
    Dense.Outcome<Nat>}:
  (exact,_) = weight
  +base : Nat = 1n+quota
  +a = Values.value(base,offset)
  +s = Nat.add(a,count)
  +value = Values.value(base,Digits.add_at(base,offset,left))
  +middle = Dense.lift(Nat,Codec.offset(value,rank))
  +shift = Dense.lift(Nat,Codec.offset(s,rank))
  +target = Dense.lift(Nat,Codec.offset(a,Codec.offset(count,rank)))
  Equal.trans(Dense.Outcome<Nat>,Laws.value(base,actual),middle,target,tail,
    Equal.trans(Dense.Outcome<Nat>,middle,shift,target,
      Equal.cong(Nat,Dense.Outcome<Nat>,v => Dense.lift(Nat,Codec.offset(v,rank)),value,s,
        add_left_weight(quota,offset,left,count,exact)),offset_pair(a,count,rank)))

def branch(+quota: Nat, +n: Nat, +total: Nat, +cursor: Sweep.Cursor, +rev: +List<Bool>, +bit: Bool, +z: Dense.Mass, +o: Dense.Mass,
  +offset: Digits.Number, +word: Word(n), +zt: Codec.Table<n>, +ot: Codec.Table<n>,
  -visit: Dense.Cursor -> Digits.Number -> Dense.Outcome<Digits.Number>,
  left_weight: Wide.Weight(1n+quota,11n,Dense.kept(1n+quota,z),Codec.count(n,zt)),
  zero: {Laws.value(1n+quota,visit(Dense.Cursor{Sweep.step(n,cursor,False{}),Con{False{},rev},z},offset)) ==
    Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.rank(n,zt,word))) : Dense.Outcome<Nat>},
  one: {Laws.value(1n+quota,visit(Dense.Cursor{Sweep.step(n,cursor,True{}),Con{True{},rev},o},
    Digits.add_at(1n+quota,offset,Dense.kept(1n+quota,z)))) ==
      Dense.lift(Nat,Codec.offset(Values.value(1n+quota,Digits.add_at(1n+quota,offset,Dense.kept(1n+quota,z))),
        Codec.rank(n,ot,word))) : Dense.Outcome<Nat>}) ->
  {Laws.value(1n+quota,Dense.rank_fork(1n+quota,n,cursor,rev,bit,Dense.Fork{z,o},offset,visit)) ==
    Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.rank(1n+n,Codec.Table{total,Codec.Fork{zt,ot}},WCon{bit,word}))) :
      Dense.Outcome<Nat>}:
  match bit:
    case False{}: zero
    case True{}:
      +base : Nat = 1n+quota
      +left = Dense.kept(base,z)
      join_right(quota,offset,left,Codec.count(n,zt),Codec.rank(n,ot,word),
        visit(Dense.Cursor{Sweep.step(n,cursor,True{}),Con{True{},rev},o},Digits.add_at(base,offset,left)),left_weight,one)

def Laws.codec_roof_dense_rank_at_exact(count,weight,quota,n,key,fuel,cursor,table,word,offset,ready):
  match n cursor table word:
    case 0n Dense.Cursor{current,_,Dense.Mass{_,Digits.NumberZero{}}} Codec.Table{_,_} WNil{}:
      structural(~weight,quota,0n,current,table,WNil{},offset,ready)
    case 1n+k Dense.Cursor{current,_,Dense.Mass{_,Digits.NumberZero{}}} Codec.Table{_,Codec.Fork{_,_}} WCon{_,_}:
      structural(~weight,quota,1n+k,current,table,word,offset,ready)
    case 0n Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberDigit{_,_}}} Codec.Table{_,accept} WNil{}:
      %Equal.sym(Bool,accept,False{},ready) :
        {Dense.Missing{} == Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.leaf_rank(_))) : Dense.Outcome<Nat>}
      {==}
    case 1n++k Dense.Cursor{+current,+rev,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}} Codec.Table{+total,Codec.Fork{+zt,+ot}} WCon{+bit,+tail}:
      (+z,(+o,(found,(left_weight,(ready_z,ready_o))))) = ready
      +base : Nat = 1n+quota
      +cz = Sweep.step(k,current,False{})
      +co = Sweep.step(k,current,True{})
      +zl : Dense.Cursor = Dense.Cursor{cz,Con{False{},rev},z}
      +or : Dense.Cursor = Dense.Cursor{co,Con{True{},rev},o}
      +parts : Dense.Fork = Dense.Fork{z,o}
      +query = Dense.children_at(~count,~weight,base,k,key,fuel,cz,rev,Dense.Mass{all,Digits.NumberDigit{low,high}})
      %Equal.sym(Dense.Outcome<Dense.Fork>,query,Dense.Found{parts},found) :
        {Laws.value(base,Dense.bind(Dense.Fork,Digits.Number,_,
          +fork => Dense.rank_fork(base,k,current,rev,bit,fork,offset,
            next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount)))) ==
          Dense.lift(Nat,Codec.offset(Values.value(base,offset),Codec.rank(1n+k,Codec.Table{total,Codec.Fork{zt,ot}},WCon{bit,tail}))) :
            Dense.Outcome<Nat>}
      branch(quota,k,total,current,rev,bit,z,o,offset,tail,zt,ot,
        next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount),left_weight,
        Laws.codec_roof_dense_rank_at_exact(~count,~weight,quota,k,key,fuel,zl,zt,tail,offset,ready_z),
        Laws.codec_roof_dense_rank_at_exact(~count,~weight,quota,k,key,fuel,or,ot,tail,
          Digits.add_at(base,offset,Dense.kept(base,z)),ready_o))

def lift_zero(rank: Maybe<&2,Nat>) -> {Dense.lift(Nat,Codec.offset(0n,rank)) == Dense.lift(Nat,rank) : Dense.Outcome<Nat>}:
  match rank:
    case None{}: {==}
    case Some{_}: {==}

def Laws.codec_roof_dense_encode_exact(count,weight,quota,n,key,fuel,cursor,table,word,ready):
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +rank = Codec.rank(n,table,word)
  Equal.trans(Dense.Outcome<Nat>,Laws.value(base,Dense.encode_with_at(~count,~weight,base,n,plan,word)),Dense.lift(Nat,Codec.offset(0n,rank)),
    Dense.lift(Nat,rank),
    Laws.codec_roof_dense_rank_at_exact(~count,~weight,quota,n,key,fuel,cursor,table,word,Digits.NumberZero{},ready),lift_zero(rank))
