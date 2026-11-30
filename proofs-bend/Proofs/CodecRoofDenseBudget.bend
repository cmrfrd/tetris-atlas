import Base
import ./CodecRoofDenseBudgetLaws.bend as Laws
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Native
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Ref
import ./BoardCodecLaws.bend as Table
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecDigitAddition.bend as Add
import ./CodecDigitSubtract.bend as Sub
import ./CodecRoofDenseRank.bend as DenseProofs
import ./CodecRoofDenseSelectLaws.bend as Select
import ./CodecWideRankLaws.bend as WideRank
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWide.bend as Order
import ./Equality.bend as E
import ./Policy.bend as Policy

def head_implies_tail(+head: Cmp, +a: Nat, +b: Nat,
  order: {Cmp.is_lt(Digits.low_order(head,a,b)) == False{} : Bool}) -> {Cmp.is_lt(head) == False{} : Bool}:
  match head:
    case LT{}: order
    case EQ{}: {==}
    case GT{}: {==}

def narrow(+base: Nat, +want: Nat, +given: Nat, +value: Digits.Number, +upper: Digits.Number,
  +small_ok: Sub.Valid(base,given,value), +top_ok: Sub.Valid(base,want,upper),
  order: {Digits.lt(upper,value) == False{} : Bool}) -> Sub.Valid(base,want,value):
  match want given value upper:
    case w _ Digits.NumberZero{} _: Sub.zero_valid(base,w)
    case w 0n Digits.NumberDigit{_,_} _:
      Empty.absurd(Sub.Valid(base,w,value),A.false_true(small_ok))
    case w 1n+_ Digits.NumberDigit{_,_} Digits.NumberZero{}:
      Empty.absurd(Sub.Valid(base,w,value),A.false_true(Equal.sym(Bool,True{},False{},order)))
    case 0n 1n+_ Digits.NumberDigit{_,_} Digits.NumberDigit{_,_}:
      Empty.absurd(Sub.Valid(base,0n,value),A.false_true(top_ok))
    case 1n++w 1n++g Digits.NumberDigit{+lol,+hil} Digits.NumberDigit{+loh,+hih}:
      +limb = Digits.digit_valid_at(base,hil,lol)
      +high = Digits.valid_through_at(base,g,hil)
      +tlimb = Digits.digit_valid_at(base,hih,loh)
      +thigh = Digits.valid_through_at(base,w,hih)
      Policy.and_intro(limb,Digits.valid_through_at(base,w,hil),E.and_left(limb,high,small_ok),
        narrow(base,w,g,hil,hih,E.and_right(limb,high,small_ok),E.and_right(tlimb,thigh,top_ok),
          head_implies_tail(Digits.cmp(hih,hil),loh,lol,order)))

def Laws.codec_digits_budget_by_value(quota,wanted,extra,chosen,bound,chosen_ok,bound_ok,below):
  +base : Nat = 1n+quota
  +wide = Nat.add(extra,wanted)
  +big = Values.value(base,bound)
  +small = Values.value(base,chosen)
  +cmp = Equal.cong(Cmp,Bool,order => Cmp.is_lt(order),Digits.cmp(bound,chosen),Nat.cmp(big,small),
    Values.codec_digits_compare_exact(quota,wide,bound,chosen,Add.extend_by(extra,base,wanted,bound,bound_ok),chosen_ok))
  narrow(base,wanted,wide,chosen,bound,chosen_ok,bound_ok,
    Equal.trans(Bool,Digits.lt(bound,chosen),Nat.is_lt(big,small),False{},cmp,Order.not_less(big,small,below)))

def cast_budget(+base: Nat, +from: Nat, +to: Nat, +value: Digits.Number,
  same: {from == to : Nat}, valid: Sub.Valid(base,from,value)) -> Sub.Valid(base,to,value):
  %same : Sub.Valid(base,_,value)
  valid

def adjusted(+quota: Nat, +n: Nat, +extra: Nat, +budget: Nat, +offset: Digits.Number, +id: Digits.Number,
  enough: {Nat.is_le(1n,quota) == True{} : Bool},
  offset_ok: Sub.Valid(1n+quota,Nat.add(n,11n+extra),offset),
  digits_ok: Sub.Valid(1n+quota,Nat.add(extra,Nat.add(n,11n)),id),
  digit_sum: {Nat.add(extra,Nat.add(n,11n)) == budget : Nat},
  offset_sum: {budget == Nat.add(n,11n+extra) : Nat}) ->
  Sub.Valid(1n+quota,1n+budget,Digits.add_at(1n+quota,offset,id)):
  Add.add_valid(quota,budget,offset,id,enough,
    cast_budget(1n+quota,Nat.add(n,11n+extra),budget,offset,Equal.sym(Nat,budget,Nat.add(n,11n+extra),offset_sum),offset_ok),
    cast_budget(1n+quota,Nat.add(extra,Nat.add(n,11n)),budget,id,digit_sum,digits_ok))

def with_offset(+quota: Nat, +n: Nat, +extra: Nat, +offset: Digits.Number, rank: Maybe<&2,Digits.Number>,
  enough: {Nat.is_le(1n,quota) == True{} : Bool},
  offset_ok: Sub.Valid(1n+quota,11n+extra,offset), digits_ok: WideRank.ValidRank(1n+quota,Nat.add(n,11n),rank)) ->
  Laws.Valid(1n+quota,1n+Nat.add(Nat.add(n,11n),extra),Dense.lift(Digits.Number,Native.offset_at(1n+quota,offset,rank))):
  match rank:
    case None{}: Unit{}
    case Some{+id}:
      +base : Nat = 1n+quota
      +first = Nat.add(n,11n)
      +budget = Nat.add(first,extra)
      +swap = A.add_comm(extra,first)
      +rebase = A.add_assoc(n,11n,extra)
      adjusted(quota,n,extra,budget,offset,id,enough,
        Add.extend_by(n,base,11n+extra,offset,offset_ok),
        Add.extend_by(extra,base,first,id,digits_ok),swap,rebase)

def structural(~weight: Nat -> Sweep.Cursor -> Digits.Number, +quota: Nat, +n: Nat, +extra: Nat,
  +cursor: Sweep.Cursor, +table: Codec.Table<n>, +word: Word(n), +offset: Digits.Number,
  +enough: {Nat.is_le(1n,quota) == True{} : Bool}, offset_ok: Sub.Valid(1n+quota,11n+extra,offset),
  ready: Wide.Ready(~weight,1n+quota,11n,n,cursor,table)) ->
  Laws.Valid(1n+quota,1n+Nat.add(Nat.add(n,11n),extra),
    Dense.lift(Digits.Number,Native.offset_at(1n+quota,offset,Native.rank_at(~weight,1n+quota,n,cursor,word)))):
  with_offset(quota,n,extra,offset,Native.rank_at(~weight,1n+quota,n,cursor,word),enough,offset_ok,
    WideRank.codec_wide_native_rank_canonical(~weight,quota,11n,n,cursor,table,word,enough,ready))

def choose_valid(+base: Nat, +budget: Nat, +n: Nat, +cursor: Sweep.Cursor, +rev: +List<Bool>,
  bit: Bool, +zero: Dense.Mass, +one: Dense.Mass, +offset: Digits.Number,
  -visit: Dense.Cursor -> Digits.Number -> Dense.Outcome<Digits.Number>,
  left: Laws.Valid(base,budget,visit(Dense.Cursor{Sweep.step(n,cursor,False{}),Con{False{},rev},zero},offset)),
  right: Laws.Valid(base,budget,visit(Dense.Cursor{Sweep.step(n,cursor,True{}),Con{True{},rev},one},
    Digits.add_at(base,offset,Dense.kept(base,zero))))) ->
  Laws.Valid(base,budget,Dense.rank_fork(base,n,cursor,rev,bit,Dense.Fork{zero,one},offset,visit)):
  match bit:
    case False{}: left
    case True{}: right

def add_offset(+quota: Nat, +extra: Nat, +offset: Digits.Number, +left: Digits.Number,
  enough: {Nat.is_le(1n,quota) == True{} : Bool}, good: Sub.Valid(1n+quota,11n+extra,offset),
  kept: Sub.Valid(1n+quota,11n,left)) ->
  Sub.Valid(1n+quota,12n+extra,Digits.add_at(1n+quota,offset,left)):
  +base : Nat = 1n+quota
  +shift = Add.extend_by(extra,base,11n,left,kept)
  Add.add_valid(quota,11n+extra,offset,left,enough,good,
    cast_budget(base,Nat.add(extra,11n),11n+extra,left,A.add_comm(extra,11n),shift))

def Laws.codec_roof_rank_wide_budget(count,weight,quota,n,extra,key,fuel,cursor,table,word,offset,enough,offset_ok,ready):
  match n cursor table word:
    case 0n Dense.Cursor{current,_,Dense.Mass{_,Digits.NumberZero{}}} Codec.Table{_,_} WNil{}:
      structural(~weight,quota,0n,extra,current,table,WNil{},offset,enough,offset_ok,ready)
    case 1n+k Dense.Cursor{current,_,Dense.Mass{_,Digits.NumberZero{}}} Codec.Table{_,Codec.Fork{_,_}} WCon{_,_}:
      structural(~weight,quota,1n+k,extra,current,table,word,offset,enough,offset_ok,ready)
    case 0n Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberDigit{_,_}}} Codec.Table{_,_} WNil{}: Unit{}
    case 1n++k Dense.Cursor{+current,+rev,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}} Codec.Table{_,Codec.Fork{+zt,+ot}} WCon{+bit,+tail}:
      (+z,(+o,(found,((_,valid_weight),(ready_z,ready_o))))) = ready
      +base : Nat = 1n+quota
      +cz = Sweep.step(k,current,False{})
      +co = Sweep.step(k,current,True{})
      +zl : Dense.Cursor = Dense.Cursor{cz,Con{False{},rev},z}
      +or : Dense.Cursor = Dense.Cursor{co,Con{True{},rev},o}
      +parts : Dense.Fork = Dense.Fork{z,o}
      +query = Dense.children_at(~count,~weight,base,k,key,fuel,cz,rev,Dense.Mass{all,Digits.NumberDigit{low,high}})
      +common = Nat.add(k,11n)
      +target : Nat = 1n+Nat.add(Nat.add(1n+k,11n),extra)
      %Equal.sym(Dense.Outcome<Dense.Fork>,query,Dense.Found{parts},found) :
        Laws.Valid(base,target,Dense.bind(Dense.Fork,Digits.Number,_,
          +fork => Dense.rank_fork(base,k,current,rev,bit,fork,offset,
            next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount))))
      %A.add_succ(common,extra) :
        Laws.Valid(base,1n+_,Dense.rank_fork(base,k,current,rev,bit,parts,offset,
          next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount)))
      choose_valid(base,1n+Nat.add(common,1n+extra),k,current,rev,bit,z,o,offset,
        next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount),
        Laws.codec_roof_rank_wide_budget(~count,~weight,quota,k,1n+extra,key,fuel,zl,zt,tail,offset,enough,
          Add.extend(base,11n+extra,offset,offset_ok),ready_z),
        Laws.codec_roof_rank_wide_budget(~count,~weight,quota,k,1n+extra,key,fuel,or,ot,tail,Digits.add_at(base,offset,Dense.kept(base,z)),enough,
          add_offset(quota,extra,offset,Dense.kept(base,z),enough,offset_ok,valid_weight),ready_o))

def as_maybe(-D: Data, result: Dense.Outcome<D>) -> Maybe<&2,D>:
  match result:
    case Dense.Found{id}: Some{id}
    case _: None{}

def as_maybe_lift(-D: Data, result: Maybe<&2,D>) -> {as_maybe(D,Dense.lift(D,result)) == result : Maybe<&2,D>}:
  match result:
    case None{}: {==}
    case Some{_}: {==}

def lifted_found(-D: Data, +result: Maybe<&2,D>, +value: D,
  exact: {Dense.Found{value} == Dense.lift(D,result) : Dense.Outcome<D>}) -> {result == Some{value} : Maybe<&2,D>}:
  +project = Equal.cong(Dense.Outcome<D>,Maybe<&2,D>,r => as_maybe(D,r),Dense.Found{value},Dense.lift(D,result),exact)
  Equal.sym(Maybe<&2,D>,Some{value},result,
    Equal.trans(Maybe<&2,D>,Some{value},as_maybe(D,Dense.lift(D,result)),result,project,as_maybe_lift(D,result)))

def size_of_rank(+n: Nat, +table: Codec.Table<n>, +word: Word(n), +id: Nat,
  evidence: Table.Encoding(n,table,word,Some{id})) -> {Nat.is_le(id,Codec.count(n,table)) == True{} : Bool}:
  (_,(below,_)) = evidence
  +size = Codec.count(n,table)
  A.le_trans(id,1n+id,size,A.le_step(id,id,A.le_refl(id)),A.lt_succ_le(id,size,below))

def fit_rank(+n: Nat, +table: Codec.Table<n>, +word: Word(n), +id: Nat,
  equal: {Codec.rank(n,table,word) == Some{id} : Maybe<&2,Nat>},
  evidence: Table.Encoding(n,table,word,Codec.rank(n,table,word))) -> Table.Encoding(n,table,word,Some{id}):
  %equal : Table.Encoding(n,table,word,_)
  evidence

def checked_encoding(+n: Nat, +table: Codec.Table<n>, +word: Word(n), +id: Nat, counted: Table.Counted(n,table),
  exact: {Dense.Found{id} == Dense.lift(Nat,Codec.rank(n,table,word)) : Dense.Outcome<Nat>}) ->
  Table.Encoding(n,table,word,Some{id}):
  fit_rank(n,table,word,id,lifted_found(Nat,Codec.rank(n,table,word),id,exact),Table.board_codec_rank_exact(n,table,word,counted))

def canonical_result(+quota: Nat, +n: Nat, +table: Codec.Table<n>, +word: Word(n), +cap: Digits.Number, result: Dense.Outcome<Digits.Number>,
  exact: Wide.Weight(1n+quota,11n,cap,Codec.count(n,table)), counted: Table.Counted(n,table),
  internal: Laws.Valid(1n+quota,1n+Nat.add(n,11n),result),
  rank: {Rank.value(1n+quota,result) == Dense.lift(Nat,Codec.rank(n,table,word)) : Dense.Outcome<Nat>}) ->
  Laws.Valid(1n+quota,11n,result):
  match result:
    case Dense.Found{+id}:
      (mass,cap_ok) = exact
      +base : Nat = 1n+quota
      +index = Values.value(base,id)
      +size = Codec.count(n,table)
      +actual = Values.value(base,cap)
      +known = size_of_rank(n,table,word,index,checked_encoding(n,table,word,index,counted,rank))
      Laws.codec_digits_budget_by_value(quota,11n,1n+n,id,cap,internal,cap_ok,
        A.le_right(index,size,actual,Equal.sym(Nat,actual,size,mass),known))
    case Dense.Missing{}: Unit{}
    case Dense.Deferred{}: Unit{}
    case Dense.Unsupported{}: Unit{}

def trim_extra_zero(+base: Nat, +n: Nat, +result: Dense.Outcome<Digits.Number>,
  valid: Laws.Valid(base,1n+Nat.add(Nat.add(n,11n),0n),result)) -> Laws.Valid(base,1n+Nat.add(n,11n),result):
  %A.add_zero(Nat.add(n,11n)) : Laws.Valid(base,1n+_,result)
  valid

def Laws.codec_roof_encoder_public_budget(count,weight,quota,n,key,fuel,cursor,table,word,enough,ready,counted,exact):
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +rank = Dense.encode_with_at(~count,~weight,base,n,plan,word)
  canonical_result(quota,n,table,word,Dense.capacity_at(base,n,plan),rank,exact,counted,
    trim_extra_zero(base,n,rank,Laws.codec_roof_rank_wide_budget(~count,~weight,quota,n,0n,key,fuel,cursor,table,word,Digits.NumberZero{},enough,
      Sub.zero_valid(base,11n),ready)),
    Rank.codec_roof_dense_encode_exact(~count,~weight,quota,n,key,fuel,cursor,table,word,ready))

def result_digits(+base: Nat, +result: Dense.Outcome<Digits.Number>, +id: Digits.Number,
  encoded: {result == Dense.Found{id} : Dense.Outcome<Digits.Number>}, valid: Laws.Valid(base,11n,result)) ->
  Sub.Valid(base,11n,id):
  %encoded : Laws.Valid(base,11n,_)
  valid

def selects_word(+n: Nat, +table: Codec.Table<n>, +word: Word(n), +id: Nat,
  evidence: Table.Encoding(n,table,word,Some{id})) ->
  {Codec.select(n,table,id) == Some{word} : Maybe<&2,Word(n)>}:
  (_,(_,selects)) = evidence
  selects

def follows_rank(+base: Nat, +result: Dense.Outcome<Digits.Number>, +id: Digits.Number, +rank: Maybe<&2,Nat>,
  encoded: {result == Dense.Found{id} : Dense.Outcome<Digits.Number>},
  numeric: {Rank.value(base,result) == Dense.lift(Nat,rank) : Dense.Outcome<Nat>}) ->
  {Dense.Found{Values.value(base,id)} == Dense.lift(Nat,rank) : Dense.Outcome<Nat>}:
  %encoded : {Rank.value(base,_) == Dense.lift(Nat,rank) : Dense.Outcome<Nat>}
  numeric

def Laws.codec_roof_round_trip_word(count,weight,quota,n,key,fuel,cursor,table,word,id,enough,ready,counted,exact,encoded):
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +rank = Dense.encode_with_at(~count,~weight,base,n,plan,word)
  +decode = Dense.decode_with_at(~count,~weight,base,n,plan,id)
  +value = Values.value(base,id)
  +selected = Codec.select(n,table,value)
  +id_ok = result_digits(base,rank,id,encoded,Laws.codec_roof_encoder_public_budget(~count,~weight,quota,n,key,fuel,cursor,table,word,
    enough,ready,counted,exact))
  +numeric = follows_rank(base,rank,id,Codec.rank(n,table,word),encoded,
    Rank.codec_roof_dense_encode_exact(~count,~weight,quota,n,key,fuel,cursor,table,word,ready))
  +eq = selects_word(n,table,word,value,checked_encoding(n,table,word,value,counted,numeric))
  Equal.trans(Dense.Outcome<Word(n)>,decode,Dense.lift(Word(n),selected),Dense.Found{word},
    Select.codec_roof_dense_decode_exact(~count,~weight,quota,n,key,fuel,cursor,table,id,exact,ready,counted,id_ok),
    Equal.cong(Maybe<&2,Word(n)>,Dense.Outcome<Word(n)>,v => Dense.lift(Word(n),v),selected,Some{word},eq))

def as_decoded(+n: Nat, +table: Codec.Table<n>, +index: Nat, +word: Word(n),
  exact: {Codec.select(n,table,index) == Some{word} : Maybe<&2,Word(n)>},
  evidence: Table.Decoding(n,table,index,Codec.select(n,table,index))) -> Table.Decoding(n,table,index,Some{word}):
  %exact : Table.Decoding(n,table,index,_)
  evidence

def returned_rank(+n: Nat, +table: Codec.Table<n>, +index: Nat, +word: Word(n),
  evidence: Table.Decoding(n,table,index,Some{word})) -> {Codec.rank(n,table,word) == Some{index} : Maybe<&2,Nat>}:
  (_,proof) = evidence
  proof

def round_trip_numeric(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +quota: Nat, +n: Nat,
  +key: Catalog.Key, +fuel: Nat, +cursor: Dense.Cursor, +table: Codec.Table<n>, +word: Word(n), +id: Digits.Number,
  +ready: Select.Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table), +counted: Table.Counted(n,table),
  exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table)),
  id_ok: Sub.Valid(1n+quota,11n,id),
  decoded: {Dense.decode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},id) ==
    Dense.Found{word} : Dense.Outcome<Word(n)>}) ->
  {Rank.value(1n+quota,Dense.encode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},word)) ==
    Dense.Found{Values.value(1n+quota,id)} : Dense.Outcome<Nat>}:
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +decode = Dense.decode_with_at(~count,~weight,base,n,plan,id)
  +value = Values.value(base,id)
  +selected = Codec.select(n,table,value)
  +agree = Equal.trans(Dense.Outcome<Word(n)>,Dense.Found{word},decode,Dense.lift(Word(n),selected),
    Equal.sym(Dense.Outcome<Word(n)>,decode,Dense.Found{word},decoded),
    Select.codec_roof_dense_decode_exact(~count,~weight,quota,n,key,fuel,cursor,table,id,exact,ready,counted,id_ok))
  decoded_ref = as_decoded(n,table,value,word,lifted_found(Word(n),selected,word,agree),
    Table.board_codec_select_exact(n,table,value,counted))
  +rank = Codec.rank(n,table,word)
  Equal.trans(Dense.Outcome<Nat>,Rank.value(base,Dense.encode_with_at(~count,~weight,base,n,plan,word)),Dense.lift(Nat,rank),Dense.Found{value},
    Rank.codec_roof_dense_encode_exact(~count,~weight,quota,n,key,fuel,cursor,table,word,ready),
    Equal.cong(Maybe<&2,Nat>,Dense.Outcome<Nat>,r => Dense.lift(Nat,r),rank,Some{value},returned_rank(n,table,value,word,decoded_ref)))

def cmp_reflexive(+n: Nat) -> {Cmp.is_eq(Nat.cmp(n,n)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: cmp_reflexive(k)

def equal_nat(+l: Nat, +r: Nat, cmp: {Cmp.is_eq(Nat.cmp(l,r)) == True{} : Bool}) -> {l == r : Nat}:
  match l r:
    case 0n 0n: {==}
    case 0n 1n+b: Empty.absurd({0n == 1n+b : Nat},A.false_true(cmp))
    case 1n+a 0n: Empty.absurd({1n+a == 0n : Nat},A.false_true(cmp))
    case 1n+a 1n+b: Equal.cong(Nat,Nat,n => 1n+n,a,b,equal_nat(a,b,cmp))

def equal_high(order: Cmp, low: Nat, other: Nat,
  same: {Cmp.is_eq(Digits.low_order(order,low,other)) == True{} : Bool}) -> {Cmp.is_eq(order) == True{} : Bool}:
  match order:
    case EQ{}: {==}
    case LT{}: same
    case GT{}: same

def equal_low(order: Cmp, +low: Nat, +other: Nat,
  same: {Cmp.is_eq(Digits.low_order(order,low,other)) == True{} : Bool}) -> {low == other : Nat}:
  match order:
    case EQ{}: equal_nat(low,other,same)
    case LT{}: Empty.absurd({low == other : Nat},A.false_true(same))
    case GT{}: Empty.absurd({low == other : Nat},A.false_true(same))

def digits_equal(+left: Digits.Number, +right: Digits.Number,
  +same: {Cmp.is_eq(Digits.cmp(left,right)) == True{} : Bool}) -> {left == right : Digits.Number}:
  match left right:
    case Digits.NumberZero{} Digits.NumberZero{}: {==}
    case Digits.NumberZero{} Digits.NumberDigit{_,_}: Empty.absurd({left == right : Digits.Number},A.false_true(same))
    case Digits.NumberDigit{_,_} Digits.NumberZero{}: Empty.absurd({left == right : Digits.Number},A.false_true(same))
    case Digits.NumberDigit{+l,+a} Digits.NumberDigit{+r,+b}:
      +head = Digits.cmp(a,b)
      Equal.trans(Digits.Number,left,Digits.NumberDigit{r,a},right,
        Equal.cong(Nat,Digits.Number,n => Digits.NumberDigit{n,a},l,r,equal_low(head,l,r,same)),
        Equal.cong(Digits.Number,Digits.Number,n => Digits.NumberDigit{r,n},a,b,
          digits_equal(a,b,equal_high(head,l,r,same))))

def same_digits(+quota: Nat, +left: Digits.Number, +right: Digits.Number,
  left_ok: Sub.Valid(1n+quota,11n,left), right_ok: Sub.Valid(1n+quota,11n,right),
  value: {Values.value(1n+quota,left) == Values.value(1n+quota,right) : Nat}) -> {left == right : Digits.Number}:
  +base : Nat = 1n+quota
  +a = Values.value(base,left)
  +b = Values.value(base,right)
  +compare = Equal.cong(Cmp,Bool,order => Cmp.is_eq(order),Digits.cmp(left,right),Nat.cmp(a,b),
    Values.codec_digits_compare_exact(quota,11n,left,right,left_ok,right_ok))
  +self = Equal.cong(Nat,Bool,v => Cmp.is_eq(Nat.cmp(a,v)),b,a,Equal.sym(Nat,a,b,value))
  digits_equal(left,right,Equal.trans(Bool,Cmp.is_eq(Digits.cmp(left,right)),Cmp.is_eq(Nat.cmp(a,b)),True{},compare,
    Equal.trans(Bool,Cmp.is_eq(Nat.cmp(a,b)),Cmp.is_eq(Nat.cmp(a,a)),True{},self,cmp_reflexive(a))))

def numeric_value(result: Dense.Outcome<Nat>) -> Nat:
  match result:
    case Dense.Found{value}: value
    case _: 0n

def present(result: Dense.Outcome<Nat>) -> Bool:
  match result:
    case Dense.Found{_}: True{}
    case _: False{}

def missing_result(+base: Nat, +id: Digits.Number, +result: Dense.Outcome<Digits.Number>,
  exact: {Rank.value(base,result) == Dense.Found{Values.value(base,id)} : Dense.Outcome<Nat>},
  absent: {present(Rank.value(base,result)) == False{} : Bool}) ->
  {result == Dense.Found{id} : Dense.Outcome<Digits.Number>}:
  +numeric = Rank.value(base,result)
  Empty.absurd({result == Dense.Found{id} : Dense.Outcome<Digits.Number>},
    A.false_true(Equal.trans(Bool,False{},present(numeric),True{},Equal.sym(Bool,present(numeric),False{},absent),
      Equal.cong(Dense.Outcome<Nat>,Bool,r => present(r),numeric,Dense.Found{Values.value(base,id)},exact))))

def exact_id(+quota: Nat, +id: Digits.Number, result: Dense.Outcome<Digits.Number>,
  valid: Laws.Valid(1n+quota,11n,result), id_ok: Sub.Valid(1n+quota,11n,id),
  exact: {Rank.value(1n+quota,result) == Dense.Found{Values.value(1n+quota,id)} : Dense.Outcome<Nat>}) ->
  {result == Dense.Found{id} : Dense.Outcome<Digits.Number>}:
  match result:
    case Dense.Found{+actual}:
      +base : Nat = 1n+quota
      +value = Equal.cong(Dense.Outcome<Nat>,Nat,r => numeric_value(r),Dense.Found{Values.value(base,actual)},
        Dense.Found{Values.value(base,id)},exact)
      Equal.cong(Digits.Number,Dense.Outcome<Digits.Number>,d => Dense.Found{d},actual,id,same_digits(quota,actual,id,valid,id_ok,value))
    case Dense.Missing{}: missing_result(1n+quota,id,result,exact,{==})
    case Dense.Deferred{}: missing_result(1n+quota,id,result,exact,{==})
    case Dense.Unsupported{}: missing_result(1n+quota,id,result,exact,{==})

def Laws.codec_roof_round_trip_id(count,weight,quota,n,key,fuel,cursor,table,word,enough,id,ready,counted,exact,id_ok,decoded):
  +base : Nat = 1n+quota
  +plan : Dense.Plan<n> = Dense.Plan{key,fuel,cursor}
  +rank = Dense.encode_with_at(~count,~weight,base,n,plan,word)
  exact_id(quota,id,rank,Laws.codec_roof_encoder_public_budget(~count,~weight,quota,n,key,fuel,cursor,table,word,enough,ready,counted,exact),
    id_ok,round_trip_numeric(~count,~weight,quota,n,key,fuel,cursor,table,word,id,ready,counted,exact,id_ok,decoded))
