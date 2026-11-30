import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofLeading.bend as Lead
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./BoardCodec.bend as Ref
import ./BoardCodecLaws.bend as Table
import ./CodecDigitSubtract.bend as Sub
import ./CodecWideSelectLaws.bend as Weights
import ./CodecRoofDenseRank.bend as RankProofs
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecRoofDenseSelectLaws.bend as Select
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofLeadingLaws.bend as Laws

def Laws.codec_roof_leading_count_zero(holes,fuel):
  {==}

def query_zero(+holes: Nat, +fuel: Nat, empty: Bool) ->
  {Dense.query(~Bound.exact,Laws.key(holes),Lead.prefix(),fuel,empty) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}:
  match empty:
    case True{}: {==}
    case False{}: Laws.codec_roof_leading_count_zero(holes,fuel)

def setup_zero(+key: Catalog.Key, +fuel: Nat, +cursor: Sweep.Cursor, all: Digits.Number) ->
  {Dense.setup(196n,key,fuel,cursor,Lead.prefix(),all,Upper.Exact{Digits.NumberZero{}}) ==
    Dense.Found{Dense.Plan{key,fuel,Dense.Cursor{cursor,Lead.prefix(),Dense.Mass{all,Digits.NumberZero{}}}}} :
    Dense.Outcome<Dense.Plan<196n>>}:
  match all:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{_,_}: {==}

def focused(+holes: Nat, +fuel: Nat) ->
  {Dense.focus(196n,Laws.key(holes),Lead.prefix(),fuel) ==
    Dense.Found{Lead.front_plan(Laws.key(holes),fuel)} : Dense.Outcome<Dense.Plan<196n>>}:
  +key = Laws.key(holes)
  +cursor = Lead.front_cursor(key)
  +all = Wide.mass(196n,cursor)
  +receipt = Dense.query(~Bound.exact,key,Lead.prefix(),fuel,Digits.is_zero(all))
  %Equal.sym(Upper.Receipt,receipt,Upper.Exact{Digits.NumberZero{}},query_zero(holes,fuel,Digits.is_zero(all))) :
    {Dense.setup(196n,key,fuel,cursor,Lead.prefix(),all,_) == Dense.Found{Lead.front_plan(key,fuel)} :
      Dense.Outcome<Dense.Plan<196n>>}
  setup_zero(key,fuel,cursor,all)

def Laws.codec_roof_leading_open_exact(holes,fuel):
  +key = Laws.key(holes)
  %Equal.sym(Dense.Outcome<Dense.Plan<196n>>,Dense.focus(196n,key,Lead.prefix(),fuel),Dense.Found{Lead.front_plan(key,fuel)},focused(holes,fuel)) :
    {Lead.open(key,fuel) ==
      Dense.bind(Dense.Plan<196n>,Lead.Plan,_,+front => Dense.Found{Lead.Plan{front,None{}}}) : Dense.Outcome<Lead.Plan>}
  {==}

def Laws.codec_roof_leading_rank_reference(front,rest,suffix):
  match rest:
    case Laws.RightSides{_,_,_,_}: {==}

def prepend_four(word: Maybe<&2,Word(196n)>) -> Maybe<&2,Word(200n)>:
  Codec.prepend(199n,False{},Codec.prepend(198n,False{},Codec.prepend(197n,False{},Codec.prepend(196n,False{},word))))

def select_reference(+front: Codec.Table<196n>, +rest: Laws.RightSides, +index: Nat,
  +inside: {Nat.is_lt(index,Codec.count(196n,front)) == True{} : Bool}) ->
  {Codec.select(200n,Laws.root(front,rest),index) == prepend_four(Codec.select(196n,front,index)) : Maybe<&2,Word(200n)>}:
  match rest:
    case Laws.RightSides{+first,+second,+third,+fourth}:
      +z3 = Codec.fork(196n,front,fourth)
      +z2 = Codec.fork(197n,z3,third)
      +z1 = Codec.fork(198n,z2,second)
      +in3 = Ref.below_total(Codec.count(196n,front),index,Codec.count(196n,fourth),inside)
      +in2 = Ref.below_total(Codec.count(197n,z3),index,Codec.count(197n,third),in3)
      +in1 = Ref.below_total(Codec.count(198n,z2),index,Codec.count(198n,second),in2)
      %Equal.sym(Maybe<&2,Word(200n)>,Codec.select(200n,Codec.fork(199n,z1,first),index),
        Codec.prepend(199n,False{},Codec.select(199n,z1,index)),Ref.select_at_zero(199n,z1,first,index,in1)) :
        {_ == prepend_four(Codec.select(196n,front,index)) : Maybe<&2,Word(200n)>}
      %Equal.sym(Maybe<&2,Word(199n)>,Codec.select(199n,z1,index),
        Codec.prepend(198n,False{},Codec.select(198n,z2,index)),Ref.select_at_zero(198n,z2,second,index,in2)) :
        {Codec.prepend(199n,False{},_) == prepend_four(Codec.select(196n,front,index)) : Maybe<&2,Word(200n)>}
      %Equal.sym(Maybe<&2,Word(198n)>,Codec.select(198n,z2,index),
        Codec.prepend(197n,False{},Codec.select(197n,z3,index)),Ref.select_at_zero(197n,z3,third,index,in3)) :
        {Codec.prepend(199n,False{},Codec.prepend(198n,False{},_)) ==
          prepend_four(Codec.select(196n,front,index)) : Maybe<&2,Word(200n)>}
      %Equal.sym(Maybe<&2,Word(197n)>,Codec.select(197n,z3,index),
        Codec.prepend(196n,False{},Codec.select(196n,front,index)),Ref.select_at_zero(196n,front,fourth,index,inside)) :
        {Codec.prepend(199n,False{},Codec.prepend(198n,False{},Codec.prepend(197n,False{},_))) ==
          prepend_four(Codec.select(196n,front,index)) : Maybe<&2,Word(200n)>}
      {==}

def attached(word: Maybe<&2,Word(196n)>) ->
  {Dense.bind(Word(196n),Word(200n),Dense.lift(Word(196n),word),+suffix => Dense.Found{Lead.attach(suffix)}) ==
    Dense.lift(Word(200n),prepend_four(word)) : Dense.Outcome<Word(200n)>}:
  match word:
    case None{}: {==}
    case Some{_}: {==}

def Laws.codec_roof_leading_encode_exact(count,weight,quota,key,fuel,cursor,front,rest,suffix,other,ready):
  %Equal.sym(Maybe<&2,Nat>,Codec.rank(200n,Laws.root(front,rest),Lead.attach(suffix)),Codec.rank(196n,front,suffix),
    Laws.codec_roof_leading_rank_reference(front,rest,suffix)) :
    {Rank.value(1n+quota,Dense.encode_with_at(~count,~weight,1n+quota,196n,Dense.Plan{key,fuel,cursor},suffix)) ==
      Dense.lift(Nat,_) : Dense.Outcome<Nat>}
  Rank.codec_roof_dense_encode_exact(~count,~weight,quota,196n,key,fuel,cursor,front,suffix,ready)

def maybe_rank(rank: Dense.Outcome<Nat>) -> Maybe<&2,Nat>:
  match rank:
    case Dense.Found{id}: Some{id}
    case _: None{}

def unlift_rank(rank: Maybe<&2,Nat>) -> {maybe_rank(Dense.lift(Nat,rank)) == rank : Maybe<&2,Nat>}:
  match rank:
    case None{}: {==}
    case Some{_}: {==}

def take_selection(+front: Codec.Table<196n>, result: Table.Encoding(196n,front,Word.zero(196n),Some{0n})) ->
  {Codec.select(196n,front,0n) == Some{Word.zero(196n)} : Maybe<&2,Word(196n)>}:
  (_,_,selects) = result
  selects

def retag(+front: Codec.Table<196n>, ranked: {Some{0n} == Codec.rank(196n,front,Word.zero(196n)) : Maybe<&2,Nat>},
  result: Table.Encoding(196n,front,Word.zero(196n),Codec.rank(196n,front,Word.zero(196n)))) ->
  Table.Encoding(196n,front,Word.zero(196n),Some{0n}):
  %Equal.sym(Maybe<&2,Nat>,Some{0n},Codec.rank(196n,front,Word.zero(196n)),ranked) :
    Table.Encoding(196n,front,Word.zero(196n),_)
  result

def select_zero(+front: Codec.Table<196n>, checked: Table.Counted(196n,front),
  ranked: {Dense.Found{0n} == Dense.lift(Nat,Codec.rank(196n,front,Word.zero(196n))) : Dense.Outcome<Nat>}) ->
  {Codec.select(196n,front,0n) == Some{Word.zero(196n)} : Maybe<&2,Word(196n)>}:
  +rank = Codec.rank(196n,front,Word.zero(196n))
  +cast = Equal.cong(Dense.Outcome<Nat>,Maybe<&2,Nat>,r => maybe_rank(r),
    Dense.Found{0n},Dense.lift(Nat,rank),ranked)
  +same = Equal.trans(Maybe<&2,Nat>,Some{0n},maybe_rank(Dense.lift(Nat,rank)),rank,cast,unlift_rank(rank))
  take_selection(front,retag(front,same,Table.board_codec_rank_exact(196n,front,Word.zero(196n),checked)))

def recover_exact(+base: Nat, +front: Codec.Table<196n>, rank: Dense.Outcome<Digits.Number>,
  -slow: Unit -> Dense.Outcome<Word(196n)>, checked: Table.Counted(196n,front),
  exact: {Rank.value(base,rank) == Dense.lift(Nat,Codec.rank(196n,front,Word.zero(196n))) : Dense.Outcome<Nat>},
  selected: {slow(Unit{}) == Dense.lift(Word(196n),Codec.select(196n,front,0n)) : Dense.Outcome<Word(196n)>}) ->
  {Lead.recover_zero(rank,slow) == slow(Unit{}) : Dense.Outcome<Word(196n)>}:
  match rank:
    case Dense.Found{Digits.NumberZero{}}:
      +target = Dense.lift(Word(196n),Codec.select(196n,front,0n))
      Equal.trans(Dense.Outcome<Word(196n)>,Dense.Found{Word.zero(196n)},target,slow(Unit{}),
        Equal.cong(Maybe<&2,Word(196n)>,Dense.Outcome<Word(196n)>,r => Dense.lift(Word(196n),r),
          Some{Word.zero(196n)},Codec.select(196n,front,0n),
          Equal.sym(Maybe<&2,Word(196n)>,Codec.select(196n,front,0n),Some{Word.zero(196n)},select_zero(front,checked,exact))),
        Equal.sym(Dense.Outcome<Word(196n)>,slow(Unit{}),target,selected))
    case Dense.Found{Digits.NumberDigit{_,_}}: {==}
    case Dense.Missing{}: {==}
    case Dense.Deferred{}: {==}
    case Dense.Unsupported{}: {==}

def decode_front_exact(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +quota: Nat, +key: Catalog.Key, +fuel: Nat, +cursor: Dense.Cursor, +front: Codec.Table<196n>, id: Digits.Number,
  exact: Weights.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,196n,Dense.Plan{key,fuel,cursor}),Codec.count(196n,front)),
  +ready: Select.Ready(~count,~weight,1n+quota,key,fuel,196n,cursor,front), +checked: Table.Counted(196n,front)) ->
  {Lead.decode_front(~count,~weight,1n+quota,Dense.Plan{key,fuel,cursor},id) ==
    Dense.decode_with_at(~count,~weight,1n+quota,196n,Dense.Plan{key,fuel,cursor},id) : Dense.Outcome<Word(196n)>}:
  match id:
    case Digits.NumberZero{}:
      +base : Nat = 1n+quota
      +plan : Dense.Plan<196n> = Dense.Plan{key,fuel,cursor}
      recover_exact(base,front,Dense.encode_with_at(~count,~weight,base,196n,plan,Word.zero(196n)),
        _ => Dense.decode_with_at(~count,~weight,base,196n,plan,Digits.NumberZero{}),checked,
        Rank.codec_roof_dense_encode_exact(~count,~weight,quota,196n,key,fuel,cursor,front,Word.zero(196n),ready),
        Select.codec_roof_dense_decode_exact(~count,~weight,quota,196n,key,fuel,cursor,front,Digits.NumberZero{},exact,ready,checked,
          Sub.zero_valid(base,11n)))
    case Digits.NumberDigit{_,_}: {==}

def Laws.codec_roof_leading_decode_exact(count,weight,quota,key,fuel,cursor,front,rest,id,other,exact,ready,counted,id_ok,inside):
  (size,cap_ok) = exact
  +base : Nat = 1n+quota
  +plan : Dense.Plan<196n> = Dense.Plan{key,fuel,cursor}
  +cap = Dense.capacity_at(base,196n,plan)
  +value = Values.value(base,id)
  +limit = Codec.count(196n,front)
  +result = Codec.select(196n,front,value)
  +cmp = Equal.cong(Cmp,Bool,order => Cmp.is_lt(order),Digits.cmp(id,cap),Nat.cmp(value,Values.value(base,cap)),
    Values.codec_digits_compare_exact(quota,11n,id,cap,id_ok,cap_ok))
  +nat_bound = Equal.cong(Nat,Bool,x => Nat.is_lt(value,x),Values.value(base,cap),limit,size)
  +route = Equal.trans(Bool,Digits.lt(id,cap),Nat.is_lt(value,Values.value(base,cap)),True{},cmp,
    Equal.trans(Bool,Nat.is_lt(value,Values.value(base,cap)),Nat.is_lt(value,limit),True{},nat_bound,inside))
  %Equal.sym(Bool,Digits.valid_through_at(base,11n,id),True{},id_ok) :
    {Lead.decode_canonical(~count,~weight,base,plan,id,_,other) ==
      Dense.lift(Word(200n),Codec.select(200n,Laws.root(front,rest),value)) : Dense.Outcome<Word(200n)>}
  %Equal.sym(Bool,Digits.lt(id,cap),True{},route) :
    {Lead.decode_branch(~count,~weight,base,plan,id,_,other) ==
      Dense.lift(Word(200n),Codec.select(200n,Laws.root(front,rest),value)) : Dense.Outcome<Word(200n)>}
  %Equal.sym(Dense.Outcome<Word(196n)>,Lead.decode_front(~count,~weight,base,plan,id),
    Dense.decode_with_at(~count,~weight,base,196n,plan,id),decode_front_exact(~count,~weight,quota,key,fuel,cursor,front,id,exact,ready,counted)) :
    {Dense.bind(Word(196n),Word(200n),_,+suffix => Dense.Found{Lead.attach(suffix)}) ==
      Dense.lift(Word(200n),Codec.select(200n,Laws.root(front,rest),value)) : Dense.Outcome<Word(200n)>}
  %Equal.sym(Dense.Outcome<Word(196n)>,Dense.decode_with_at(~count,~weight,base,196n,plan,id),Dense.lift(Word(196n),result),
    Select.codec_roof_dense_decode_exact(~count,~weight,quota,196n,key,fuel,cursor,front,id,exact,ready,counted,id_ok)) :
    {Dense.bind(Word(196n),Word(200n),_,+suffix => Dense.Found{Lead.attach(suffix)}) ==
      Dense.lift(Word(200n),Codec.select(200n,Laws.root(front,rest),value)) : Dense.Outcome<Word(200n)>}
  %Equal.sym(Maybe<&2,Word(200n)>,Codec.select(200n,Laws.root(front,rest),value),prepend_four(result),select_reference(front,rest,value,inside)) :
    {Dense.bind(Word(196n),Word(200n),Dense.lift(Word(196n),result),+suffix => Dense.Found{Lead.attach(suffix)}) ==
      Dense.lift(Word(200n),_) : Dense.Outcome<Word(200n)>}
  attached(result)

def Laws.codec_roof_leading_decode_outside(count,weight,base,front,id,other,valid,outside):
  +cap = Dense.capacity_at(base,196n,front)
  %Equal.sym(Bool,Digits.valid_through_at(base,11n,id),True{},valid) :
    {Lead.decode_canonical(~count,~weight,base,front,id,_,other) == other(id) : Dense.Outcome<Word(200n)>}
  %Equal.sym(Bool,Digits.lt(id,cap),False{},outside) :
    {Lead.decode_branch(~count,~weight,base,front,id,_,other) == other(id) : Dense.Outcome<Word(200n)>}
  {==}
