import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofMemo.bend as Memo
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRoofMemoLaws.bend as Laws

def Laws.codec_roof_memo_rank_exact(count,weight,tree,base,n,key,fuel,cursor,word,offset,ready):
  match tree n cursor word:
    case Memo.Cold{} _ _ _: {==}
    case _ 0n _ _: Empty.absurd({Memo.rank_at(~count,~weight,tree,base,0n,key,fuel,cursor,word,offset) ==
      Dense.rank_at(~count,~weight,base,0n,key,fuel,cursor,word,offset) : Dense.Outcome<Digits.Number>},ready)
    case _ 1n++k Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}} _:
      Empty.absurd({Memo.rank_at(~count,~weight,tree,base,1n+k,key,fuel,cursor,word,offset) ==
        Dense.rank_at(~count,~weight,base,1n+k,key,fuel,cursor,word,offset) : Dense.Outcome<Digits.Number>},ready)
    case Memo.Warm{Dense.Fork{+lo,+hi},+zero,_} 1n++k Dense.Cursor{+state,+reversed,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}} WCon{False{},+tail}:
      (read,left,_) = ready
      +parts : Dense.Fork = Dense.Fork{lo,hi}
      %Equal.sym(Dense.Outcome<Dense.Fork>,Laws.split(~count,~weight,base,k,key,fuel,cursor),Dense.Found{parts},read) :
        {Memo.rank_at(~count,~weight,tree,base,1n+k,key,fuel,cursor,word,offset) ==
          Dense.bind(Dense.Fork,Digits.Number,_,+f => Dense.rank_fork(base,k,state,reversed,False{},f,offset,
            next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount))) : Dense.Outcome<Digits.Number>}
      Laws.codec_roof_memo_rank_exact(~count,~weight,zero,base,k,key,fuel,Memo.next(k,state,reversed,False{},parts),tail,
        offset,left)
    case Memo.Warm{Dense.Fork{+lo,+hi},_,+one} 1n++k Dense.Cursor{+state,+reversed,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}} WCon{True{},+tail}:
      (read,_,right) = ready
      +parts : Dense.Fork = Dense.Fork{lo,hi}
      %Equal.sym(Dense.Outcome<Dense.Fork>,Laws.split(~count,~weight,base,k,key,fuel,cursor),Dense.Found{parts},read) :
        {Memo.rank_at(~count,~weight,tree,base,1n+k,key,fuel,cursor,word,offset) ==
          Dense.bind(Dense.Fork,Digits.Number,_,+f => Dense.rank_fork(base,k,state,reversed,True{},f,offset,
            next => amount => Dense.rank_at(~count,~weight,base,k,key,fuel,next,tail,amount))) : Dense.Outcome<Digits.Number>}
      Laws.codec_roof_memo_rank_exact(~count,~weight,one,base,k,key,fuel,Memo.next(k,state,reversed,True{},parts),tail,
        Digits.add_at(base,offset,Dense.kept(base,lo)),right)

def select_choice(+inside: Bool,+base: Nat,+n: Nat,+id: Digits.Number,+left: Digits.Number,
  -native_zero: Digits.Number -> Dense.Outcome<Word(n)>,-native_one: Digits.Number -> Dense.Outcome<Word(n)>,
  -ordinary_zero: Digits.Number -> Dense.Outcome<Word(n)>,-ordinary_one: Digits.Number -> Dense.Outcome<Word(n)>,
  zero: @+i: Digits.Number -> {native_zero(i) == ordinary_zero(i) : Dense.Outcome<Word(n)>},
  one: @+i: Digits.Number -> {native_one(i) == ordinary_one(i) : Dense.Outcome<Word(n)>}) ->
  {Dense.choose_branch(n,base,inside,id,left,native_zero,native_one) ==
    Dense.choose_branch(n,base,inside,id,left,ordinary_zero,ordinary_one) : Dense.Outcome<Word(1n+n)>}:
  match inside:
    case True{}:
      Equal.cong(Dense.Outcome<Word(n)>,Dense.Outcome<Word(1n+n)>,Dense.prepend(n,False{}),native_zero(id),ordinary_zero(id),zero(id))
    case False{}:
      +index = Digits.subtract_at(base,id,left,0n)
      Equal.cong(Dense.Outcome<Word(n)>,Dense.Outcome<Word(1n+n)>,Dense.prepend(n,True{}),native_one(index),ordinary_one(index),one(index))

def select_children(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+reversed: +List<Bool>,
  +fork: Dense.Fork,+zero: Memo.Tree,+one: Memo.Tree,+id: Digits.Number,
  left: @+i: Digits.Number ->
    {Memo.select_at(~count,~weight,zero,base,n,key,fuel,Memo.next(n,state,reversed,False{},fork),i) ==
      Dense.select_at(~count,~weight,base,n,key,fuel,Memo.next(n,state,reversed,False{},fork),i) : Dense.Outcome<Word(n)>},
  right: @+i: Digits.Number ->
    {Memo.select_at(~count,~weight,one,base,n,key,fuel,Memo.next(n,state,reversed,True{},fork),i) ==
      Dense.select_at(~count,~weight,base,n,key,fuel,Memo.next(n,state,reversed,True{},fork),i) : Dense.Outcome<Word(n)>}) ->
  {Dense.select_fork(n,base,id,fork,
     parts => i => Memo.select_at(~count,~weight,zero,base,n,key,fuel,Memo.child(n,state,reversed,False{},parts),i),
     parts => i => Memo.select_at(~count,~weight,one,base,n,key,fuel,Memo.child(n,state,reversed,True{},parts),i)) ==
   Dense.select_fork(n,base,id,fork,
     parts => i => Dense.select_at(~count,~weight,base,n,key,fuel,Memo.child(n,state,reversed,False{},parts),i),
     parts => i => Dense.select_at(~count,~weight,base,n,key,fuel,Memo.child(n,state,reversed,True{},parts),i)) : Dense.Outcome<Word(1n+n)>}:
  Dense.Fork{+lm,+rm} = fork
  +before = Dense.kept(base,lm)
  +lc = Memo.child(n,state,reversed,False{},lm)
  +rc = Memo.child(n,state,reversed,True{},rm)
  select_choice(Digits.lt(id,before),base,n,id,before,
    i => Memo.select_at(~count,~weight,zero,base,n,key,fuel,lc,i),i => Memo.select_at(~count,~weight,one,base,n,key,fuel,rc,i),
    i => Dense.select_at(~count,~weight,base,n,key,fuel,lc,i),i => Dense.select_at(~count,~weight,base,n,key,fuel,rc,i),
    left,right)

def Laws.codec_roof_memo_select_exact(count,weight,tree,base,n,key,fuel,cursor,id,ready):
  match tree n cursor:
    case Memo.Cold{} _ _: {==}
    case _ 0n _: Empty.absurd({Memo.select_at(~count,~weight,tree,base,0n,key,fuel,cursor,id) ==
      Dense.select_at(~count,~weight,base,0n,key,fuel,cursor,id) : Dense.Outcome<Word(0n)>},ready)
    case _ 1n++k Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}}:
      Empty.absurd({Memo.select_at(~count,~weight,tree,base,1n+k,key,fuel,cursor,id) ==
        Dense.select_at(~count,~weight,base,1n+k,key,fuel,cursor,id) : Dense.Outcome<Word(1n+k)>},ready)
    case Memo.Warm{+fork,+zero,+one} 1n++k Dense.Cursor{+state,+reversed,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}}:
      (read,left,right) = ready
      %Equal.sym(Dense.Outcome<Dense.Fork>,Laws.split(~count,~weight,base,k,key,fuel,cursor),Dense.Found{fork},read) :
        {Memo.select_at(~count,~weight,tree,base,1n+k,key,fuel,cursor,id) ==
          Dense.bind(Dense.Fork,Word(1n+k),_,+f => Dense.select_fork(k,base,id,f,
            parts => i => Dense.select_at(~count,~weight,base,k,key,fuel,Memo.child(k,state,reversed,False{},parts),i),
            parts => i => Dense.select_at(~count,~weight,base,k,key,fuel,Memo.child(k,state,reversed,True{},parts),i))) : Dense.Outcome<Word(1n+k)>}
      select_children(~count,~weight,base,k,key,fuel,state,reversed,fork,zero,one,id,
        i => Laws.codec_roof_memo_select_exact(~count,~weight,zero,base,k,key,fuel,Memo.next(k,state,reversed,False{},fork),i,left),
        i => Laws.codec_roof_memo_select_exact(~count,~weight,one,base,k,key,fuel,Memo.next(k,state,reversed,True{},fork),i,right))

def promote(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+child: Dense.Cursor,+parent: Dense.Cursor,
  result: Dense.Outcome<Memo.Tree>,make: Memo.Tree -> Memo.Tree,
  checked: Laws.Prepared(~count,~weight,base,n,key,fuel,child,result),
  lift: @+t: Memo.Tree -> Laws.Ready(~count,~weight,t,base,n,key,fuel,child) ->
    Laws.Ready(~count,~weight,make(t),base,1n+n,key,fuel,parent)) ->
  Laws.Prepared(~count,~weight,base,1n+n,key,fuel,parent,Dense.bind(Memo.Tree,Memo.Tree,result,t => Dense.Found{make(t)})):
  match result:
    case Dense.Found{+tree}: lift(tree,checked)
    case Dense.Missing{}: Unit{}
    case Dense.Deferred{}: Unit{}
    case Dense.Unsupported{}: Unit{}

def installed(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +bit: Bool,+base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+reversed: +List<Bool>,
  +all: Digits.Number,+low: Nat,+high: Digits.Number,+fork: Dense.Fork,+left: Memo.Tree,+right: Memo.Tree,
  walk: Memo.Tree -> Dense.Outcome<Memo.Tree>,
  read: {Laws.split(~count,~weight,base,n,key,fuel,Dense.Cursor{state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}}) ==
    Dense.Found{fork} : Dense.Outcome<Dense.Fork>},
  left_ok: Laws.Ready(~count,~weight,left,base,n,key,fuel,Memo.next(n,state,reversed,False{},fork)),
  right_ok: Laws.Ready(~count,~weight,right,base,n,key,fuel,Memo.next(n,state,reversed,True{},fork)),
  next_ok: Laws.Prepared(~count,~weight,base,n,key,fuel,Memo.next(n,state,reversed,bit,fork),walk(Bool.pick(Memo.Tree,bit,right,left)))) ->
  Laws.Prepared(~count,~weight,base,1n+n,key,fuel,Dense.Cursor{state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}},
    Memo.install(bit,fork,left,right,walk)):
  match bit:
    case False{}:
      promote(~count,~weight,base,n,key,fuel,Memo.next(n,state,reversed,False{},fork),Dense.Cursor{state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}},
        walk(left),t => Memo.Warm{fork,t,right},next_ok,_ => ok => (read,ok,right_ok))
    case True{}:
      promote(~count,~weight,base,n,key,fuel,Memo.next(n,state,reversed,True{},fork),Dense.Cursor{state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}},
        walk(right),t => Memo.Warm{fork,left,t},next_ok,_ => ok => (read,left_ok,ok))

def Keep(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+reversed: +List<Bool>,+mass: Dense.Mass,
  use: @+fork: Dense.Fork -> @+left: Memo.Tree -> @+right: Memo.Tree -> Dense.Outcome<Memo.Tree>) -> Type:
  @+fork: Dense.Fork -> @+left: Memo.Tree -> @+right: Memo.Tree ->
    {Laws.split(~count,~weight,base,n,key,fuel,Dense.Cursor{state,reversed,mass}) == Dense.Found{fork} : Dense.Outcome<Dense.Fork>} ->
    Laws.Ready(~count,~weight,left,base,n,key,fuel,Memo.next(n,state,reversed,False{},fork)) ->
    Laws.Ready(~count,~weight,right,base,n,key,fuel,Memo.next(n,state,reversed,True{},fork)) ->
    Laws.Prepared(~count,~weight,base,1n+n,key,fuel,Dense.Cursor{state,reversed,mass},use(fork,left,right))

def discover(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+reversed: +List<Bool>,+mass: Dense.Mass,
  +query: Dense.Outcome<Dense.Fork>,use: @+fork: Dense.Fork -> @+left: Memo.Tree -> @+right: Memo.Tree -> Dense.Outcome<Memo.Tree>,
  exact: {Laws.split(~count,~weight,base,n,key,fuel,Dense.Cursor{state,reversed,mass}) == query : Dense.Outcome<Dense.Fork>},
  keep: Keep(~count,~weight,base,n,key,fuel,state,reversed,mass,use)) ->
  Laws.Prepared(~count,~weight,base,1n+n,key,fuel,Dense.Cursor{state,reversed,mass},
    Dense.bind(Dense.Fork,Memo.Tree,query,+f => use(f,Memo.Cold{},Memo.Cold{}))):
  match query:
    case Dense.Found{+fork}: keep(fork,Memo.Cold{},Memo.Cold{},exact,Unit{},Unit{})
    case Dense.Missing{}: Unit{}
    case Dense.Deferred{}: Unit{}
    case Dense.Unsupported{}: Unit{}

def visit_valid(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+reversed: +List<Bool>,
  +all: Digits.Number,+low: Nat,+high: Digits.Number,+tree: Memo.Tree,
  use: @+fork: Dense.Fork -> @+left: Memo.Tree -> @+right: Memo.Tree -> Dense.Outcome<Memo.Tree>,
  ready: Laws.Ready(~count,~weight,tree,base,1n+n,key,fuel,Dense.Cursor{state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}}),
  keep: Keep(~count,~weight,base,n,key,fuel,state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}},use)) ->
  Laws.Prepared(~count,~weight,base,1n+n,key,fuel,Dense.Cursor{state,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}},
    Memo.visit(~count,~weight,base,n,key,fuel,Sweep.step(n,state,False{}),reversed,Dense.Mass{all,Digits.NumberDigit{low,high}},tree,use)):
  match tree:
    case Memo.Cold{}:
      +mass : Dense.Mass = Dense.Mass{all,Digits.NumberDigit{low,high}}
      discover(~count,~weight,base,n,key,fuel,state,reversed,mass,
        Laws.split(~count,~weight,base,n,key,fuel,Dense.Cursor{state,reversed,mass}),use,{==},keep)
    case Memo.Warm{fork,left,right}:
      (read,left_ok,right_ok) = ready
      keep(fork,left,right,read,left_ok,right_ok)

def pick_ready(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +bit: Bool,+base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+state: Sweep.Cursor,+reversed: +List<Bool>,
  +fork: Dense.Fork,+zero: Memo.Tree,+one: Memo.Tree,
  left: Laws.Ready(~count,~weight,zero,base,n,key,fuel,Memo.next(n,state,reversed,False{},fork)),
  right: Laws.Ready(~count,~weight,one,base,n,key,fuel,Memo.next(n,state,reversed,True{},fork))) ->
  Laws.Ready(~count,~weight,Bool.pick(Memo.Tree,bit,one,zero),base,n,key,fuel,Memo.next(n,state,reversed,bit,fork)):
  match bit:
    case False{}: left
    case True{}: right

def Laws.codec_roof_memo_warm_valid(count,weight,base,p,n,key,fuel,cursor,prefix,tree,ready):
  match p cursor prefix:
    case 0n Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}} WNil{}: ready
    case 0n Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberDigit{_,_}}} WNil{}: ready
    case 1n+k Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}} WCon{_,_}: ready
    case 1n++k Dense.Cursor{+state,+reversed,Dense.Mass{+all,Digits.NumberDigit{+low,+high}}} WCon{+bit,+rest}:
      +left = Nat.add(k,n)
      visit_valid(~count,~weight,base,left,key,fuel,state,reversed,all,low,high,tree,
        +fork => zero => one => Memo.install(bit,fork,zero,one,old =>
          Memo.warm_at(~count,~weight,base,k,n,key,fuel,Memo.next(left,state,reversed,bit,fork),rest,old)),
        ready,
        +fork => +zero => +one => +read => +ok_zero => +ok_one =>
          installed(~count,~weight,bit,base,left,key,fuel,state,reversed,all,low,high,fork,zero,one,
            old => Memo.warm_at(~count,~weight,base,k,n,key,fuel,Memo.next(left,state,reversed,bit,fork),rest,old),
            read,ok_zero,ok_one,
            Laws.codec_roof_memo_warm_valid(~count,~weight,base,k,n,key,fuel,Memo.next(left,state,reversed,bit,fork),rest,
              Bool.pick(Memo.Tree,bit,one,zero),pick_ready(~count,~weight,bit,base,left,key,fuel,state,reversed,fork,zero,one,ok_zero,ok_one))))

def Laws.codec_roof_memo_open_valid(count,weight,base,n,plan):
  Dense.Plan{_,_,_} = plan
  Unit{}

def pack_ready(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+root: Dense.Cursor,+out: Dense.Outcome<Memo.Tree>,
  ready: Laws.Prepared(~count,~weight,base,n,key,fuel,root,out)) ->
  Laws.PlanPrepared(~count,~weight,base,n,Dense.bind(Memo.Tree,Memo.Plan<n>,out,t => Dense.Found{Memo.Plan{Dense.Plan{key,fuel,root},t}})):
  match out:
    case Dense.Found{_}: ready
    case Dense.Missing{}: Unit{}
    case Dense.Deferred{}: Unit{}
    case Dense.Unsupported{}: Unit{}

def Laws.codec_roof_memo_plan_warm_valid(count,weight,base,p,n,prefix,plan,ready):
  Memo.Plan{Dense.Plan{+key,+fuel,+root},+tree} = plan
  pack_ready(~count,~weight,base,Nat.add(p,n),key,fuel,root,Memo.warm_at(~count,~weight,base,p,n,key,fuel,root,prefix,tree),
    Laws.codec_roof_memo_warm_valid(~count,~weight,base,p,n,key,fuel,root,prefix,tree,ready))

def Laws.codec_roof_memo_encode_exact(count,weight,base,n,dense,tree,word,ready):
  Dense.Plan{key,fuel,root} = dense
  Laws.codec_roof_memo_rank_exact(~count,~weight,tree,base,n,key,fuel,root,word,Digits.NumberZero{},ready)

def decode_guard(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+root: Dense.Cursor,+tree: Memo.Tree,+id: Digits.Number,
  allowed: Bool,ready: Laws.Ready(~count,~weight,tree,base,n,key,fuel,root)) ->
  {Memo.decode_if(~count,~weight,base,n,Memo.Plan{Dense.Plan{key,fuel,root},tree},id,allowed) ==
    Dense.decode_at_if(~count,~weight,base,n,Dense.Plan{key,fuel,root},id,allowed) : Dense.Outcome<Word(n)>}:
  match allowed:
    case False{}: {==}
    case True{}: Laws.codec_roof_memo_select_exact(~count,~weight,tree,base,n,key,fuel,root,id,ready)

def Laws.codec_roof_memo_decode_exact(count,weight,base,n,dense,tree,id,ready):
  Dense.Plan{+key,+fuel,+root} = dense
  decode_guard(~count,~weight,base,n,key,fuel,root,tree,id,
    Digits.contains_at(base,id,Dense.capacity_at(base,n,dense)),ready)
