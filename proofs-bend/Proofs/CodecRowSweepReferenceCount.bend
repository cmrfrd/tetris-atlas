import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./CodecQuery.bend as Sum
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepReferenceCountLaws.bend as Laws
import ./CodecRowSweepReferenceOccurrencesLaws.bend as Occurs
import ./CodecRowSweepReferenceSupport.bend as SupportProof
import ./CodecRowSweepReferenceSupportLaws.bend as Support
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecWordPopulationLaws.bend as Ref
import ./WordEquality.bend as WordEq

type Query is Data:
  Query{seen: Nat, bottom: Nat, suffix: Nat, playable: Nat, cap: Nat,
    done: +List<Word(Nat.add(seen,1n+bottom))>, upper: Word(seen), state: Residual.State}

def width(query: Query) -> Nat:
  Query{seen,+bottom,suffix,_,_,_,_,_} = query
  Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)))

def key(query: Query) -> Catalog.Key:
  Query{seen,bottom,suffix,playable,cap,done,_,_} = query
  Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)

def prefix(query: Query) -> +List<Bool>:
  Query{+seen,bottom,_,_,_,done,upper,_} = query
  Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper)

def rule(query: Query,bits: +List<Bool>) -> Bool:
  Query{+seen,bottom,suffix,playable,cap,+done,upper,_} = query
  +rows = Nat.add(seen,1n+bottom)
  +saved = Ref.seen(Route.grow(Live.prefix_bits(rows,seen,done,upper),Ref.Root{}))
  Catalog.structural(Live.key(rows,suffix,done,playable,cap),List.append(&2,Bool,bits,saved))

def stripped(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State) ->
  +List<Word(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open))))>:
  match state:
    case Residual.Rejected{}: []
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,open)
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      Suffix.strip(seen,open,Nat.mul(suffix,rows),upper,Occurs.encoded(rows,suffix,quota,factors))

def raw(+query: Query) -> +List<Word(width(query))>:
  Query{seen,bottom,suffix,_,_,_,upper,state} = query
  stripped(seen,1n+bottom,suffix,key(query),upper,state)

def fit_items(+dst: Nat,+src: Nat,items: +List<Word(src)>) -> +List<Word(dst)>:
  match items:
    case Nil{}: []
    case Con{head,tail}: Con{Grid.fit(dst,src,head),fit_items(dst,src,tail)}

def boards(+size: Nat,+query: Query) -> +List<Word(size)>:
  fit_items(size,width(query),raw(query))

def same_word(n: Nat,word: Word(n)) -> {Grid.fit(n,n,word) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head,+tail}: WordEq.cons(k,head,Grid.fit(k,k,tail),tail,same_word(k,tail))

def same_items(+n: Nat,items: +List<Word(n)>) -> {fit_items(n,n,items) == items : +List<Word(n)>}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +a = Grid.fit(n,n,head)
      +b = fit_items(n,n,tail)
      Equal.trans(+List<Word(n)>,Con{a,b},Con{head,b},Con{head,tail},
        Equal.cong(Word(n),+List<Word(n)>,h => Con{h,b},a,head,same_word(n,head)),
        Equal.cong(+List<Word(n)>,+List<Word(n)>,t => Con{head,t},b,tail,same_items(n,tail)))

def Alive(state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Empty
    case Residual.Live{_,_,_,_,_}: Unit

def Ready(+query: Query) -> Data:
  Query{_,_,_,_,_,_,_,+state} = query
  Sigma<&2,&2,{Catalog.valid(key(query)) == True{} : Bool},_ =>
    Sigma<&2,&2,{Native.reached(key(query),prefix(query)) == state : Residual.State},_ => Alive(state)>>

def append_collect(n: Nat,word: Word(n),+past: +List<Bool>,+tail: +List<Bool>) ->
  {Codec.collect(n,List.append(&2,Bool,past,tail),word) == List.append(&2,Bool,Codec.collect(n,past,word),tail) : +List<Bool>}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit,rest}: append_collect(k,rest,Con{bit,past},tail)

def get_occurrence(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),+state: Residual.State,
  +unread: Word(Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)))),
  valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool},
  exact: {Native.reached(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper)) == state : Residual.State}) ->
  Occurs.Occurrence(seen,1n+bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),upper,
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),unread,state):
  +rows = Nat.add(seen,1n+bottom)
  %exact : Occurs.Occurrence(seen,1n+bottom,suffix,Live.key(rows,suffix,done,playable,cap),upper,Live.prefix_bits(rows,seen,done,upper),unread,_)
  Occurs.codec_row_sweep_reference_occurrence(seen,bottom,suffix,playable,cap,done,upper,unread,valid)

def Readout(+query: Query,+word: Word(width(query))) -> Data:
  {Ref.copies(width(query),word,boards(width(query),query)) == Codec.size(Ref.read_word(~Query,~rule,width(query),query,word)) : Nat}

def exact_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),state: Residual.State,
  +unread: Word(Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)))),
  ready: Ready(Query{seen,bottom,suffix,playable,cap,done,upper,state})) ->
  Readout(Query{seen,bottom,suffix,playable,cap,done,upper,state},unread):
  match state:
    case Residual.Rejected{}:
      (_,(_,dead)) = ready
      Empty.absurd(Readout(Query{seen,bottom,suffix,playable,cap,done,upper,Residual.Rejected{}},unread),dead)
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      (valid,(exact,_)) = ready
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +q : Query = Query{seen,bottom,suffix,playable,cap,done,upper,state}
      +n = width(q)
      +items = raw(q)
      +saved = Ref.seen(Route.grow(prefix(q),Ref.Root{}))
      +leaf = Codec.collect(n,saved,unread)
      +bits = List.append(&2,Bool,Codec.collect(n,[],unread),saved)
      +target = Codec.size(Catalog.structural(key(q),bits))
      Equal.trans(Nat,Ref.copies(n,unread,boards(n,q)),Ref.copies(n,unread,items),target,
        Equal.cong(+List<Word(n)>,Nat,Ref.copies(n,unread),boards(n,q),items,same_items(n,items)),
        Equal.trans(Nat,Ref.copies(n,unread,items),Codec.size(Catalog.structural(key(q),leaf)),target,
          get_occurrence(seen,bottom,suffix,playable,cap,done,upper,state,unread,valid,exact),
          Equal.cong(+List<Bool>,Nat,b => Codec.size(Catalog.structural(key(q),b)),leaf,bits,append_collect(n,unread,[],saved))))

def exact_width(+query: Query,+word: Word(width(query)),receipt: Ready(query)) -> Readout(query,word):
  Query{seen,bottom,suffix,playable,cap,done,upper,state} = query
  exact_state(seen,bottom,suffix,playable,cap,done,upper,state,word,receipt)

def known(+size: Nat,+query: Query,+word: Word(size),fit: {size == width(query) : Nat},receipt: Ready(query)) ->
  {Ref.copies(size,word,boards(size,query)) == Codec.size(Ref.read_word(~Query,~rule,size,query,word)) : Nat}:
  observe : @+w: Word(size) -> {Ref.copies(size,w,boards(size,query)) == Codec.size(Ref.read_word(~Query,~rule,size,query,w)) : Nat} =
    (%Equal.sym(Nat,size,width(query),fit) : @+w: Word(_) ->
       {Ref.copies(_,w,boards(_,query)) == Codec.size(Ref.read_word(~Query,~rule,_,query,w)) : Nat}
     +w => exact_width(query,w,receipt))
  observe(word)

def rule_exact(query: Query,+visited: +List<Bool>) ->
  {rule(query,visited) == Catalog.structural(key(query),List.append(&2,Bool,visited,Ref.seen(Route.grow(prefix(query),Ref.Root{})))) : Bool}:
  match query:
    case Query{_,_,_,_,_,_,_,_}: {==}

def same_tree(n: Nat,+query: Query,+visited: +List<Bool>) ->
  {Codec.count(n,Codec.build(~Query,~rule,n,query,visited)) ==
    Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key(query),List.append(&2,Bool,visited,Ref.seen(Route.grow(prefix(query),Ref.Root{}))))) : Nat}:
  match n:
    case 0n:
      Equal.cong(Bool,Nat,Codec.size,rule(query,visited),
        Catalog.structural(key(query),List.append(&2,Bool,visited,Ref.seen(Route.grow(prefix(query),Ref.Root{})))),
        rule_exact(query,visited))
    case 1n++k:
      +saved = Ref.seen(Route.grow(prefix(query),Ref.Root{}))
      +a : +List<Bool> = Con{False{},visited}
      +b : +List<Bool> = Con{True{},visited}
      Sum.sum_exact(Codec.count(k,Codec.build(~Query,~rule,k,query,a)),Codec.count(k,Codec.build(~Query,~rule,k,query,b)),
        Codec.count(k,Codec.build(~Catalog.Key,~Catalog.structural,k,key(query),List.append(&2,Bool,a,saved))),
        Codec.count(k,Codec.build(~Catalog.Key,~Catalog.structural,k,key(query),List.append(&2,Bool,b,saved))),
        same_tree(k,query,a),same_tree(k,query,b))

def count_raw(+query: Query,receipt: Ready(query)) ->
  {List.length(&2,Word(width(query)),raw(query)) == Codec.count(width(query),
    Codec.build(~Catalog.Key,~Catalog.structural,width(query),key(query),Ref.seen(Route.grow(prefix(query),Ref.Root{})))) : Nat}:
  +n = width(query)
  +real = raw(query)
  +out = boards(n,query)
  +local = Codec.count(n,Codec.build(~Query,~rule,n,query,[]))
  +target = Codec.count(n,Codec.build(~Catalog.Key,~Catalog.structural,n,key(query),Ref.seen(Route.grow(prefix(query),Ref.Root{}))))
  Equal.trans(Nat,List.length(&2,Word(n),real),List.length(&2,Word(n),out),target,
    Equal.cong(+List<Word(n)>,Nat,List.length(&2,Word(n)),real,out,Equal.sym(+List<Word(n)>,out,real,same_items(n,real))),
    Equal.trans(Nat,List.length(&2,Word(n),out),local,target,
      Ref.codec_word_population_count_sized(~Query,~width,~rule,~boards,~Ready,~known,n,Ref.Root{},query,receipt,{==}),
      same_tree(n,query,[])))

def live_count(+seen: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,
  +done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),state: Residual.State,
  valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool},
  exact: {Native.reached(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper)) == state : Residual.State},
  stripped_length: Support.StripLength(seen,1n+bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),upper,state)) ->
  Laws.CountAt(seen,1n+bottom,suffix,Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +q : Query = Query{seen,bottom,suffix,playable,cap,done,upper,Residual.Live{common,occupied,current,left,residue}}
      +rows = Nat.add(seen,1n+bottom)
      +quota = Residue.quota(key(q))
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,1n+bottom,common,occupied,current,left,residue,Factors.OnDemand{})
      +items = Occurs.encoded(rows,suffix,quota,factors)
      +total = Codec.count(width(q),Codec.build(~Catalog.Key,~Catalog.structural,width(q),key(q),Ref.seen(Route.grow(prefix(q),Ref.Root{}))))
      Equal.trans(Nat,List.length(&2,Word(Nat.mul(1n+suffix,rows)),items),List.length(&2,Word(width(q)),raw(q)),total,
        stripped_length,count_raw(q,(valid,(exact,Unit{}))))

def Laws.codec_row_sweep_reference_replay_count(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  live_count(seen,bottom,suffix,playable,cap,done,upper,state,valid,{==},
    Support.codec_row_sweep_reference_strip_length(seen,bottom,suffix,playable,cap,done,upper,valid))
