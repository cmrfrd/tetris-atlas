import Base
import ./Equality.bend as Eq
import ./CodecRoofPrefixLaws.bend as PhysicalPrefix
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofWordPrefixLaws.bend as Prefix
import ./CodecWordPopulation.bend as Count
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRoofWordInterval.bend as Interval
import ./CodecRoofWordIntervalLaws.bend as Project

import ./CodecRoofWordScopeLaws.bend as Laws

def self(n: Nat,word: Word(n)) -> {Words.agrees(n,word,word) == True{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: self(k,tail)
    case 1n+k WCon{True{},tail}: self(k,tail)

def add_positive(flag: Bool,+value: Nat,known: {Nat.is_lt(0n,value) == True{} : Bool}) ->
  {Nat.is_lt(0n,Nat.add(Codec.size(flag),value)) == True{} : Bool}:
  match flag:
    case False{}: known
    case True{}: {==}

def first(+n: Nat,+word: Word(n),+tail: +List<Word(n)>) ->
  {Nat.is_lt(0n,Words.copies(n,word,Con{word,tail})) == True{} : Bool}:
  %Equal.sym(Bool,Words.agrees(n,word,word),True{},self(n,word)) :
    {Nat.is_lt(0n,Nat.add(Codec.size(_),Words.copies(n,word,tail))) == True{} : Bool}
  {==}

def after_seen(+n: Nat,+word: Word(n),seen: +List<Word(n)>,+items: +List<Word(n)>,
  known: {Nat.is_lt(0n,Words.copies(n,word,items)) == True{} : Bool}) ->
  {Nat.is_lt(0n,Words.copies(n,word,List.reverse.go(&2,Word(n),seen,items))) == True{} : Bool}:
  match seen:
    case Nil{}: known
    case Con{+head,+tail}:
      after_seen(n,word,tail,Con{head,items},add_positive(Words.agrees(n,word,head),Words.copies(n,word,items),known))

def all_after(~D: Data,~width: Nat,~boards: Words.Boards(~D),~prefix: Laws.PrefixOf(~D),~support: Laws.Support(~D,~width,~boards,~prefix),
  +route: Words.Route,+left: Nat,+data: D,rest: +List<Word(Words.full_size(route,left))>,
  +seen: +List<Word(Words.full_size(route,left))>,
  +whole: {List.reverse.go(&2,Word(Words.full_size(route,left)),seen,rest) == boards(Words.full_size(route,left),data) :
    +List<Word(Words.full_size(route,left))>},+at: {Words.full_size(route,left) == width : Nat},
  +same: {prefix(data) == Project.forward(route,[]) : +List<Bool>}) -> Project.AllObserved(route,left,rest):
  match rest:
    case Nil{}: Unit{}
    case Con{+head,+tail}:
      +n = Words.full_size(route,left)
      +raw = List.reverse.go(&2,Word(n),seen,Con{head,tail})
      +orig = boards(n,data)
      +a = Nat.is_lt(0n,Words.copies(n,head,raw))
      +b = Nat.is_lt(0n,Words.copies(n,head,orig))
      +present = Equal.trans(Bool,b,a,True{},
        Equal.cong(+List<Word(n)>,Bool,items => Nat.is_lt(0n,Words.copies(n,head,items)),orig,raw,Equal.sym(+List<Word(n)>,raw,orig,whole)),
        after_seen(n,head,seen,Con{head,tail},first(n,head,tail)))
      +from = Prefix.observe(n,head,prefix(data))
      +to = Prefix.observe(n,head,Project.forward(route,[]))
      +observes = Equal.trans(Bool,to,from,True{},Equal.cong(+List<Bool>,Bool,p => Prefix.observe(n,head,p),Project.forward(route,[]),prefix(data),
        Equal.sym(+List<Bool>,prefix(data),Project.forward(route,[]),same)),support(n,data,head,at,present))
      (observes,all_after(~D,~width,~boards,~prefix,~support,route,left,data,tail,Con{head,seen},whole,at,same))

def Laws.codec_roof_population_observes_prefix(D,width,boards,prefix,support,route,left,data,at,same):
  all_after(~D,~width,~boards,~prefix,~support,route,left,data,boards(Words.full_size(route,left),data),[],{==},at,same)

def pushed(route: Words.Route,+before: +List<Bool>,+after: +List<Bool>) ->
  {Project.forward(route,List.append(&2,Bool,before,after)) ==
    List.append(&2,Bool,Project.forward(route,before),after) : +List<Bool>}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{bit,parent}: pushed(parent,Con{bit,before},after)

def extend(+origin: Words.Route,+current: Words.Route,+before: +List<Bool>,bit: Bool,
  holds: {Project.forward(current,[]) == Project.forward(origin,before) : +List<Bool>}) ->
  {Project.forward(Words.Branch{bit,current},[]) == Project.forward(origin,List.append(&2,Bool,before,Con{bit,[]})) : +List<Bool>}:
  +extra : +List<Bool> = Con{bit,[]}
  +from = Project.forward(current,extra)
  +first = List.append(&2,Bool,Project.forward(current,[]),extra)
  +next = List.append(&2,Bool,Project.forward(origin,before),extra)
  +want = Project.forward(origin,List.append(&2,Bool,before,extra))
  Equal.trans(+List<Bool>,from,first,want,pushed(current,[],extra),
    Equal.trans(+List<Bool>,first,next,want,
      Equal.cong(+List<Bool>,+List<Bool>,prefix => List.append(&2,Bool,prefix,extra),Project.forward(current,[]),Project.forward(origin,before),holds),
      Equal.sym(+List<Bool>,want,next,pushed(origin,before,extra))))

def and_intro(+a: Bool,+b: Bool,first: {a == True{} : Bool},last: {b == True{} : Bool}) ->
  {Bool.and(a,b) == True{} : Bool}:
  Equal.trans(Bool,Bool.and(a,b),b,True{},Equal.cong(Bool,Bool,value => Bool.and(value,b),a,True{},first),last)

def shorter(n: Nat,word: Word(n),prefix: +List<Bool>,+tail: +List<Bool>,
  +known: {Prefix.observe(n,word,List.append(&2,Bool,prefix,tail)) == True{} : Bool}) ->
  {Prefix.observe(n,word,prefix) == True{} : Bool}:
  match n word prefix:
    case 0n WNil{} _: {==}
    case 1n+k WCon{_,_} Nil{}: {==}
    case 1n++k WCon{+cell,+rest} Con{+bit,+before}:
      +first = PhysicalPrefix.agrees(bit,cell)
      +later = Prefix.observe(k,rest,List.append(&2,Bool,before,tail))
      and_intro(first,Prefix.observe(k,rest,before),Eq.and_left(first,later,known),
        shorter(k,rest,before,tail,Eq.and_right(first,later,known)))

def observes_origin(+origin: Words.Route,+current: Words.Route,+before: +List<Bool>,
  holds: {Project.forward(current,[]) == Project.forward(origin,before) : +List<Bool>}) ->
  {Prefix.observe(Words.full_size(current,0n),Words.fill(current,0n,WNil{}),Project.forward(origin,[])) == True{} : Bool}:
  +n = Words.full_size(current,0n)
  +word = Words.fill(current,0n,WNil{})
  +from = Project.forward(current,[])
  +wanted = Project.forward(origin,[])
  +matched = Project.forward(origin,before)
  +both = List.append(&2,Bool,wanted,before)
  +changed = Equal.trans(+List<Bool>,from,matched,both,holds,pushed(origin,[],before))
  shorter(n,word,wanted,before,
    Equal.trans(Bool,Prefix.observe(n,word,both),Prefix.observe(n,word,from),True{},
      Equal.cong(+List<Bool>,Bool,p => Prefix.observe(n,word,p),both,from,Equal.sym(+List<Bool>,from,both,changed)),
      Interval.accepts_path(current,0n,WNil{})))

def ancestor_observed(+origin: Words.Route,+current: Words.Route,+before: +List<Bool>,+wanted: +List<Bool>,
  follows: {Project.forward(current,[]) == Project.forward(origin,before) : +List<Bool>},
  same: {wanted == Project.forward(origin,[]) : +List<Bool>}) ->
  {Prefix.observe(Words.full_size(current,0n),Words.fill(current,0n,WNil{}),wanted) == True{} : Bool}:
  +n = Words.full_size(current,0n)
  +bits = Words.fill(current,0n,WNil{})
  Equal.trans(Bool,Prefix.observe(n,bits,wanted),Prefix.observe(n,bits,Project.forward(origin,[])),True{},
    Equal.cong(+List<Bool>,Bool,p => Prefix.observe(n,bits,p),wanted,Project.forward(origin,[]),same),observes_origin(origin,current,before,follows))

def same_subtree(~D: Data,~E: Data,~map: D -> E,~width: Nat,~prefix: Laws.PrefixOf(~D),
  ~a: D -> +List<Bool> -> Bool,~b: E -> +List<Bool> -> Bool,
  ~agrees: Laws.AgreesOn(~D,~E,~map,~width,~prefix,~Words.read_word(~D,~a),~Words.read_word(~E,~b)),
  left: Nat,+current: Words.Route,+origin: Words.Route,+before: +List<Bool>,+context: D,
  +at: {Words.full_size(current,left) == width : Nat},+follows: {Project.forward(current,[]) == Project.forward(origin,before) : +List<Bool>},
  +same: {prefix(context) == Project.forward(origin,[]) : +List<Bool>}) ->
  {Codec.build(~D,~a,left,context,Words.seen(current)) ==
    Codec.build(~E,~b,left,map(context),Words.seen(current)) : Codec.Table<left>}:
  match left:
    case 0n:
      +full = Words.full_size(current,0n)
      +bits = Words.fill(current,0n,WNil{})
      +raw = Codec.collect(full,[],bits)
      +visited = Words.seen(current)
      +reads = Count.collect_fill(current,0n,WNil{})
      +checks = agrees(full,context,bits,at,ancestor_observed(origin,current,before,prefix(context),follows,same))
      +from = Codec.leaf(a(context,visited))
      +source = Codec.leaf(a(context,raw))
      +other = Codec.leaf(b(map(context),raw))
      +target = Codec.leaf(b(map(context),visited))
      Equal.trans(Codec.Table<0n>,from,source,target,
        Equal.cong(+List<Bool>,Codec.Table<0n>,word => Codec.leaf(a(context,word)),visited,raw,
          Equal.sym(+List<Bool>,raw,visited,reads)),
        Equal.trans(Codec.Table<0n>,source,other,target,Equal.cong(Bool,Codec.Table<0n>,flag => Codec.leaf(flag),a(context,raw),b(map(context),raw),checks),
          Equal.cong(+List<Bool>,Codec.Table<0n>,word => Codec.leaf(b(map(context),word)),raw,visited,reads)))
    case 1n++k:
      +zero : Words.Route = Words.Branch{False{},current}
      +one : Words.Route = Words.Branch{True{},current}
      +none = List.append(&2,Bool,before,[False{}])
      +one_more = List.append(&2,Bool,before,[True{}])
      +l = Codec.build(~D,~a,k,context,Words.seen(zero))
      +r = Codec.build(~D,~a,k,context,Words.seen(one))
      +new_l = Codec.build(~E,~b,k,map(context),Words.seen(zero))
      +new_r = Codec.build(~E,~b,k,map(context),Words.seen(one))
      Equal.trans(Codec.Table<1n+k>,Codec.fork(k,l,r),Codec.fork(k,new_l,r),Codec.fork(k,new_l,new_r),
        Equal.cong(Codec.Table<k>,Codec.Table<1n+k>,branch => Codec.fork(k,branch,r),l,new_l,
          same_subtree(~D,~E,~map,~width,~prefix,~a,~b,~agrees,k,zero,origin,none,context,at,extend(origin,current,before,False{},follows),same)),
        Equal.cong(Codec.Table<k>,Codec.Table<1n+k>,branch => Codec.fork(k,new_l,branch),r,new_r,
          same_subtree(~D,~E,~map,~width,~prefix,~a,~b,~agrees,k,one,origin,one_more,context,at,extend(origin,current,before,True{},follows),same)))

def Laws.codec_roof_prefix_rules_tree_same(D,E,map,width,prefix,a,b,agrees,left,route,context,at,same):
  same_subtree(~D,~E,~map,~width,~prefix,~a,~b,~agrees,left,route,route,[],context,at,{==},same)

def Laws.codec_roof_prefix_rules_count_same(D,E,map,width,prefix,a,b,agrees,left,route,context,at,same):
  Equal.cong(Codec.Table<left>,Nat,Codec.count(left),Codec.build(~D,~a,left,context,Words.seen(route)),
    Codec.build(~E,~b,left,map(context),Words.seen(route)),
    Laws.codec_roof_prefix_rules_tree_same(~D,~E,~map,~width,~prefix,~a,~b,~agrees,left,route,context,at,same))
