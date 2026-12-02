import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Arith

import ./CodecWordPopulationLaws.bend as Laws

def partition_length(+size: Nat,items: +List<Word(1n+size)>) ->
  {List.length(&2,Word(1n+size),items) == Nat.add(List.length(&2,Word(size),Laws.drop_head(size,False{},items)),
    List.length(&2,Word(size),Laws.drop_head(size,True{},items))) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{WCon{False{},_},+later}:
      +a = List.length(&2,Word(size),Laws.drop_head(size,False{},later))
      +b = List.length(&2,Word(size),Laws.drop_head(size,True{},later))
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Word(1n+size),later),Nat.add(a,b),partition_length(size,later))
    case Con{WCon{True{},_},+later}:
      +a = List.length(&2,Word(size),Laws.drop_head(size,False{},later))
      +b = List.length(&2,Word(size),Laws.drop_head(size,True{},later))
      Equal.trans(Nat,1n+List.length(&2,Word(1n+size),later),1n+Nat.add(a,b),Nat.add(a,1n+b),
        Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Word(1n+size),later),Nat.add(a,b),partition_length(size,later)),
        Equal.sym(Nat,Nat.add(a,1n+b),1n+Nat.add(a,b),A.add_succ(a,b)))

def branch_copies(+size: Nat,bit: Bool,+query: Word(size),items: +List<Word(1n+size)>) ->
  {Laws.copies(size,query,Laws.drop_head(size,bit,items)) == Laws.copies(1n+size,WCon{bit,query},items) : Nat}:
  match bit items:
    case _ Nil{}: {==}
    case False{} Con{WCon{False{},+tail},+later}:
      Equal.cong(Nat,Nat,n => Nat.add(Codec.size(Laws.agrees(size,query,tail)),n),
        Laws.copies(size,query,Laws.drop_head(size,False{},later)),Laws.copies(1n+size,WCon{False{},query},later),branch_copies(size,False{},query,later))
    case True{} Con{WCon{True{},+tail},+later}:
      Equal.cong(Nat,Nat,n => Nat.add(Codec.size(Laws.agrees(size,query,tail)),n),
        Laws.copies(size,query,Laws.drop_head(size,True{},later)),Laws.copies(1n+size,WCon{True{},query},later),branch_copies(size,True{},query,later))
    case False{} Con{WCon{True{},_},later}: branch_copies(size,False{},query,later)
    case True{} Con{WCon{False{},_},later}: branch_copies(size,True{},query,later)

def empty_width(items: +List<Word(0n)>) ->
  {List.length(&2,Word(0n),items) == Laws.copies(0n,WNil{},items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{WNil{},+later}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Word(0n),later),Laws.copies(0n,WNil{},later),empty_width(later))

def occurrence(route: Laws.Route,+left: Nat,+items: +List<Word(Laws.full_size(route,left))>,+suffix: Word(left)) ->
  {Laws.copies(left,suffix,Laws.follow(route,left,items)) == Laws.copies(Laws.full_size(route,left),Laws.fill(route,left,suffix),items) : Nat}:
  match route:
    case Laws.Root{}: {==}
    case Laws.Branch{+bit,+parent}:
      +tail = Laws.follow(parent,1n+left,items)
      +word : Word(1n+left) = WCon{bit,suffix}
      +full = Laws.full_size(parent,1n+left)
      Equal.trans(Nat,Laws.copies(left,suffix,Laws.drop_head(left,bit,tail)),Laws.copies(1n+left,word,tail),
        Laws.copies(full,Laws.fill(parent,1n+left,word),items),branch_copies(left,bit,suffix,tail),occurrence(parent,1n+left,items,word))

def restricted(~D: Data,~test: Laws.BoardTest(~D),left: Nat,+route: Laws.Route,+context: D) -> Nat:
  match left:
    case 0n: Codec.size(test(Laws.full_size(route,0n),context,Laws.fill(route,0n,WNil{})))
    case 1n++k: Nat.add(restricted(~D,~test,k,Laws.Branch{False{},route},context),restricted(~D,~test,k,Laws.Branch{True{},route},context))

def witnessed(~D: Data,~width: D -> Nat,~test: Laws.BoardTest(~D),~boards: Laws.Boards(~D),~ready: @+context: D -> Data,
  ~known: Laws.SizedKnown(~D,~width,~test,~boards,~ready),
  left: Nat,+route: Laws.Route,+context: D,+receipt: ready(context),+same: {Laws.full_size(route,left) == width(context) : Nat}) ->
  {List.length(&2,Word(left),Laws.follow(route,left,boards(Laws.full_size(route,left),context))) == restricted(~D,~test,left,route,context) : Nat}:
  match left:
    case 0n:
      +full = Laws.full_size(route,0n)
      +items = boards(full,context)
      +kept = Laws.follow(route,0n,items)
      +full_word = Laws.fill(route,0n,WNil{})
      +observed = Laws.copies(0n,WNil{},kept)
      +matched = Laws.copies(full,full_word,items)
      +expected = Codec.size(test(full,context,full_word))
      Equal.trans(Nat,List.length(&2,Word(0n),kept),observed,expected,empty_width(kept),
        Equal.trans(Nat,observed,matched,expected,occurrence(route,0n,items,WNil{}),known(full,context,full_word,same,receipt)))
    case 1n++k:
      +full = Laws.full_size(route,1n+k)
      +items = Laws.follow(route,1n+k,boards(full,context))
      +a = List.length(&2,Word(k),Laws.drop_head(k,False{},items))
      +b = List.length(&2,Word(k),Laws.drop_head(k,True{},items))
      +x = restricted(~D,~test,k,Laws.Branch{False{},route},context)
      +y = restricted(~D,~test,k,Laws.Branch{True{},route},context)
      Equal.trans(Nat,List.length(&2,Word(1n+k),items),Nat.add(a,b),Nat.add(x,y),partition_length(k,items),
        Arith.sum_exact(a,b,x,y,
          witnessed(~D,~width,~test,~boards,~ready,~known,k,Laws.Branch{False{},route},context,receipt,same),
          witnessed(~D,~width,~test,~boards,~ready,~known,k,Laws.Branch{True{},route},context,receipt,same)))

def collect_fill(route: Laws.Route,+left: Nat,+suffix: Word(left)) ->
  {Codec.collect(Laws.full_size(route,left),[],Laws.fill(route,left,suffix)) == Codec.collect(left,Laws.seen(route),suffix) : +List<Bool>}:
  match route:
    case Laws.Root{}: {==}
    case Laws.Branch{bit,parent}: collect_fill(parent,1n+left,WCon{bit,suffix})

def reference(~D: Data,~rule: D -> +List<Bool> -> Bool,left: Nat,+route: Laws.Route,+context: D) ->
  {restricted(~D,~Laws.read_word(~D,~rule),left,route,context) == Codec.count(left,Codec.build(~D,~rule,left,context,Laws.seen(route))) : Nat}:
  match left:
    case 0n:
      +full = Laws.full_size(route,0n)
      +raw = Codec.collect(full,[],Laws.fill(route,0n,WNil{}))
      +prefix = Laws.seen(route)
      Equal.cong(+List<Bool>,Nat,bits => Codec.size(rule(context,bits)),raw,prefix,collect_fill(route,0n,WNil{}))
    case 1n++k:
      +a : Laws.Route = Laws.Branch{False{},route}
      +b : Laws.Route = Laws.Branch{True{},route}
      Arith.sum_exact(restricted(~D,~Laws.read_word(~D,~rule),k,a,context),restricted(~D,~Laws.read_word(~D,~rule),k,b,context),
        Codec.count(k,Codec.build(~D,~rule,k,context,Laws.seen(a))),Codec.count(k,Codec.build(~D,~rule,k,context,Laws.seen(b))),
        reference(~D,~rule,k,a,context),reference(~D,~rule,k,b,context))

def Laws.codec_word_population_count_sized(D,width,rule,boards,ready,known,left,route,context,receipt,same):
  +view = Laws.follow(route,left,boards(Laws.full_size(route,left),context))
  +value = restricted(~D,~Laws.read_word(~D,~rule),left,route,context)
  +tree = Codec.build(~D,~rule,left,context,Laws.seen(route))
  Equal.trans(Nat,List.length(&2,Word(left),view),value,Codec.count(left,tree),
    witnessed(~D,~width,~Laws.read_word(~D,~rule),~boards,~ready,~known,left,route,context,receipt,same),reference(~D,~rule,left,route,context))

def Laws.codec_word_population_count(D,width,rule,boards,known,left,route,context,same):
  Laws.codec_word_population_count_sized(~D,~(_ => width),~rule,~boards,~(+unused => Unit),
    ~(+size => +ctx => +word => exact => _ => known(size,ctx,word,exact)),left,route,context,Unit{},same)
