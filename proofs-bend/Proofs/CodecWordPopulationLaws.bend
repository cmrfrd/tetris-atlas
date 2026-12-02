import Base
import ../Tetris/BoardCodec.bend as Codec

# 282. Counting a population of exact codec words

def agrees(+size: Nat,+query: Word(size),word: Word(size)) -> Bool:
  match size query word:
    case 0n WNil{} WNil{}: True{}
    case 1n+k WCon{False{},left} WCon{False{},right}: agrees(k,left,right)
    case 1n+k WCon{True{},left} WCon{True{},right}: agrees(k,left,right)
    case _ _ _: False{}

def copies(+size: Nat,+query: Word(size),items: +List<Word(size)>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Codec.size(agrees(size,query,head)),copies(size,query,tail))

def drop_head(-size: Nat,bit: Bool,items: +List<Word(1n+size)>) -> +List<Word(size)>:
  match bit items:
    case _ Nil{}: []
    case False{} Con{WCon{False{},tail},later}: Con{tail,drop_head(size,False{},later)}
    case True{} Con{WCon{True{},tail},later}: Con{tail,drop_head(size,True{},later)}
    case False{} Con{WCon{True{},_},later}: drop_head(size,False{},later)
    case True{} Con{WCon{False{},_},later}: drop_head(size,True{},later)

type Route is Data:
  Root{}
  Branch{bit: Bool,parent: Route}

def full_size(route: Route,left: Nat) -> Nat:
  match route:
    case Root{}: left
    case Branch{_,parent}: full_size(parent,1n+left)

def fill(+route: Route,+left: Nat,suffix: Word(left)) -> Word(full_size(route,left)):
  match route:
    case Root{}: suffix
    case Branch{bit,parent}: fill(parent,1n+left,WCon{bit,suffix})

def follow(+route: Route,+left: Nat,items: +List<Word(full_size(route,left))>) -> +List<Word(left)>:
  match route:
    case Root{}: items
    case Branch{bit,parent}: drop_head(left,bit,follow(parent,1n+left,items))

def BoardTest(~D: Data) -> Type:
  @+size: Nat -> @+context: D -> @+word: Word(size) -> Bool

def Boards(~D: Data) -> Type:
  @+size: Nat -> @+context: D -> +List<Word(size)>

def Known(~D: Data,~width: Nat,~test: BoardTest(~D),~boards: Boards(~D)) -> Type:
  @+size: Nat -> @+context: D -> @+word: Word(size) -> @_: {size == width : Nat} -> {copies(size,word,boards(size,context)) == Codec.size(test(size,context,word)) : Nat}

def seen(route: Route) -> +List<Bool>:
  match route:
    case Root{}: []
    case Branch{bit,parent}: Con{bit,seen(parent)}

def read_word(~D: Data,~rule: D -> +List<Bool> -> Bool,+size: Nat,+context: D,+word: Word(size)) -> Bool:
  rule(context,Codec.collect(size,[],word))

def SizedKnown(~D: Data,~width: D -> Nat,~test: BoardTest(~D),~boards: Boards(~D),~ready: @+context: D -> Data) -> Type:
  @+size: Nat -> @+context: D -> @+word: Word(size) -> @_: {size == width(context) : Nat} -> @_: ready(context) ->
    {copies(size,word,boards(size,context)) == Codec.size(test(size,context,word)) : Nat}

# Guarantees: a population with exact occurrences at its context's own width has the reference count at every matching route.
# Why it matters: width and readiness can be obtained from a live query whose available suffix depends on the cursor.
law codec_word_population_count_sized:
  for ~D: Data
  for ~width: D -> Nat
  for ~rule: D -> +List<Bool> -> Bool
  for ~boards: Boards(~D)
  for ~ready: @+context: D -> Data
  for ~known: SizedKnown(~D,~width,~read_word(~D,~rule),~boards,~ready)
  for +left: Nat
  for +route: Route
  for +context: D
  for receipt: ready(context)
  for same: {full_size(route,left) == width(context) : Nat}
  {List.length(&2,Word(left),follow(route,left,boards(full_size(route,left),context))) ==
    Codec.count(left,Codec.build(~D,~rule,left,context,seen(route))) : Nat}

# Guarantees: one correct occurrence per admitted word and zero otherwise give the exact number of suffixes in every reference prefix interval.
# Why it matters: finite physical populations can be related to dense reference counts without using a cardinality estimate.
law codec_word_population_count:
  for ~D: Data
  for ~width: Nat
  for ~rule: D -> +List<Bool> -> Bool
  for ~boards: Boards(~D)
  for ~known: Known(~D,~width,~read_word(~D,~rule),~boards)
  for +left: Nat
  for +route: Route
  for +context: D
  for same: {full_size(route,left) == width : Nat}
  {List.length(&2,Word(left),follow(route,left,boards(full_size(route,left),context))) ==
    Codec.count(left,Codec.build(~D,~rule,left,context,seen(route))) : Nat}
