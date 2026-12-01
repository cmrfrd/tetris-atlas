import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofCanonicalPopulation.bend as CanonicalProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofWord.bend as Carrier
import ./CodecRoofWordLaws.bend as WordGrid
import ./WordEquality.bend as WordEq
import ./CodecWordPopulationLaws.bend as Words

def word_self(n: Nat,word: Word(n)) -> {Words.agrees(n,word,word) == True{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: word_self(k,tail)
    case 1n+k WCon{True{},tail}: word_self(k,tail)

def word_sound(n: Nat,a: Word(n),b: Word(n),eq: {Words.agrees(n,a,b) == True{} : Bool}) ->
  {a == b : Word(n)}:
  match n a b:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},+x} WCon{False{},+y}: WordEq.cons(k,False{},x,y,word_sound(k,x,y,eq))
    case 1n+k WCon{True{},+x} WCon{True{},+y}: WordEq.cons(k,True{},x,y,word_sound(k,x,y,eq))
    case 1n+k WCon{False{},x} WCon{True{},y}: Empty.absurd({WCon{False{},x} == WCon{True{},y} : Word(1n+k)},A.false_true(eq))
    case 1n+k WCon{True{},x} WCon{False{},y}: Empty.absurd({WCon{True{},x} == WCon{False{},y} : Word(1n+k)},A.false_true(eq))

def both_flags(+a: Bool,+b: Bool,left: {a == True{} : Bool} -> {b == True{} : Bool},
  right: {b == True{} : Bool} -> {a == True{} : Bool}) -> {a == b : Bool}:
  match a b:
    case True{} True{}: {==}
    case False{} False{}: {==}
    case False{} True{}: right({==})
    case True{} False{}: Equal.sym(Bool,False{},True{},left({==}))

def Grid20() -> Data:
  Grid.Grid(10n,20n)

def agrees_grid(+word: Word(200n),+board: Grid20(),eq: {Words.agrees(200n,word,WordGrid.encode(10n,board)) == True{} : Bool}) ->
  {Population.same(12n,10n,WordGrid.decode(10n,word),board) == True{} : Bool}:
  +view = WordGrid.decode(10n,word)
  +encoded = WordGrid.encode(10n,board)
  +restored = WordGrid.decode(10n,encoded)
  +actual = Equal.trans(Grid20(),view,restored,board,
    Equal.cong(Word(200n),Grid20(),bits => WordGrid.decode(10n,bits),word,encoded,word_sound(200n,word,encoded,eq)),
    WordGrid.codec_roof_word_decode_encode(10n,board))
  Equal.trans(Bool,Population.same(12n,10n,view,board),Population.same(12n,10n,board,board),True{},
    Equal.cong(Grid20(),Bool,grid => Population.same(12n,10n,grid,board),view,board,actual),
    Population.codec_roof_grid_same_self(12n,10n,board))

def agrees_word(+word: Word(200n),+board: Grid20(),eq: {Population.same(12n,10n,WordGrid.decode(10n,word),board) == True{} : Bool}) ->
  {Words.agrees(200n,word,WordGrid.encode(10n,board)) == True{} : Bool}:
  +view = WordGrid.decode(10n,word)
  +encoded = WordGrid.encode(10n,board)
  +restored = WordGrid.encode(10n,view)
  +actual = Equal.trans(Word(200n),encoded,restored,word,
    Equal.cong(Grid20(),Word(200n),grid => WordGrid.encode(10n,grid),board,view,
      Equal.sym(Grid20(),view,board,Population.codec_roof_grid_same_sound(12n,10n,view,board,eq))),
    WordGrid.codec_roof_word_encode_decode(10n,word))
  Equal.trans(Bool,Words.agrees(200n,word,encoded),Words.agrees(200n,word,word),True{},
    Equal.cong(Word(200n),Bool,bits => Words.agrees(200n,word,bits),encoded,word,actual),word_self(200n,word))

def compared(+word: Word(200n),+board: Grid20()) ->
  {Words.agrees(200n,word,WordGrid.encode(10n,board)) == Population.same(12n,10n,WordGrid.decode(10n,word),board) : Bool}:
  both_flags(Words.agrees(200n,word,WordGrid.encode(10n,board)),Population.same(12n,10n,WordGrid.decode(10n,word),board),
    eq => agrees_grid(word,board,eq),eq => agrees_word(word,board,eq))

def map_grid(+n: Nat,items: +List<Grid20()>) -> +List<Word(n)>:
  match items:
    case Nil{}: []
    case Con{head,tail}: Con{Grid.fit(n,200n,WordGrid.encode(10n,head)),map_grid(n,tail)}

def kept_length(+n: Nat,items: +List<Grid20()>) ->
  {List.length(&2,Word(n),map_grid(n,items)) == List.length(&2,Grid20(),items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{_,+tail}:
      Equal.cong(Nat,Nat,k => 1n+k,List.length(&2,Word(n),map_grid(n,tail)),List.length(&2,Grid20(),tail),kept_length(n,tail))

def word_size(flag: Bool) -> {Codec.size(flag) == Bool.pick(Nat,flag,1n,0n) : Nat}:
  match flag:
    case True{}: {==}
    case False{}: {==}

def mapped_copies(+word: Word(200n),items: +List<Grid20()>) ->
  {Words.copies(200n,word,map_grid(200n,items)) == Population.copies(12n,10n,WordGrid.decode(10n,word),items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +encoded = WordGrid.encode(10n,head)
      +body = Grid.fit(200n,200n,encoded)
      +flag = Words.agrees(200n,word,body)
      +bare = Words.agrees(200n,word,encoded)
      +wanted = Population.same(12n,10n,WordGrid.decode(10n,word),head)
      +before = Words.copies(200n,word,map_grid(200n,tail))
      +after = Population.copies(12n,10n,WordGrid.decode(10n,word),tail)
      +same = Equal.trans(Bool,flag,bare,wanted,
        Equal.cong(Word(200n),Bool,bits => Words.agrees(200n,word,bits),body,encoded,Carrier.fit_same(200n,encoded)),compared(word,head))
      Equal.trans(Nat,Nat.add(Codec.size(flag),before),Nat.add(Codec.size(wanted),before),Nat.add(Bool.pick(Nat,wanted,1n,0n),after),
        Equal.cong(Bool,Nat,flag => Nat.add(Codec.size(flag),before),flag,wanted,same),
        Equal.trans(Nat,Nat.add(Codec.size(wanted),before),Nat.add(Bool.pick(Nat,wanted,1n,0n),before),
          Nat.add(Bool.pick(Nat,wanted,1n,0n),after),
          Equal.cong(Nat,Nat,n => Nat.add(n,before),Codec.size(wanted),Bool.pick(Nat,wanted,1n,0n),word_size(wanted)),
          Equal.cong(Nat,Nat,Nat.add(Bool.pick(Nat,wanted,1n,0n)),before,after,mapped_copies(word,tail))))
