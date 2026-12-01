import Base
import ../Tetris/BoardCodec.bend as Board
import ./BoardCodecLaws.bend as Rank
import ./CodecFiniteSumLaws.bend as Sum

# 330. Independent enumeration of physical bit rows

def Bits() -> Data:
  +List<Bool>

def tag(+bit: Bool,rows: +List<Bits()>) -> +List<Bits()>:
  match rows:
    case Nil{}: []
    case Con{head,tail}: Con{Con{bit,head},tag(bit,tail)}

def words(n: Nat) -> +List<Bits()>:
  match n:
    case 0n: Con{[],[]}
    case 1n+k:
      +tail = words(k)
      List.append(&2,Bits(),tag(False{},tail),tag(True{},tail))

def read(n: Nat,bits: Bits()) -> Word(n):
  match n bits:
    case 0n _: WNil{}
    case 1n+k Nil{}: Word.zero(1n+k)
    case 1n+k Con{head,tail}: WCon{head,read(k,tail)}

type Filter is Data:
  Filter{width: Nat, table: Board.Table<width>}

def member(filter: Filter,bits: Bits()) -> Bool:
  Filter{+n,table} = filter
  Board.accepted(n,table,read(n,bits))

def score(filter: Filter,bits: Bits()) -> Nat:
  Board.size(member(filter,bits))

# Guarantees: enumerating each physical word and testing its membership gives exactly the stored count of any counted tree.
# Why it matters: the labelled group counts can be compared to a direct physical-row enumeration without using rank or select.
law codec_row_words_counted_sum:
  for +n: Nat
  for +table: Board.Table<n>
  for checked: Rank.Counted(n,table)
  {Sum.sum(~Bits(),~Filter,~score,words(n),Filter{n,table}) == Board.count(n,table) : Nat}

def bits(n: Nat,word: Word(n)) -> Bits():
  match n word:
    case 0n WNil{}: []
    case 1n+k WCon{head,tail}: Con{head,bits(k,tail)}

def equal(a: Bits(),b: Bits()) -> Bool:
  match a b:
    case Nil{} Nil{}: True{}
    case Con{False{},xs} Con{False{},ys}: equal(xs,ys)
    case Con{True{},xs} Con{True{},ys}: equal(xs,ys)
    case _ _: False{}

def same(wanted: Bits(),found: Bits()) -> Nat:
  Board.size(equal(wanted,found))

# Guarantees: a typed physical word occurs exactly once in the explicit bit-row enumeration.
# Why it matters: summing concrete rows counts each choice once, and distinct words can be extended into distinct histories.
law codec_row_words_own_occurrence:
  for +n: Nat
  for +word: Word(n)
  {Sum.sum(~Bits(),~Bits(),~same,words(n),bits(n,word)) == 1n : Nat}

# Guarantees: converting a typed row to its bit list and back recovers every position.
# Why it matters: the independent evaluator reads the exact physical row emitted in the enumeration.
law codec_row_words_read_bits:
  for +n: Nat
  for +word: Word(n)
  {read(n,bits(n,word)) == word : Word(n)}
