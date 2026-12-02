import Base
import ../Tetris/CodecPrefix.bend as Join
import ./CodecWordPopulationLaws.bend as Words

# 371. Counting a population with one fixed top slice

def width(+seen: Nat,+open: Nat,tail: Nat) -> Nat:
  Nat.add(Nat.add(seen,open),tail)

def restore(seen: Nat,+open: Nat,+tail: Nat,top: Word(seen),suffix: Word(Nat.add(open,tail))) -> Word(width(seen,open,tail)):
  match seen top:
    case 0n WNil{}: suffix
    case 1n+k WCon{bit,rest}: WCon{bit,restore(k,open,tail,rest,suffix)}

def agrees(seen: Nat,+open: Nat,+tail: Nat,top: Word(seen),word: Word(width(seen,open,tail))) -> Bool:
  match seen top word:
    case 0n WNil{} _: True{}
    case 1n+k WCon{False{},head} WCon{False{},rest}: agrees(k,open,tail,head,rest)
    case 1n+k WCon{True{},head} WCon{True{},rest}: agrees(k,open,tail,head,rest)
    case _ _ _: False{}

def Supported(+seen: Nat,+open: Nat,+tail: Nat,+top: Word(seen),items: +List<Word(width(seen,open,tail))>) -> Data:
  match items:
    case Nil{}: Unit
    case Con{head,rest}: Sigma<&2,&2,{agrees(seen,open,tail,top,head) == True{} : Bool},_ => Supported(seen,open,tail,top,rest)>

def strip(seen: Nat,+open: Nat,+tail: Nat,top: Word(seen),items: +List<Word(width(seen,open,tail))>) ->
  +List<Word(Nat.add(open,tail))>:
  match seen top:
    case 0n WNil{}: items
    case 1n+k WCon{bit,rest}: strip(k,open,tail,rest,Words.drop_head(width(k,open,tail),bit,items))

# Guarantees: stripping a fixed top slice preserves the occurrence count of any corresponding unread suffix.
# Why it matters: structurally admitted suffixes can be counted without retaining their fixed prefix bits.
law codec_row_sweep_suffix_occurrences:
  for +seen: Nat
  for +open: Nat
  for +tail: Nat
  for +top: Word(seen)
  for +items: +List<Word(width(seen,open,tail))>
  for +word: Word(Nat.add(open,tail))
  {Words.copies(Nat.add(open,tail),word,strip(seen,open,tail,top,items)) ==
    Words.copies(width(seen,open,tail),restore(seen,open,tail,top,word),items) : Nat}

# Guarantees: stripping a supported fixed top slice preserves the population's length.
# Why it matters: each retained full word contributes one unread suffix.
law codec_row_sweep_suffix_length:
  for +seen: Nat
  for +open: Nat
  for +tail: Nat
  for +top: Word(seen)
  for +items: +List<Word(width(seen,open,tail))>
  for supported: Supported(seen,open,tail,top,items)
  {List.length(&2,Word(width(seen,open,tail)),items) ==
    List.length(&2,Word(Nat.add(open,tail)),strip(seen,open,tail,top,items)) : Nat}

# Guarantees: restoring a suffix split into the lower column and remaining columns produces exactly the adjoining packed layout.
# Why it matters: the occurrence proof and the real replay use the same restored word.
law codec_row_sweep_suffix_restore:
  for +seen: Nat
  for +open: Nat
  for +tail: Nat
  for +top: Word(seen)
  for +lower: Word(open)
  for +rest: Word(tail)
  {restore(seen,open,tail,top,Join.join(open,tail,lower,rest)) ==
    Join.join(Nat.add(seen,open),tail,Join.join(seen,open,top,lower),rest) : Word(width(seen,open,tail))}
