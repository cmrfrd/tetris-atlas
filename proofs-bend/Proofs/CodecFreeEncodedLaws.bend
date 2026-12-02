import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreeSupportLaws.bend as Support
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFreeLaws.bend as NativeFree
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordsLaws.bend as Words
import ./CodecWordPopulationLaws.bend as Word

# 390. Packing and stripping the unrestricted output

def encode(+rows: Nat,+n: Nat,items: History.Histories(n)) -> +List<Word(Nat.mul(1n+n,rows))>:
  match items:
    case Nil{}: []
    case Con{head,rest}: Con{Words.encode(rows,1n+n,head),encode(rows,n,rest)}

# Guarantees: packing each rectangle preserves the occurrence count of every decoded board word.
# Why it matters: the row-oriented sweep and the column-oriented codec count the same layouts.
law codec_free_encoded_occurrences:
  for +n: Nat
  for +rows: Nat
  for +context: Trace.Context
  for +word: Word(Nat.mul(1n+n,rows))
  for +items: History.Histories(n)
  for supported: Support.Supported(n,rows,context,0n,items)
  {Word.copies(Nat.mul(1n+n,rows),word,encode(rows,n,items)) ==
    Copies.copies(n,Words.decode(rows,1n+n,word),items) : Nat}

def LengthAt(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +open = {1n+bottom : Nat}
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +items = NativeFree.histories(rows,suffix,radix,factors)
      +stripped = Suffix.strip(seen,open,tail,upper,encode(rows,suffix,items))
      {History.size(suffix,items) == List.length(&2,Word(Nat.add(open,tail)),stripped) : Nat}

# Guarantees: at every valid live catalog prefix, encoding the unrestricted history list and removing the observed top word preserves its length.
# Why it matters: the aggregate count can use the original suffix tree without losing any emitted board.
law codec_free_live_stripped_length:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  LengthAt(seen,bottom,suffix,key,upper,Native.reached(key,Live.prefix_bits(rows,seen,done,upper)))
