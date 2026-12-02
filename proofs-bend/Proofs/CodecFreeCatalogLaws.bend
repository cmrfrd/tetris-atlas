import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFreeLaws.bend as Free
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepWordsLaws.bend as Words
import ./CodecWordPopulationLaws.bend as Ref

# 388. Catalog leaf membership on the untracked branch

def AtLeaf(+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+word: Word(Nat.mul(1n+suffix,rows)),
  +bits: +List<Bool>,state: Residual.State) -> Type:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +radix = Native.select(Native.catalog_remainder(key))
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      @_:{Call.tracks(rows,bottom,current,left,factors) == False{} : Bool} ->
        {Copies.copies(suffix,Words.decode(rows,1n+suffix,word),Free.histories(rows,suffix,radix,factors)) ==
          Codec.size(Catalog.structural(key,bits)) : Nat}

# Guarantees: at the actual live untracked dispatch, the history list contains the restored suffix layout once exactly when the original catalog leaf admits it.
# Why it matters: the explicit history and original structural tree now agree on every physical continuation of the saved prefix.
law codec_free_catalog_leaf_occurrence:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  -word = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  -tail = Nat.mul(suffix,rows)
  -bits = Codec.collect(Nat.add(1n+bottom,tail),Ref.seen(Route.grow(prefix,Ref.Root{})),Join.join(1n+bottom,tail,lower,rest))
  AtLeaf(rows,bottom,suffix,key,word,bits,Native.reached(key,prefix))
