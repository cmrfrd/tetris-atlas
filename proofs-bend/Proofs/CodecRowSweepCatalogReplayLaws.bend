import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepWordsLaws.bend as Words
import ./CodecWordPopulationLaws.bend as Ref

# 368. Catalog admission at the restored row-sweep cursor

def CatalogGate(+rows: Nat,+open: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,+done: +List<Word(rows)>,
  +word: Word(Nat.mul(1n+suffix,rows)),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +key = Live.key(rows,suffix,done,playable,cap)
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +ctx = Trace.factor_context(quota,factors)
      +pending = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
      +fixed = Replay.fixed_cells(rows,suffix,pending,ctx,0n)
      +bits = Codec.collect(Nat.mul(Live.columns(rows,suffix,done),rows),[],Live.prepend_columns(rows,suffix,done,word))
      {Population.accepted(rows,suffix,ctx,Need.need(factors),word) == Bool.and(fixed,Catalog.structural(key,bits)) : Bool}

# Guarantees: a restored suffix passes the live replay with residue exactly when its fixed cells and the original packed catalog rule pass.
# Why it matters: the replay supplies the catalog board predicate needed to verify the native suffix count.
law codec_row_sweep_catalog_replay:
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
  -state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  CatalogGate(rows,1n+bottom,suffix,playable,cap,done,Restored.word(seen,1n+bottom,suffix,upper,lower,rest),state)

def ExactCatalogGate(+rows: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,
  +word: Word(Nat.mul(1n+suffix,rows)),+bits: +List<Bool>,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      {Population.accepted(rows,suffix,Trace.factor_context(quota,factors),Need.need(factors),word) == Catalog.structural(key,bits) : Bool}

def packed_bits(+rows: Nat,+suffix: Nat,+done: +List<Word(rows)>,word: Word(Nat.mul(1n+suffix,rows))) -> +List<Bool>:
  Codec.collect(Nat.mul(Live.columns(rows,suffix,done),rows),[],Live.prepend_columns(rows,suffix,done,word))

# Guarantees: at a live cursor, restoring the consumed cells and replaying the suffix accepts exactly the original catalog completions.
# Why it matters: the accepted word population can be counted against the original structural-subtree mass without an extra mask test.
law codec_row_sweep_exact_catalog_replay:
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
  -state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  -word = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  ExactCatalogGate(rows,1n+bottom,suffix,key,word,packed_bits(rows,suffix,done,word),state)

# Guarantees: the restored live replay gives the exact structural leaf decision from the unread suffix and saved reference prefix.
# Why it matters: the count comparison can use the original catalog leaf rule starting at the prefix, without rescanning its completed columns.
law codec_row_sweep_exact_leaf_replay:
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
  -open : Nat = 1n+bottom
  -rows = Nat.add(seen,open)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  -state = Native.reached(key,prefix)
  -word = Restored.word(seen,open,suffix,upper,lower,rest)
  -remaining = Nat.mul(suffix,rows)
  -bits = Codec.collect(Nat.add(open,remaining),Ref.seen(Route.grow(prefix,Ref.Root{})),Join.join(open,remaining,lower,rest))
  ExactCatalogGate(rows,open,suffix,key,word,bits,state)
