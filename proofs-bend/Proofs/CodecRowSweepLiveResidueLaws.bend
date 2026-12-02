import Base
import ./CodecRowSweepTraceLaws.bend as Trace
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepPrefixResidueLaws.bend as Prefix
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecRowSweepWordPopulationLaws.bend as Population

# 347. Residue of a live cursor with a typed partial-column prefix

def quota(key: Catalog.Key) -> Nat:
  Native.quota(Native.select(Native.catalog_remainder(key)))

def NaturalResidue(+consumed: Nat,+quota: Nat,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{_,_,_,_,residue}: {U32.to_nat(residue) == Nat.mod(consumed,1n+quota) : Nat}

# Guarantees: the live cursor's native residue converts to the exact remainder of the consumed prefix.
# Why it matters: the restored residue correction can use the actual catalog cursor and its modulus.
law codec_row_sweep_live_natural_residue:
  for +key: Catalog.Key
  for +bits: +List<Bool>
  NaturalResidue(Native.cells(Catalog.width(key),bits),quota(key),Native.reached(key,bits))

def Gate(+rows: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+total: Nat,
  +word: Word(Nat.mul(1n+suffix,rows)),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +ctx = Trace.factor_context(quota,prefix)
      +result = Replay.replay(suffix,ctx,Layout.decode(rows,1n+suffix,word),0n)
      {Population.accepted(rows,suffix,ctx,Prefix.need(prefix),word) ==
        Bool.and(Residue.succeeded(suffix,result),Nat.is_eq(Nat.mod(total,1n+quota),0n)) : Bool}

# Guarantees: the complete board's catalog count equals the bits consumed by the live cursor plus the unread cells of its suffix.
# Why it matters: the restored rectangle can be checked against the catalog's full-board population without an assumed count.
law codec_row_sweep_live_complete_cell_split:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for bounded: {Nat.is_le(Nat.add(seen,1n+bottom),32n) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -width = Live.columns(rows,suffix,done)
  -continuation = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  {Residue.catalog_cells(rows,width,Live.prepend_columns(rows,suffix,done,continuation)) ==
    Nat.add(Native.cells(Nat.mul(width,rows),Live.prefix_bits(rows,seen,done,upper)),
      Restored.unread(1n+bottom,Nat.mul(suffix,rows),lower,rest)) : Nat}

# Guarantees: at the actual live cursor for whole columns followed by a partial column, the restored continuation's residue check agrees with the full-board test.
# Why it matters: the live proof derives both the residue and cell-split premises from the supplied physical words.
law codec_row_sweep_live_restored_residue:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +holes: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +lower: Word(1n+bottom)
  for +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom)))
  for +inside: {Nat.is_le(Nat.add(seen,1n+bottom),32n) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,holes)
  -bits = Live.prefix_bits(rows,seen,done,upper)
  -continuation = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  -full = Live.prepend_columns(rows,suffix,done,continuation)
  Gate(rows,1n+bottom,suffix,quota(key),Residue.catalog_cells(rows,Live.columns(rows,suffix,done),full),continuation,Native.reached(key,bits))
