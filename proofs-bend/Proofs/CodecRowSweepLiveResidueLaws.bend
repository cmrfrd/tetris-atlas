import Base
import ./CodecRowSweepTraceLaws.bend as Trace
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepPrefixResidueLaws.bend as Prefix
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecRowSweepWordPopulationLaws.bend as Population

# 347. Residue of a live cursor with a typed partial-column prefix

def prefix_bits(+rows: Nat,+seen: Nat,done: +List<Word(rows)>,+upper: Word(seen)) -> +List<Bool>:
  match done:
    case Nil{}: Columns.bits(seen,upper)
    case Con{head,tail}: List.append(&2,Bool,Columns.bits(rows,head),prefix_bits(rows,seen,tail,upper))

def columns(+rows: Nat,suffix: Nat,done: +List<Word(rows)>) -> Nat:
  Nat.add(List.length(&2,Word(rows),done),1n+suffix)

def prepend_columns(+rows: Nat,+suffix: Nat,done: +List<Word(rows)>,restored: Word(Nat.mul(1n+suffix,rows))) ->
  Word(Nat.mul(columns(rows,suffix,done),rows)):
  match done:
    case Nil{}: restored
    case Con{head,+tail}: Join.join(rows,Nat.mul(columns(rows,suffix,tail),rows),head,prepend_columns(rows,suffix,tail,restored))

def key(+rows: Nat,+suffix: Nat,done: +List<Word(rows)>,playable: Nat,holes: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{columns(rows,suffix,done),playable},rows,holes}

def quota(key: Catalog.Key) -> Nat:
  Native.quota(Native.select(Native.catalog_remainder(key)))

def Current(+expected: U32,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{_,_,current,_,_}: {current == expected : U32}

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

def with_current(columns: Charge.PackedColumns,bits: U32) -> Charge.PackedColumns:
  Charge.PackedColumns{common,occupied,_} = columns
  Charge.PackedColumns{common,occupied,bits}

# Guarantees: the native cursor stores the intersection and union of all completed physical columns and the packed slice of the open column.
# Why it matters: the row guard can recover its completed-column flags from the same typed prefix used to restore the full board.
law codec_row_sweep_live_column_masks:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +holes: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  -rows = Nat.add(seen,1n+bottom)
  -key = key(rows,suffix,done,playable,holes)
  -bits = prefix_bits(rows,seen,done,upper)
  -expected = with_current(Columns.masks(rows,done,Columns.seed(rows),0),Charge.pack_prefix(seen,0,upper))
  Columns.Seen(expected,Native.reached(key,bits))

# Guarantees: the actual cursor packs the typed top slice as its partial column whenever the prefix stays live.
# Why it matters: restoring this slice adds exactly the fixed cells counted by the cursor.
law codec_row_sweep_live_partial_column:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +holes: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  -rows = Nat.add(seen,1n+bottom)
  -key = key(rows,suffix,done,playable,holes)
  -bits = prefix_bits(rows,seen,done,upper)
  Current(Charge.pack_prefix(seen,0,upper),Native.reached(key,bits))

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
  -width = columns(rows,suffix,done)
  -continuation = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  {Residue.catalog_cells(rows,width,prepend_columns(rows,suffix,done,continuation)) ==
    Nat.add(Native.cells(Nat.mul(width,rows),prefix_bits(rows,seen,done,upper)),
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
  -key = key(rows,suffix,done,playable,holes)
  -bits = prefix_bits(rows,seen,done,upper)
  -continuation = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  -full = prepend_columns(rows,suffix,done,continuation)
  Gate(rows,1n+bottom,suffix,quota(key),Residue.catalog_cells(rows,columns(rows,suffix,done),full),continuation,Native.reached(key,bits))
