import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecPrefix.bend as Join
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidueLaws.bend as Native

# 363. Physical columns of the live residual cursor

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

def Current(+expected: U32,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{_,_,current,_,_}: {current == expected : U32}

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

# Guarantees: chronological bits already read and the typed unread suffix add up to the full catalog width.
# Why it matters: the reference path and executable cursor consume the same number of cells at this typed prefix.
law codec_row_sweep_live_prefix_width:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  -rows = Nat.add(seen,1n+bottom)
  -remaining = Nat.add(1n+bottom,Nat.mul(suffix,rows))
  {Nat.add(List.length(&2,Bool,prefix_bits(rows,seen,done,upper)),remaining) ==
    Nat.mul(columns(rows,suffix,done),rows) : Nat}
