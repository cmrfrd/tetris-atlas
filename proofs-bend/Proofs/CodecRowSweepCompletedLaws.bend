import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRoofWordLaws.bend as Word
import ./CodecRowSweepRowMasksLaws.bend as Decoder
import ./CodecRowSweepRowPlaneLaws.bend as Plane

# 351. Physical row masks of the completed prefix columns

def combine_columns(+all: Bool,+height: Nat,done: +List<Word(height)>,mask: Word(height)) -> Word(height):
  match done:
    case Nil{}: mask
    case Con{head,tail}:
      combine_columns(all,height,tail,Masks.merge(all,height,mask,Word.flip(height,head)))

def completed(+all: Bool,+height: Nat,done: +List<Word(height)>) -> Word(height):
  combine_columns(all,height,done,Masks.fill(all,height))

def columns(+height: Nat,done: +List<Word(height)>) -> Grid.Grid(List.length(&2,Word(height),done),height):
  match done:
    case Nil{}: Unit{}
    case Con{head,tail}: Grid.Line{Word.flip(height,head),columns(height,tail)}

# Guarantees: the completed-column fold is the row mask of the physical columns in their original order.
# Why it matters: the row sweep uses these exact flags for the left-hand side of the board.
law codec_row_sweep_completed_physical_rows:
  for +all: Bool
  for +height: Nat
  for +done: +List<Word(height)>
  -width = List.length(&2,Word(height),done)
  {completed(all,height,done) ==
    Masks.rows_mask(all,height,width,Grid.transpose(width,height,columns(height,done))) : Word(height)}

# Guarantees: the completed-column fold stores physical row intersection and union masks with zero padding above the rectangle.
# Why it matters: the exact masks of the live cursor can be supplied to the native row decoder, including when no column is complete.
law codec_row_sweep_completed_row_masks:
  for +height: Nat
  for +done: +List<Word(height)>
  {Columns.masks(height,done,Columns.seed(height),0) ==
    Charge.PackedColumns{U32{Grid.fit(32n,height,completed(True{},height,done))},
      U32{Grid.fit(32n,height,completed(False{},height,done))},0} : Charge.PackedColumns}

def decode_row(row: Nat,ones: U32,zeros: U32,mask: Charge.PackedColumns) -> Free.Row:
  Charge.PackedColumns{full,occupied,_} = mask
  Free.row_masks(row,ones,zeros,full,occupied)

# Guarantees: the native decoder on completed-column masks reads the physical prefix's row flags and the supplied fixed-cell masks.
# Why it matters: these fields can be used when comparing a restored continuation with the full-board row predicate.
law codec_row_sweep_completed_row_decoding:
  for +height: Nat
  for +row: Nat
  for +done: +List<Word(height)>
  for +ones: Word(height)
  for +zeros: Word(height)
  for fits: {Nat.is_le(height,32n) == True{} : Bool}
  for inside: {Nat.is_lt(row,32n) == True{} : Bool}
  {decode_row(row,U32{Grid.fit(32n,height,ones)},U32{Grid.fit(32n,height,zeros)},Columns.masks(height,done,Columns.seed(height),0)) ==
    Decoder.observed(height,row,ones,zeros,completed(True{},height,done),completed(False{},height,done)) : Free.Row}

def PhysicalSplit(+below: Nat,+higher: Nat,+done: +List<Word(Nat.add(below,1n+higher))>,
  bottom: Grid.Grid(below,List.length(&2,Word(Nat.add(below,1n+higher)),done)),
  row: Word(List.length(&2,Word(Nat.add(below,1n+higher)),done)),
  above: Grid.Grid(higher,List.length(&2,Word(Nat.add(below,1n+higher)),done))) -> Data:
  +height = Nat.add(below,1n+higher)
  +width = List.length(&2,Word(height),done)
  {Grid.transpose(width,height,columns(height,done)) ==
    Plane.stack(below,1n+higher,width,bottom,Grid.Line{row,above}) : Grid.Grid(height,width)}

# Guarantees: at any row of the completed physical columns, the native decoder reads that row and the occupancy of the region above it.
# Why it matters: the split-step replay theorem can use the actual prefix's decoded geometry flags.
law codec_row_sweep_completed_row_at_split:
  for +below: Nat
  for +higher: Nat
  for +done: +List<Word(Nat.add(below,1n+higher))>
  for +bottom: Grid.Grid(below,List.length(&2,Word(Nat.add(below,1n+higher)),done))
  for +row: Word(List.length(&2,Word(Nat.add(below,1n+higher)),done))
  for +above: Grid.Grid(higher,List.length(&2,Word(Nat.add(below,1n+higher)),done))
  for +ones: Word(Nat.add(below,1n+higher))
  for +zeros: Word(Nat.add(below,1n+higher))
  for fits: {Nat.is_le(Nat.add(below,1n+higher),32n) == True{} : Bool}
  for inside: {Nat.is_lt(below,32n) == True{} : Bool}
  for layout: PhysicalSplit(below,higher,done,bottom,row,above)
  -height = Nat.add(below,1n+higher)
  -width = List.length(&2,Word(height),done)
  {decode_row(below,U32{Grid.fit(32n,height,ones)},U32{Grid.fit(32n,height,zeros)},Columns.masks(height,done,Columns.seed(height),0)) ==
    Free.Row{Bool.not(Cells.bit(height,ones,below)),Bool.not(Cells.bit(height,zeros,below)),
      Masks.reduce(True{},width,row),Masks.reduce(False{},width,row),Plane.occupied(higher,width,above)} : Free.Row}
