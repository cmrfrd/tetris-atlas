import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRoofWordLaws.bend as Word
import ./CodecRowSweepRowMasksLaws.bend as Decoder

# 351. Physical row masks of the completed prefix columns

def combine_columns(+all: Bool,+height: Nat,done: +List<Word(height)>,mask: Word(height)) -> Word(height):
  match done:
    case Nil{}: mask
    case Con{head,tail}:
      combine_columns(all,height,tail,Masks.merge(all,height,mask,Word.flip(height,head)))

def completed(+all: Bool,+height: Nat,done: +List<Word(height)>) -> Word(height):
  combine_columns(all,height,done,Masks.fill(all,height))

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
