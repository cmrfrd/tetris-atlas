import Base
import ../Tetris/Cells.bend as Cells
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column
import ./CodecMaskLayoutLaws.bend as Mask

# 59. Physical geometry of classified cap columns

def GapRows(+y: Nat, +word: Word(20n)) -> Type:
  {Cells.cell(Mask.word_mask(20n, word), 19n) == True{} : Bool} &
  {Cells.cell(Mask.word_mask(20n, word), y) == False{} : Bool}

# Guarantees: a column classified as gapped occupies the physical ceiling and leaves its designated hole empty in the actual catalog mask.
# Why it matters: these are the two cap cells required by the full-height backward-closure predicate.
law codec_gapped_cap_physical_rows:
  for +bucket: Board.Bucket
  for +word: Word(20n)
  for accepted: {Column.gapped(Board.classify(bucket, word)) == True{} : Bool}
  GapRows(Board.highest(bucket), word)
