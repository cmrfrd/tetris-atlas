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

# Guarantees: a solid cap decodes to the exact full-height solid mask.
# Why it matters: it supplies the second ceiling cell and an occupied cell on every playable row.
law codec_solid_cap_physical_mask:
  for +bucket: Board.Bucket
  for +word: Word(20n)
  for accepted: {Board.classify(bucket, word) == Column.SolidCap{} : Column.Form}
  {Mask.word_mask(20n, word) == 1048575 : U32}

# Guarantees: a classified ordinary height gives exactly that many bottom cells and stays under the bucket height limit.
# Why it matters: all ordinary columns satisfy the height restriction in the backward-closure predicate.
law codec_ordinary_physical_mask:
  for +bucket: Board.Bucket
  for +word: Word(20n)
  for +height: Nat
  for accepted: {Board.classify(bucket, word) == Column.Ordinary{height} : Column.Form}
  {Mask.word_mask(20n, word) == U32{Cells.low_mask(32n, height)} : U32} &
  {Nat.is_le(height, Board.highest(bucket)) == True{} : Bool}
