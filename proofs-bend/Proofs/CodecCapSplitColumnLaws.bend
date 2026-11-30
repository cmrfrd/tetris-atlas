import Base
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapPhysicalLaws.bend as Physical
import ./CodecMaskLayoutLaws.bend as Mask

# 77. Structural measures of split cap columns

def form(filled: Bool) -> Column.Form:
  match filled:
    case False{}: Column.SolidCap{}
    case True{}: Column.GappedCap{}

def row_bit(+n: Nat, row: Nat) -> Word(n):
  match n row:
    case 0n _: WNil{}
    case 1n+k 0n: WCon{True{}, Word.zero(k)}
    case 1n+k 1n+r: WCon{False{}, row_bit(k, r)}

def required(+bucket: Board.Bucket, filled: Bool) -> U32:
  match filled:
    case False{}: U32.xor(1048575, U32{row_bit(32n, Board.highest(bucket))})
    case True{}: U32{row_bit(32n, Board.highest(bucket))}

def Covers(+mask: U32, required: U32) -> Data:
  {U32.or(mask, required) == mask : U32}

# Guarantees: each cap accepted by split classification has height 20, exactly 19 cells, and its assigned coverage.
# Why it matters: the two cap roles jointly cover all rows and contribute exactly two holes.
law codec_cap_split_column_exact:
  for +bucket: Board.Bucket
  for +word: Word(20n)
  for +filled: Bool
  for accepted: {Board.classify_mode(bucket, True{}, word) == form(filled) : Column.Form}
  Physical.Measure<Mask.word_mask(20n, word), 20n, 19n> & Covers(Mask.word_mask(20n, word), required(bucket, filled))

# Guarantees: an ordinary column in the split grammar has the same exact shape in the original grammar.
# Why it matters: the ordinary height, parity, and vacancy laws apply to both modes.
law codec_cap_split_ordinary_agrees:
  for +bucket: Board.Bucket
  for +word: Word(20n)
  for +height: Nat
  for accepted: {Board.classify_mode(bucket, True{}, word) == Column.Ordinary{height} : Column.Form}
  {Board.classify(bucket, word) == Column.Ordinary{height} : Column.Form}
