import Base
import ../Tetris/BoardCodec.bend as Code
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecPrefix.bend as Words
import ../Tetris/CodecCatalog.bend as Catalog

# 58. Physical column layout of catalog masks

# Read the bounded low-to-high column bits and pad unused physical cells.
def physical_bits(+width: Nat, +rows: Nat, bits: +List<Bool>) -> Word(width):
  match width rows bits:
    case 0n _ _: WNil{}
    case 1n+w 0n _: Word.zero(width)
    case 1n+w 1n+r Nil{}: Word.zero(width)
    case 1n+w 1n+r Con{bit, rest}: WCon{bit, physical_bits(w, r, rest)}

# Guarantees: the catalog mask contains the first requested low-to-high bits, truncated to 32 cells, with zero padding.
# Why it matters: the proof of a codec exclusion can use the same physical cell layout as the game and the structural codec.
law codec_catalog_mask_layout_exact:
  for +rows: Nat
  for +bits: +List<Bool>
  {Catalog.mask(rows, bits) == U32{physical_bits(32n, rows, bits)} : U32}

# Guarantees: collecting a pair of consecutive top-down words reads the first word and then the second.
# Why it matters: the full board can be split at column boundaries while preserving its little-endian bit layout.
law codec_collect_join_exact:
  for +p: Nat
  for +n: Nat
  for +acc: +List<Bool>
  for +head: Word(p)
  for +tail: Word(n)
  {Code.collect(Nat.add(p, n), acc, Words.join(p, n, head, tail)) ==
    Code.collect(n, Code.collect(p, acc, head), tail) : +List<Bool>}

# Guarantees: a catalog mask reads exactly the collected column even when earlier columns remain in the list.
# Why it matters: the same local mask proof applies regardless of the column's position.
law codec_collect_column_mask_exact:
  for +n: Nat
  for +acc: +List<Bool>
  for +word: Word(n)
  {Catalog.mask(n, Code.collect(n, acc, word)) == Catalog.mask(n, Code.collect(n, [], word)) : U32}

# Guarantees: dropping the cells of the last collected column recovers the earlier collected bits.
# Why it matters: the structural codec's right-to-left column scan stays aligned with the boundary of each word.
law codec_collect_drop_exact:
  for +n: Nat
  for +acc: +List<Bool>
  for +word: Word(n)
  {List.drop(&2, Bool, Code.collect(n, acc, word), n) == acc : +List<Bool>}

# Guarantees: in the structural catalog's column list, the final top-down column is the first physical mask and the remaining masks come from the earlier bits.
# Why it matters: geometry proved on a word split can be transferred to the exact masks used by the structural codec.
law codec_catalog_last_column_exact:
  for +columns: Nat
  for +p: Nat
  for +rows: Nat
  for +acc: +List<Bool>
  for +earlier: Word(p)
  for +last: Word(rows)
  {Catalog.columns(1n+columns, rows, Code.collect(Nat.add(p, rows), acc, Words.join(p, rows, earlier, last))) ==
    Con{Catalog.mask(rows, Code.collect(rows, [], last)),
      Catalog.columns(columns, rows, Code.collect(p, acc, earlier))} : +List<U32>}

def word_mask(+n: Nat, word: Word(n)) -> U32:
  Catalog.mask(n, Code.collect(n, [], word))

# Guarantees: the designated cell of a top-down word appears at the physical row given by the number of lower bits.
# Why it matters: the ordinary, ceiling and hole tests can read physical row indices from composed codec words.
law codec_catalog_mask_join_cell_exact:
  for +above: Nat
  for +row: Nat
  for +upper: Word(above)
  for +bit: Bool
  for +lower: Word(row)
  for physical: {Nat.is_lt(row, 32n) == True{} : Bool}
  for coded: {Nat.is_lt(row, Nat.add(above, 1n+row)) == True{} : Bool}
  {Cells.cell(word_mask(Nat.add(above, 1n+row),
    Words.join(above, 1n+row, upper, WCon{bit, lower})), row) == bit : Bool}

# Guarantees: adding an empty top cell preserves the decoded mask.
# Why it matters: the leading zeros of an ordinary column can be removed without changing its physical mask.
law codec_catalog_mask_top_zero_exact:
  for +n: Nat
  for +word: Word(n)
  {word_mask(1n+n, WCon{False{}, word}) == word_mask(n, word) : U32}

# Guarantees: a fully occupied word decodes to the corresponding low mask, with physical-width truncation.
# Why it matters: a bottom run in a codec word is exactly a solid physical column.
law codec_catalog_mask_ones_exact:
  for +n: Nat
  {word_mask(n, Word.not(n, Word.zero(n))) == U32{Cells.low_mask(32n, n)} : U32}

# Guarantees: the bounded top-down word and its physical decoded mask contain exactly the same number of filled cells.
# Why it matters: the codec can transfer the cap populations and the ordinary-height parity to the structural rule.
law codec_catalog_mask_population_exact:
  for +n: Nat
  for +word: Word(n)
  for fits: {Nat.is_le(n, 32n) == True{} : Bool}
  {Cells.column_count(word_mask(n, word)) == Cells.count(n, word) : Nat}
