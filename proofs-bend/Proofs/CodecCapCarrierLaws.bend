import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Words
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecMaskLayoutLaws.bend as Mask

# 62. Catalog carrier of the two-cap filter

def flatten(+columns: Nat, layout: Geometry.Columns(columns)) -> Word(Nat.mul(columns, 20n)):
  match columns layout:
    case 0n Unit{}: WNil{}
    case 1n+k Geometry.ColumnCons{head, tail}:
      Words.join(20n, Nat.mul(k, 20n), head, flatten(k, tail))

def reverse_masks(+columns: Nat, layout: Geometry.Columns(columns), acc: +List<U32>) -> +List<U32>:
  match columns layout:
    case 0n Unit{}: acc
    case 1n+k Geometry.ColumnCons{head, tail}:
      reverse_masks(k, tail, Con{Mask.word_mask(20n, head), acc})

# Guarantees: the masks used by the structural catalog are exactly the physical decoder's columns in reverse order.
# Why it matters: the reachability proof and the structural codec reason about the same board cells.
law codec_cap_catalog_masks_exact:
  for +word: Word(200n)
  {Catalog.columns(10n, 20n, Codec.collect(200n, [], word)) ==
    List.reverse(&2, U32, Cells.columns(Geometry.decode_board(word))) : +List<U32>}
