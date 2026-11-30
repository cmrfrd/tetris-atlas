import Base
import ./CodecCapBoard.bend as BoardProofs
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumns.bend as ColumnProofs
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapPhysicalLaws.bend as Laws
import ./CodecMaskLayout.bend as MaskProofs
import ./CodecMaskLayoutLaws.bend as Mask

def transport_gap(+y: Nat, +word: Word(20n), +canonical: Word(20n), +same: {word == canonical : Word(20n)},
  facts: Laws.GapRows(y, canonical)) -> Laws.GapRows(y, word):
  %Equal.sym(Word(20n), word, canonical, same) : Laws.GapRows(y, _)
  facts

def rows16(+word: Word(20n), shape: Column.GapShape<3n, 16n, word>) -> Laws.GapRows(16n, word):
  match shape:
    case Column.ExactGap{+lower, same, count}:
      transport_gap(16n, word, Column.gapped_word(3n, 16n, lower), same,
        (Mask.codec_catalog_mask_join_cell_exact(0n, 19n, WNil{}, True{},
            Column.gapped_word(2n, 16n, lower), {==}, {==}),
          Mask.codec_catalog_mask_join_cell_exact(3n, 16n, Word.not(3n, Word.zero(3n)), False{}, lower, {==}, {==})))

def rows17(+word: Word(20n), shape: Column.GapShape<2n, 17n, word>) -> Laws.GapRows(17n, word):
  match shape:
    case Column.ExactGap{+lower, same, count}:
      transport_gap(17n, word, Column.gapped_word(2n, 17n, lower), same,
        (Mask.codec_catalog_mask_join_cell_exact(0n, 19n, WNil{}, True{},
            Column.gapped_word(1n, 17n, lower), {==}, {==}),
          Mask.codec_catalog_mask_join_cell_exact(2n, 17n, Word.not(2n, Word.zero(2n)), False{}, lower, {==}, {==})))

def rows18(+word: Word(20n), shape: Column.GapShape<1n, 18n, word>) -> Laws.GapRows(18n, word):
  match shape:
    case Column.ExactGap{+lower, same, count}:
      transport_gap(18n, word, Column.gapped_word(1n, 18n, lower), same,
        (Mask.codec_catalog_mask_join_cell_exact(0n, 19n, WNil{}, True{},
            Column.gapped_word(0n, 18n, lower), {==}, {==}),
          Mask.codec_catalog_mask_join_cell_exact(1n, 18n, Word.not(1n, Word.zero(1n)), False{}, lower, {==}, {==})))

def Laws.codec_gapped_cap_physical_rows(bucket, word, accepted):
  match bucket:
    case Board.Hole16{}: rows16(word, Column.codec_classified_gap_shape(2n, 16n, word, accepted))
    case Board.Hole17{}: rows17(word, Column.codec_classified_gap_shape(1n, 17n, word, accepted))
    case Board.Hole18{}: rows18(word, Column.codec_classified_gap_shape(0n, 18n, word, accepted))
