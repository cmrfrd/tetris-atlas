import Base
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as A
import ./Equality.bend as Eq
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

def filled_word(+n: Nat, +word: Word(n), none: {Nat.is_eq(Column.holes(n, word), 0n) == True{} : Bool}) ->
  {word == Word.not(n, Word.zero(n)) : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, _}: Empty.absurd({word == Word.not(n, Word.zero(n)) : Word(n)}, A.false_true(none))
    case 1n+k WCon{True{}, +tail}:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{True{}, rest}, tail, Word.not(k, Word.zero(k)),
        filled_word(k, tail, none))

def SolidForm(+n: Nat, +word: Word(n), form: Column.Form) -> Type:
  match form:
    case Column.SolidCap{}: {word == Word.not(n, Word.zero(n)) : Word(n)}
    case _: Unit

def solid_if(+n: Nat, +word: Word(n), ok: Bool, enough: {Nat.is_eq(Column.holes(n, word), 0n) == ok : Bool}) ->
  SolidForm(1n+n, WCon{True{}, word}, Column.if_form(ok, Column.SolidCap{})):
  match ok:
    case False{}: Unit{}
    case True{}:
      Equal.cong(Word(n), Word(1n+n), tail => WCon{True{}, tail}, word, Word.not(n, Word.zero(n)), filled_word(n, word, enough))

def non_solid_if(+n: Nat, +word: Word(n), ok: Bool, form: Column.Form, facts: SolidForm(n, word, form)) ->
  SolidForm(n, word, Column.if_form(ok, form)):
  match ok:
    case False{}: Unit{}
    case True{}: facts

def lift_solid(+n: Nat, +tail: Word(n), form: Column.Form, fact: SolidForm(n, tail, form)) ->
  SolidForm(1n+n, WCon{True{}, tail}, form):
  match form:
    case Column.SolidCap{}:
      Equal.cong(Word(n), Word(1n+n), rest => WCon{True{}, rest}, tail, Word.not(n, Word.zero(n)), fact)
    case Column.Invalid{}: Unit{}
    case Column.Ordinary{_}: Unit{}
    case Column.GappedCap{}: Unit{}

def cap_solid_shape(+a: Nat, +y: Nat, +word: Word(1n+Nat.add(a, y))) ->
  SolidForm(1n+Nat.add(a, y), word, Column.cap(a, y, word)):
  match a word:
    case 0n WCon{False{}, +lower}:
      non_solid_if(1n+y, word, Nat.is_eq(Column.holes(y, lower), 1n), Column.GappedCap{}, Unit{})
    case 0n WCon{True{}, +lower}: solid_if(y, lower, Nat.is_eq(Column.holes(y, lower), 0n), {==})
    case 1n+k WCon{False{}, _}: Unit{}
    case 1n+k WCon{True{}, +tail}:
      lift_solid(1n+Nat.add(k, y), tail, Column.cap(k, y, tail), cap_solid_shape(k, y, tail))

def ordinary_has_no_solid(+height: Nat, +n: Nat, +y: Nat, +word: Word(n), +full: Word(height)) ->
  SolidForm(height, full, Column.ordinary(n, y, word)):
  match n word:
    case 0n WNil{}: Unit{}
    case 1n+k WCon{False{}, tail}: ordinary_has_no_solid(height, k, y, tail, full)
    case 1n+k WCon{True{}, tail}:
      non_solid_if(height, full, Bool.and(Nat.is_le(1n+k, y), Nat.is_eq(Column.holes(k, tail), 0n)),
        Column.Ordinary{1n+k}, Unit{})

def solid_shape(+a: Nat, +y: Nat, +word: Word(2n+Nat.add(a, y))) ->
  SolidForm(2n+Nat.add(a, y), word, Column.classify(a, y, word)):
  match word:
    case WCon{False{}, +tail}: ordinary_has_no_solid(2n+Nat.add(a, y), 1n+Nat.add(a, y), y, tail, word)
    case WCon{True{}, +tail}:
      lift_solid(1n+Nat.add(a, y), tail, Column.cap(a, y, tail), cap_solid_shape(a, y, tail))

def take_solid(+word: Word(20n), +form: Column.Form, exact: {form == Column.SolidCap{} : Column.Form},
  proof: SolidForm(20n, word, form)) -> {word == Word.not(20n, Word.zero(20n)) : Word(20n)}:
  %exact : SolidForm(20n, word, _)
  proof

def solid_matches(+word: Word(20n), +form: Column.Form, exact: {form == Column.SolidCap{} : Column.Form},
  proof: SolidForm(20n, word, form)) -> {Mask.word_mask(20n, word) == 1048575 : U32}:
  +ones = Word.not(20n, Word.zero(20n))
  +shape = take_solid(word, form, exact, proof)
  Equal.trans(U32, Mask.word_mask(20n, word), Mask.word_mask(20n, ones), 1048575,
    Equal.cong(Word(20n), U32, cells => Mask.word_mask(20n, cells), word, ones, shape),
    Mask.codec_catalog_mask_ones_exact(20n))

def Laws.codec_solid_cap_physical_mask(bucket, word, accepted):
  match bucket:
    case Board.Hole16{}: solid_matches(word, Board.classify(bucket, word), accepted, solid_shape(2n, 16n, word))
    case Board.Hole17{}: solid_matches(word, Board.classify(bucket, word), accepted, solid_shape(1n, 17n, word))
    case Board.Hole18{}: solid_matches(word, Board.classify(bucket, word), accepted, solid_shape(0n, 18n, word))

def OrdinaryForm(+y: Nat, +mask: U32, form: Column.Form) -> Type:
  match form:
    case Column.Ordinary{h}:
      {mask == U32{Cells.low_mask(32n, h)} : U32} & {Nat.is_le(h, y) == True{} : Bool}
    case _: Unit

def read_ordinary_true(+n: Nat, +y: Nat, +word: Word(n), ok: Bool,
  +exact: {Bool.and(Nat.is_le(1n+n, y), Nat.is_eq(Column.holes(n, word), 0n)) == ok : Bool}) ->
  OrdinaryForm(y, Mask.word_mask(1n+n, WCon{True{}, word}), Column.if_form(ok, Column.Ordinary{1n+n})):
  match ok:
    case False{}: Unit{}
    case True{}:
      +h = {1n+n : Nat}
      +ones = Word.not(h, Word.zero(h))
      +filled = filled_word(n, word, Eq.and_right(Nat.is_le(h, y), Nat.is_eq(Column.holes(n, word), 0n), exact))
      (Equal.trans(U32, Mask.word_mask(h, WCon{True{}, word}), Mask.word_mask(h, ones), U32{Cells.low_mask(32n, h)},
        Equal.cong(Word(n), U32, tail => Mask.word_mask(h, WCon{True{}, tail}), word,
          Word.not(n, Word.zero(n)), filled), Mask.codec_catalog_mask_ones_exact(h)),
        Eq.and_left(Nat.is_le(h, y), Nat.is_eq(Column.holes(n, word), 0n), exact))

def read_ordinary_mask(+n: Nat, +y: Nat, +word: Word(n)) ->
  OrdinaryForm(y, Mask.word_mask(n, word), Column.ordinary(n, y, word)):
  match n word:
    case 0n WNil{}: ({==}, A.zero_le(y))
    case 1n+k WCon{False{}, +tail}:
      %Equal.sym(U32, Mask.word_mask(n, word), Mask.word_mask(k, tail),
        Mask.codec_catalog_mask_top_zero_exact(k, tail)) : OrdinaryForm(y, _, Column.ordinary(k, y, tail))
      read_ordinary_mask(k, y, tail)
    case 1n+k WCon{True{}, +tail}:
      read_ordinary_true(k, y, tail, Bool.and(Nat.is_le(1n+k, y), Nat.is_eq(Column.holes(k, tail), 0n)), {==})

def non_ordinary_if(+y: Nat, +mask: U32, ok: Bool, form: Column.Form, facts: OrdinaryForm(y, mask, form)) ->
  OrdinaryForm(y, mask, Column.if_form(ok, form)):
  match ok:
    case False{}: Unit{}
    case True{}: facts

def cap_has_no_ordinary(+a: Nat, +y: Nat, +word: Word(1n+Nat.add(a, y)), +mask: U32) ->
  OrdinaryForm(y, mask, Column.cap(a, y, word)):
  match a word:
    case 0n WCon{False{}, lower}:
      non_ordinary_if(y, mask, Nat.is_eq(Column.holes(y, lower), 1n), Column.GappedCap{}, Unit{})
    case 0n WCon{True{}, lower}:
      non_ordinary_if(y, mask, Nat.is_eq(Column.holes(y, lower), 0n), Column.SolidCap{}, Unit{})
    case 1n+k WCon{False{}, _}: Unit{}
    case 1n+k WCon{True{}, rest}: cap_has_no_ordinary(k, y, rest, mask)

def ordinary_shape(+a: Nat, +y: Nat, +word: Word(2n+Nat.add(a, y))) ->
  OrdinaryForm(y, Mask.word_mask(2n+Nat.add(a, y), word), Column.classify(a, y, word)):
  match word:
    case WCon{False{}, +tail}:
      +h = {1n+Nat.add(a, y) : Nat}
      %Equal.sym(U32, Mask.word_mask(1n+h, word), Mask.word_mask(h, tail),
        Mask.codec_catalog_mask_top_zero_exact(h, tail)) : OrdinaryForm(y, _, Column.ordinary(h, y, tail))
      read_ordinary_mask(h, y, tail)
    case WCon{True{}, +tail}:
      cap_has_no_ordinary(a, y, tail, Mask.word_mask(2n+Nat.add(a, y), word))

def take_ordinary(+y: Nat, +mask: U32, +form: Column.Form, +h: Nat,
  accepted: {form == Column.Ordinary{h} : Column.Form}, proof: OrdinaryForm(y, mask, form)) ->
  OrdinaryForm(y, mask, Column.Ordinary{h}):
  %accepted : OrdinaryForm(y, mask, _)
  proof

def Laws.codec_ordinary_physical_mask(bucket, word, height, accepted):
  match bucket:
    case Board.Hole16{}: take_ordinary(16n, Mask.word_mask(20n, word), Board.classify(bucket, word), height, accepted, ordinary_shape(2n, 16n, word))
    case Board.Hole17{}: take_ordinary(17n, Mask.word_mask(20n, word), Board.classify(bucket, word), height, accepted, ordinary_shape(1n, 17n, word))
    case Board.Hole18{}: take_ordinary(18n, Mask.word_mask(20n, word), Board.classify(bucket, word), height, accepted, ordinary_shape(0n, 18n, word))
