import Base
import ../Tetris/BoardCodec.bend as Code
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as A
import ../Tetris/Game.bend as Game
import ./BoundaryKey.bend as Boundary
import ./CapPersistence.bend as Persistence
import ./CodecHoleBoundLaws.bend as HoleBound
import ./FilterIndex.bend as FilterIndex
import ./Height.bend as Height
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

def low_count(+n: Nat, +h: Nat, fits: {Nat.is_le(h, n) == True{} : Bool}) ->
  {Cells.count(n, Cells.low_mask(n, h)) == h : Nat}:
  match n h:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(fits))
    case 1n+k 0n: FilterIndex.count_zero(1n+k)
    case 1n+n1 1n+h1:
      Equal.cong(Nat, Nat, value => 1n+value, Cells.count(n1, Cells.low_mask(n1, h1)), h1, low_count(n1, h1, fits))

def height_cons_one(h: Nat) -> {Cells.height_cons(True{}, h) == 1n+h : Nat}:
  match h:
    case 0n: {==}
    case 1n+k: {==}

def low_height(+n: Nat, +h: Nat, fits: {Nat.is_le(h, n) == True{} : Bool}) ->
  {Cells.height(n, Cells.low_mask(n, h)) == h : Nat}:
  match n h:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat}, A.false_true(fits))
    case 1n+k 0n: Boundary.height_zero(1n+k)
    case 1n+n1 1n+h1:
      +height = Cells.height(n1, Cells.low_mask(n1, h1))
      Equal.trans(Nat, Cells.height_cons(True{}, height), Cells.height_cons(True{}, h1), 1n+h1,
        Equal.cong(Nat, Nat, value => Cells.height_cons(True{}, value), height, h1, low_height(n1, h1, fits)),
        height_cons_one(h1))

def widen_hole(bucket: Board.Bucket) -> {Nat.is_le(Board.highest(bucket), 32n) == True{} : Bool}:
  match bucket:
    case Board.Hole16{}: {==}
    case Board.Hole17{}: {==}
    case Board.Hole18{}: {==}

def ordinary_measure(+bucket: Board.Bucket, +mask: U32, +h: Nat,
  proof: {mask == U32{Cells.low_mask(32n, h)} : U32} & {Nat.is_le(h, Board.highest(bucket)) == True{} : Bool}) ->
  Laws.Measure<mask, h, h>:
  (+shape, fits) = proof
  +wanted : U32 = U32{Cells.low_mask(32n, h)}
  +fits32 = A.le_trans(h, Board.highest(bucket), 32n, fits, widen_hole(bucket))
  Laws.Measure{
    Equal.trans(Nat, Game.height(mask), Game.height(wanted), h,
      Equal.cong(U32, Nat, value => Game.height(value), mask, wanted, shape),
      Equal.trans(Nat, Game.height(wanted), Cells.column_height(wanted), h,
        Height.exact(wanted), low_height(32n, h, fits32))),
    Equal.trans(Nat, Cells.column_count(mask), Cells.column_count(wanted), h,
      Equal.cong(U32, Nat, Cells.column_count, mask, wanted, shape), low_count(32n, h, fits32))}

def holes_plus_cells(+n: Nat, +word: Word(n)) -> {Nat.add(Column.holes(n, word), Cells.count(n, word)) == n : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, +tail}:
      Equal.cong(Nat, Nat, value => 1n+value, Nat.add(Column.holes(k, tail), Cells.count(k, tail)), k, holes_plus_cells(k, tail))
    case 1n+k WCon{True{}, +tail}:
      +holes = Column.holes(k, tail)
      +cells = Cells.count(k, tail)
      Equal.trans(Nat, Nat.add(holes, 1n+cells), 1n+Nat.add(holes, cells), 1n+k, A.add_succ(holes, cells),
        Equal.cong(Nat, Nat, value => 1n+value, Nat.add(holes, cells), k, holes_plus_cells(k, tail)))

def equals_one(+n: Nat, yes: {Nat.is_eq(n, 1n) == True{} : Bool}) -> {n == 1n : Nat}:
  match n:
    case 0n: Empty.absurd({0n == 1n : Nat}, A.false_true(yes))
    case 1n: {==}
    case 2n+k: Empty.absurd({2n+k == 1n : Nat}, A.false_true(yes))

def cap_word_count(+upper: Nat, +y: Nat, +lower: Word(y)) ->
  {Cells.count(1n+Nat.add(upper, y), Column.gapped_word(upper, y, lower)) ==
    Nat.add(upper, Cells.count(y, lower)) : Nat}:
  match upper:
    case 0n: {==}
    case 1n+a:
      Equal.cong(Nat, Nat, count => 1n+count,
        Cells.count(1n+Nat.add(a, y), Column.gapped_word(a, y, lower)),
        Nat.add(a, Cells.count(y, lower)), cap_word_count(a, y, lower))

def gap_count_plus_one(+upper: Nat, +y: Nat, +lower: Word(y), one: {Nat.is_eq(Column.holes(y, lower), 1n) == True{} : Bool}) ->
  {1n+Cells.count(1n+Nat.add(upper, y), Column.gapped_word(upper, y, lower)) == Nat.add(upper, y) : Nat}:
  +holes = Column.holes(y, lower)
  +cells = Cells.count(y, lower)
  +lower_count = Equal.trans(Nat, 1n+cells, Nat.add(holes, cells), y,
    Equal.cong(Nat, Nat, count => Nat.add(count, cells), 1n, holes,
      Equal.sym(Nat, holes, 1n, equals_one(holes, one))), holes_plus_cells(y, lower))
  +cap_total = Cells.count(1n+Nat.add(upper, y), Column.gapped_word(upper, y, lower))
  Equal.trans(Nat, 1n+cap_total, 1n+Nat.add(upper, cells), Nat.add(upper, y),
    Equal.cong(Nat, Nat, count => 1n+count, cap_total, Nat.add(upper, cells), cap_word_count(upper, y, lower)),
    Equal.trans(Nat, 1n+Nat.add(upper, cells), Nat.add(upper, 1n+cells), Nat.add(upper, y),
      Equal.sym(Nat, Nat.add(upper, 1n+cells), 1n+Nat.add(upper, cells), A.add_succ(upper, cells)),
      Equal.cong(Nat, Nat, count => Nat.add(upper, count), 1n+cells, y, lower_count)))

def witness_count(+upper: Nat, +y: Nat, +word: Word(1n+Nat.add(upper, y)), proof: Column.GapShape<upper, y, word>) ->
  {1n+Cells.count(1n+Nat.add(upper, y), word) == Nat.add(upper, y) : Nat}:
  match proof:
    case Column.ExactGap{+lower, shape, one}:
      +n = {1n+Nat.add(upper, y) : Nat}
      %Equal.sym(Word(n), word, Column.gapped_word(upper, y, lower), shape) :
        {1n+Cells.count(n, _) == Nat.add(upper, y) : Nat}
      gap_count_plus_one(upper, y, lower, one)

def one_in_gap(+bucket: Board.Bucket, +word: Word(20n),
  accepted: {Column.gapped(Board.classify(bucket, word)) == True{} : Bool}) ->
  {1n+Cells.count(20n, word) == 19n : Nat}:
  match bucket:
    case Board.Hole16{}: witness_count(3n, 16n, word, Column.codec_classified_gap_shape(2n, 16n, word, accepted))
    case Board.Hole17{}: witness_count(2n, 17n, word, Column.codec_classified_gap_shape(1n, 17n, word, accepted))
    case Board.Hole18{}: witness_count(1n, 18n, word, Column.codec_classified_gap_shape(0n, 18n, word, accepted))

def measure_gap(+y: Nat, +word: Word(20n), facts: Laws.GapRows(y, word),
  count: {1n+Cells.count(20n, word) == 19n : Nat}) ->
  Laws.Measure<Mask.word_mask(20n, word), 20n, 18n>:
  (top, _) = facts
  +mask = Mask.word_mask(20n, word)
  Laws.Measure{A.le_antisymm(Game.height(mask), 20n,
      HoleBound.codec_catalog_mask_height(20n, Code.collect(20n, [], word)), Persistence.cell_lifts_height(mask, 19n, top)),
    Equal.trans(Nat, Cells.column_count(mask), Cells.count(20n, word), 18n,
      Mask.codec_catalog_mask_population_exact(20n, word, {==}),
      Equal.cong(Nat, Nat, A.predecessor, 1n+Cells.count(20n, word), 19n, count))}

def measure_solid(+mask: U32, +shape: {mask == 1048575 : U32}) -> Laws.Measure<mask, 20n, 20n>:
  Laws.Measure{Equal.cong(U32, Nat, value => Game.height(value), mask, 1048575, shape),
    Equal.cong(U32, Nat, Cells.column_count, mask, 1048575, shape)}

def Laws.codec_cap_column_measure_exact(bucket, word, form, accepted):
  match form:
    case Column.Invalid{}: Unit{}
    case Column.Ordinary{+h}: ordinary_measure(bucket, Mask.word_mask(20n, word), h,
      Laws.codec_ordinary_physical_mask(bucket, word, h, accepted))
    case Column.SolidCap{}: measure_solid(Mask.word_mask(20n, word), Laws.codec_solid_cap_physical_mask(bucket, word, accepted))
    case Column.GappedCap{}:
      +gap = Equal.cong(Column.Form, Bool, Column.gapped, Board.classify(bucket, word), Column.GappedCap{}, accepted)
      measure_gap(Board.highest(bucket), word, Laws.codec_gapped_cap_physical_rows(bucket, word, gap), one_in_gap(bucket, word, gap))
