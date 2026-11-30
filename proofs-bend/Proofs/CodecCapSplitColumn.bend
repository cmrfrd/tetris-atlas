import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CapPersistence.bend as Persistence
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapPhysical.bend as PhysicalProofs
import ./CodecCapPhysicalLaws.bend as Physical
import ./CodecCapSplitColumnLaws.bend as Laws
import ./CodecCapSplitPhysical.bend as Split
import ./CodecHoleBound.bend as HoleBound
import ./CodecHoleBoundLaws.bend as Bounds
import ./CodecMaskLayoutLaws.bend as Mask
import ./Merge.bend as Merge
import ./WordEquality.bend as WordEq

def is_cap(form: Column.Form) -> Bool:
  match form:
    case Column.SolidCap{}: True{}
    case Column.GappedCap{}: True{}
    case _: False{}

def ordinary_if(ok: Bool, height: Nat) ->
  {is_cap(Column.if_form(ok, Column.Ordinary{height})) == False{} : Bool}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def ordinary_has_no_cap(+n: Nat, +y: Nat, +word: Word(n)) ->
  {is_cap(Column.ordinary(n, y, word)) == False{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, rest}: ordinary_has_no_cap(k, y, rest)
    case 1n+k WCon{True{}, rest}:
      ordinary_if(Bool.and(Nat.is_le(1n+k, y), Nat.is_eq(Column.holes(k, rest), 0n)), 1n+k)

def marked(filled: Bool) -> {is_cap(Laws.form(filled)) == True{} : Bool}:
  match filled:
    case False{}: {==}
    case True{}: {==}

def gap_from_shape(+upper: Nat, +y: Nat, +word: Word(1n+Nat.add(upper, y)), filled: Bool) ->
  Split.Shape(upper, y, word, Laws.form(filled)) -> Split.RoleShape<upper, y, filled, word>:
  match filled:
    case False{}: shape => shape
    case True{}: shape => shape

def shape(+a: Nat, +y: Nat, +word: Word(2n+Nat.add(a, y)), +filled: Bool,
  accepted: {Column.classify_mode(a, y, True{}, word) == Laws.form(filled) : Column.Form}) ->
  Split.RoleShape<1n+a, y, filled, word>:
  match word:
    case WCon{False{}, +tail}:
      +n : Nat = 1n+Nat.add(a, y)
      +form = Column.ordinary(n, y, tail)
      Empty.absurd(Split.RoleShape<1n+a, y, filled, word>, A.false_true(
        Equal.trans(Bool, False{}, is_cap(form), True{},
          Equal.sym(Bool, is_cap(form), False{}, ordinary_has_no_cap(n, y, tail)),
          Equal.trans(Bool, is_cap(form), is_cap(Laws.form(filled)), True{},
            Equal.cong(Column.Form, Bool, is_cap, form, Laws.form(filled), accepted), marked(filled)))))
    case WCon{True{}, +tail}:
      +form = Column.cap_mode(a, y, True{}, tail)
      gap_from_shape(1n+a, y, word, filled,
        %accepted : Split.Shape(1n+a, y, word, _)
        Split.extend_shape(a, y, tail, form, Split.cap_shape(a, y, tail)))

def ordinary_agrees(+a: Nat, +y: Nat, +word: Word(2n+Nat.add(a, y)), +height: Nat,
  accepted: {Column.classify_mode(a, y, True{}, word) == Column.Ordinary{height} : Column.Form}) ->
  {Column.classify(a, y, word) == Column.Ordinary{height} : Column.Form}:
  match word:
    case WCon{False{}, _}: accepted
    case WCon{True{}, +tail}:
      +form = Column.cap_mode(a, y, True{}, tail)
      +impossible : Empty =
        %accepted : Split.Shape(a, y, tail, _)
        Split.cap_shape(a, y, tail)
      Empty.absurd({Column.classify(a, y, word) == Column.Ordinary{height} : Column.Form}, impossible)

def Laws.codec_cap_split_ordinary_agrees(bucket, word, height, accepted):
  match bucket:
    case Board.Hole16{}: ordinary_agrees(2n, 16n, word, height, accepted)
    case Board.Hole17{}: ordinary_agrees(1n, 17n, word, height, accepted)
    case Board.Hole18{}: ordinary_agrees(0n, 18n, word, height, accepted)

def eq_zero(n: Nat, proof: {Nat.is_eq(n, 0n) == True{} : Bool}) -> {n == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: Empty.absurd({1n+k == 0n : Nat}, A.false_true(proof))

def required_holes(+y: Nat, +lower: Word(y), filled: Bool,
  exact: {Nat.is_eq(Column.holes(y, lower), Split.required(filled)) == True{} : Bool}) ->
  {Column.holes(1n+y, WCon{filled, lower}) == 1n : Nat}:
  match filled:
    case False{}: Equal.cong(Nat, Nat, count => 1n+count, Column.holes(y, lower), 0n, eq_zero(Column.holes(y, lower), exact))
    case True{}: PhysicalProofs.equals_one(Column.holes(y, lower), exact)

def role_holes(+upper: Nat, +y: Nat, +lower: Word(y), +filled: Bool,
  exact: {Nat.is_eq(Column.holes(y, lower), Split.required(filled)) == True{} : Bool}) ->
  {Column.holes(1n+Nat.add(upper, y), Split.role_word(upper, y, filled, lower)) == 1n : Nat}:
  match upper:
    case 0n: required_holes(y, lower, filled, exact)
    case 1n+k: role_holes(k, y, lower, filled, exact)

def count_from_hole(+n: Nat, +word: Word(n), hole: {Column.holes(n, word) == 1n : Nat}) ->
  {1n+Cells.count(n, word) == n : Nat}:
  %hole : {Nat.add(_, Cells.count(n, word)) == n : Nat}
  PhysicalProofs.holes_plus_cells(n, word)

def mask_measure(+word: Word(20n), top: {Cells.cell(Mask.word_mask(20n, word), 19n) == True{} : Bool},
  count: {1n+Cells.count(20n, word) == 20n : Nat}) -> Physical.Measure<Mask.word_mask(20n, word), 20n, 19n>:
  +mask = Mask.word_mask(20n, word)
  Physical.Measure{A.le_antisymm(Game.height(mask), 20n,
      Bounds.codec_catalog_mask_height(20n, Codec.collect(20n, [], word)), Persistence.cell_lifts_height(mask, 19n, top)),
    Equal.trans(Nat, Cells.column_count(mask), Cells.count(20n, word), 19n,
      Mask.codec_catalog_mask_population_exact(20n, word, {==}),
      Equal.cong(Nat, Nat, A.predecessor, 1n+Cells.count(20n, word), 20n, count))}

def or_self(+n: Nat, +word: Word(n)) -> {Word.or(n, word, word) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, +tail}: WordEq.cons(k, False{}, Word.or(k, tail, tail), tail, or_self(k, tail))
    case 1n+k WCon{True{}, +tail}: WordEq.cons(k, True{}, Word.or(k, tail, tail), tail, or_self(k, tail))

def covers_self(+mask: U32) -> Laws.Covers(mask, mask):
  match mask:
    case U32{+word}: WordEq.u32(Word.or(32n, word, word), word, or_self(32n, word))

def filled_covers_row(+n: Nat, +word: Word(n), +row: Nat, bit: {Cells.bit(n, word, row) == True{} : Bool}) ->
  {Word.or(n, word, Laws.row_bit(n, row)) == word : Word(n)}:
  match n word row:
    case 0n WNil{} _: {==}
    case 1n+k WCon{False{}, _} 0n:
      Empty.absurd({Word.or(n, word, Laws.row_bit(n, row)) == word : Word(n)}, A.false_true(bit))
    case 1n+k WCon{True{}, +tail} 0n:
      WordEq.cons(k, True{}, Word.or(k, tail, Word.zero(k)), tail, Merge.or_zero(k, tail))
    case 1n+k WCon{False{}, +tail} 1n+r:
      WordEq.cons(k, False{}, Word.or(k, tail, Laws.row_bit(k, r)), tail, filled_covers_row(k, tail, r, bit))
    case 1n+k WCon{True{}, +tail} 1n+r:
      WordEq.cons(k, True{}, Word.or(k, tail, Laws.row_bit(k, r)), tail, filled_covers_row(k, tail, r, bit))

def covers_repair(+bucket: Board.Bucket, +mask: U32, bit: {Cells.cell(mask, Board.highest(bucket)) == True{} : Bool}) ->
  Laws.Covers(mask, Laws.required(bucket, True{})):
  match mask:
    case U32{+word}:
      +row = Board.highest(bucket)
      WordEq.u32(Word.or(32n, word, Laws.row_bit(32n, row)), word, filled_covers_row(32n, word, row, bit))

def Facts(+bucket: Board.Bucket, +word: Word(20n), filled: Bool) -> Type:
  Physical.Measure<Mask.word_mask(20n, word), 20n, 19n> & Laws.Covers(Mask.word_mask(20n, word), Laws.required(bucket, filled))

def transfer_facts(+bucket: Board.Bucket, +word: Word(20n), +canonical: Word(20n), +filled: Bool,
  same: {word == canonical : Word(20n)}, facts: Facts(bucket, canonical, filled)) -> Facts(bucket, word, filled):
  %Equal.sym(Word(20n), word, canonical, same) : Facts(bucket, _, filled)
  facts

def coverage16(filled: Bool, +lower: Word(16n), holes: {Nat.is_eq(Column.holes(16n, lower), Split.required(filled)) == True{} : Bool}) ->
  Laws.Covers(Mask.word_mask(20n, Split.role_word(3n, 16n, filled, lower)), Laws.required(Board.Hole16{}, filled)):
  match filled:
    case False{}:
      %Equal.sym(Word(16n), lower, Word.not(16n, Word.zero(16n)), PhysicalProofs.filled_word(16n, lower, holes)) :
        Laws.Covers(Mask.word_mask(20n, Split.role_word(3n, 16n, False{}, _)), Laws.required(Board.Hole16{}, False{}))
      covers_self(983039)
    case True{}:
      covers_repair(Board.Hole16{}, Mask.word_mask(20n, Split.role_word(3n, 16n, True{}, lower)),
        Mask.codec_catalog_mask_join_cell_exact(3n, 16n, Word.not(3n, Word.zero(3n)), True{}, lower, {==}, {==}))

def measure16(+word: Word(20n), +filled: Bool, evidence: Split.RoleShape<3n, 16n, filled, word>) ->
  Facts(Board.Hole16{}, word, filled):
  match evidence:
    case Split.RoleShape{+lower, exact, +holes}:
      +canonical = Split.role_word(3n, 16n, filled, lower)
      transfer_facts(Board.Hole16{}, word, canonical, filled, exact,
        (mask_measure(canonical, Split.head_cell(Split.role_word(2n, 16n, filled, lower)),
          count_from_hole(20n, canonical, role_holes(3n, 16n, lower, filled, holes))),
          coverage16(filled, lower, holes)))

def coverage17(filled: Bool, +lower: Word(17n), holes: {Nat.is_eq(Column.holes(17n, lower), Split.required(filled)) == True{} : Bool}) ->
  Laws.Covers(Mask.word_mask(20n, Split.role_word(2n, 17n, filled, lower)), Laws.required(Board.Hole17{}, filled)):
  match filled:
    case False{}:
      %Equal.sym(Word(17n), lower, Word.not(17n, Word.zero(17n)), PhysicalProofs.filled_word(17n, lower, holes)) :
        Laws.Covers(Mask.word_mask(20n, Split.role_word(2n, 17n, False{}, _)), Laws.required(Board.Hole17{}, False{}))
      covers_self(917503)
    case True{}:
      covers_repair(Board.Hole17{}, Mask.word_mask(20n, Split.role_word(2n, 17n, True{}, lower)),
        Mask.codec_catalog_mask_join_cell_exact(2n, 17n, Word.not(2n, Word.zero(2n)), True{}, lower, {==}, {==}))

def measure17(+word: Word(20n), +filled: Bool, evidence: Split.RoleShape<2n, 17n, filled, word>) ->
  Facts(Board.Hole17{}, word, filled):
  match evidence:
    case Split.RoleShape{+lower, exact, +holes}:
      +canonical = Split.role_word(2n, 17n, filled, lower)
      transfer_facts(Board.Hole17{}, word, canonical, filled, exact,
        (mask_measure(canonical, Split.head_cell(Split.role_word(1n, 17n, filled, lower)),
          count_from_hole(20n, canonical, role_holes(2n, 17n, lower, filled, holes))),
          coverage17(filled, lower, holes)))

def coverage18(filled: Bool, +lower: Word(18n), holes: {Nat.is_eq(Column.holes(18n, lower), Split.required(filled)) == True{} : Bool}) ->
  Laws.Covers(Mask.word_mask(20n, Split.role_word(1n, 18n, filled, lower)), Laws.required(Board.Hole18{}, filled)):
  match filled:
    case False{}:
      %Equal.sym(Word(18n), lower, Word.not(18n, Word.zero(18n)), PhysicalProofs.filled_word(18n, lower, holes)) :
        Laws.Covers(Mask.word_mask(20n, Split.role_word(1n, 18n, False{}, _)), Laws.required(Board.Hole18{}, False{}))
      covers_self(786431)
    case True{}:
      covers_repair(Board.Hole18{}, Mask.word_mask(20n, Split.role_word(1n, 18n, True{}, lower)),
        Mask.codec_catalog_mask_join_cell_exact(1n, 18n, Word.not(1n, Word.zero(1n)), True{}, lower, {==}, {==}))

def measure18(+word: Word(20n), +filled: Bool, evidence: Split.RoleShape<1n, 18n, filled, word>) ->
  Facts(Board.Hole18{}, word, filled):
  match evidence:
    case Split.RoleShape{+lower, exact, +holes}:
      +canonical = Split.role_word(1n, 18n, filled, lower)
      transfer_facts(Board.Hole18{}, word, canonical, filled, exact,
        (mask_measure(canonical, Split.head_cell(Split.role_word(0n, 18n, filled, lower)),
          count_from_hole(20n, canonical, role_holes(1n, 18n, lower, filled, holes))),
          coverage18(filled, lower, holes)))

def Laws.codec_cap_split_column_exact(bucket, word, filled, accepted):
  match bucket:
    case Board.Hole16{}: measure16(word, filled, shape(2n, 16n, word, filled, accepted))
    case Board.Hole17{}: measure17(word, filled, shape(1n, 17n, word, filled, accepted))
    case Board.Hole18{}: measure18(word, filled, shape(0n, 18n, word, filled, accepted))
