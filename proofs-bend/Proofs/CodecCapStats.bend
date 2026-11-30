import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecArithmetic.bend as Counts
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/Game.bend as Game
import ../Tetris/Solid.bend as Solid
import ./Algebra.bend as Algebra
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./BoardHeight.bend as BoardHeight
import ./BoundaryKey.bend as Boundary
import ./CodecArithmetic.bend as ArithmeticProofs
import ./CodecArithmeticLaws.bend as Arithmetic
import ./CodecCapGeometry.bend as GeometryProofs
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapCarrier.bend as CarrierProofs
import ./CodecCapCarrierLaws.bend as Carrier
import ./CodecCapColumnsLaws.bend as Column
import ./CodecQuery.bend as Query
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapHistory.bend as HistoryProofs
import ./CodecCapPhysicalLaws.bend as Physical
import ./CodecCapStatsLaws.bend as Laws
import ./CodecHoleBoundLaws.bend as HoleBound
import ./CodecMaskLayoutLaws.bend as Mask
import ./Height.bend as Height
import ./OccupancyDrop.bend as Occupancy
import ./Parity.bend as Parity
import ./Support.bend as Support

def When(enabled: Bool, mask: U32, expected: U32) -> Data:
  match enabled:
    case False{}: Unit
    case True{}: {mask == expected : U32}

type BoardStats<-common: U32, -occupied: U32, -total: Nat, -holes: Nat,
  -solid: Bool, -empty: Bool, -odd: Bool, -expected_holes: Nat> is Data:
  BoardStats{bounded: {Nat.is_le(Game.height(occupied), 20n) == True{} : Bool},
    ceiling: When(solid, occupied, 1048575),
    vacancy: When(empty, common, 0),
    parity: {A.parity(total) == odd : Bool},
    debit: {holes == expected_holes : Nat}}

def Envelope(+stats: Catalog.BoardStats, solid: Bool, empty: Bool, odd: Bool, holes: Nat) -> Data:
  Catalog.Stats{common, occupied, total, actual} = stats
  BoardStats<common, occupied, total, actual, solid, empty, odd, holes>

type ColumnStats<-mask: U32, -solid: Bool, -empty: Bool, -odd: Bool, -holes: Nat> is Data:
  ColumnStats{bounded: {Nat.is_le(Game.height(mask), 20n) == True{} : Bool},
    ceiling: When(solid, mask, 1048575), vacancy: When(empty, mask, 0),
    parity: {A.parity(Cells.column_count(mask)) == odd : Bool},
    debit: {Nat.sub(Game.height(mask), Cells.column_count(mask)) == holes : Nat}}

def covers_low(+n: Nat, +word: Word(n), +limit: Nat, bound: {Nat.is_le(Cells.height(n, word), limit) == True{} : Bool}) ->
  {Word.or(n, word, Cells.low_mask(n, limit)) == Cells.low_mask(n, limit) : Word(n)}:
  match n word limit:
    case 0n WNil{} _: {==}
    case 1n+k WCon{False{}, +tail} 0n:
      %Support.low_zero(k) :
        {WCon{False{}, Word.or(k, tail, _)} == WCon{False{}, _} : Word(1n+k)}
      Equal.cong(Word(k), Word(1n+k), rest => WCon{False{}, rest},
        Word.or(k, tail, Cells.low_mask(k, 0n)), Cells.low_mask(k, 0n),
        covers_low(k, tail, 0n, Support.false_zero(Cells.height(k, tail), bound)))
    case 1n+k WCon{True{}, tail} 0n:
      Empty.absurd({Word.or(n, word, Cells.low_mask(n, limit)) == Cells.low_mask(n, limit) : Word(n)},
        Support.true_zero(Cells.height(k, tail), bound))
    case 1n+k WCon{False{}, +tail} 1n+r:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{True{}, rest}, Word.or(k, tail, Cells.low_mask(k, r)), Cells.low_mask(k, r),
        covers_low(k, tail, r, Support.tail_bound(False{}, Cells.height(k, tail), r, bound)))
    case 1n+k WCon{True{}, +tail} 1n+r:
      Equal.cong(Word(k), Word(1n+k), rest => WCon{True{}, rest}, Word.or(k, tail, Cells.low_mask(k, r)), Cells.low_mask(k, r),
        covers_low(k, tail, r, Support.tail_bound(True{}, Cells.height(k, tail), r, bound)))

def union_solid(+col: U32, bound: {Nat.is_le(Game.height(col), 20n) == True{} : Bool}) ->
  {U32.or(col, 1048575) == 1048575 : U32}:
  match col:
    case U32{+bits}:
      Equal.cong(Word(32n), U32, word => U32{word}, Word.or(32n, bits, Cells.low_mask(32n, 20n)),
        Cells.low_mask(32n, 20n), covers_low(32n, bits, 20n,
          A.le_left(Game.height(U32{bits}), Cells.height(32n, bits), 20n, Height.exact(U32{bits}), bound)))

def solid_union(+col: U32, bound: {Nat.is_le(Game.height(col), 20n) == True{} : Bool}) ->
  {U32.or(1048575, col) == 1048575 : U32}:
  match col:
    case U32{+bits}:
      Equal.trans(U32, U32.or(1048575, U32{bits}), U32.or(U32{bits}, 1048575), 1048575,
        Equal.cong(Word(32n), U32, word => U32{word}, Word.or(32n, Cells.low_mask(32n, 20n), bits),
          Word.or(32n, bits, Cells.low_mask(32n, 20n)), Occupancy.or_comm(32n, Cells.low_mask(32n, 20n), bits)),
        union_solid(U32{bits}, bound))

def height_union(+a: U32, +b: U32, a_ok: {Nat.is_le(Game.height(a), 20n) == True{} : Bool},
  b_ok: {Nat.is_le(Game.height(b), 20n) == True{} : Bool}) -> {Nat.is_le(Game.height(U32.or(a, b)), 20n) == True{} : Bool}:
  A.le_left(Nat.max(Game.height(a), Game.height(b)), Game.height(U32.or(a, b)), 20n,
    Equal.sym(Nat, Game.height(U32.or(a, b)), Nat.max(Game.height(a), Game.height(b)), BoardHeight.column_or(a, b)),
    Boundary.max_bound(Game.height(a), Game.height(b), 20n, a_ok, b_ok))

def occupied_if_full(+a: U32, +b: U32, old: Bool, next: Bool,
  a_ok: {Nat.is_le(Game.height(a), 20n) == True{} : Bool}, b_ok: {Nat.is_le(Game.height(b), 20n) == True{} : Bool},
  left: When(old, a, 1048575), right: When(next, b, 1048575)) ->
  When(Bool.or(next, old), U32.or(a, b), 1048575):
  match old next:
    case False{} False{}: Unit{}
    case False{} True{}:
      %Equal.sym(U32, b, 1048575, right) : {U32.or(a, _) == 1048575 : U32}
      union_solid(a, a_ok)
    case True{} False{}:
      %Equal.sym(U32, a, 1048575, left) : {U32.or(_, b) == 1048575 : U32}
      solid_union(b, b_ok)
    case True{} True{}:
      %Equal.sym(U32, a, 1048575, left) : {U32.or(_, b) == 1048575 : U32}
      solid_union(b, b_ok)

def and_zero_left(+col: U32) -> {U32.and(0, col) == 0 : U32}:
  match col:
    case U32{bits}:
      Equal.cong(Word(32n), U32, word => U32{word}, Word.and(32n, Word.zero(32n), bits),
        Word.zero(32n), Algebra.and_zero(32n, bits))

def and_zero_right(+col: U32) -> {U32.and(col, 0) == 0 : U32}:
  match col:
    case U32{bits}:
      Equal.cong(Word(32n), U32, word => U32{word}, Word.and(32n, bits, Word.zero(32n)),
        Word.zero(32n), Bits.and_zero_right(32n, bits))

def vacancy_if_empty(+a: U32, +b: U32, old: Bool, next: Bool,
  left: When(old, a, 0), right: When(next, b, 0)) ->
  When(Bool.or(next, old), U32.and(a, b), 0):
  match old next:
    case False{} False{}: Unit{}
    case False{} True{}:
      %Equal.sym(U32, b, 0, right) : {U32.and(a, _) == 0 : U32}
      and_zero_right(a)
    case True{} False{}:
      %Equal.sym(U32, a, 0, left) : {U32.and(_, b) == 0 : U32}
      and_zero_left(b)
    case True{} True{}:
      %Equal.sym(U32, a, 0, left) : {U32.and(_, b) == 0 : U32}
      and_zero_left(b)

def xor_flip(+a: Bool, +b: Bool) -> {Bool.xor(a, b) == HoleFree.flip(a, b) : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def parity_applied(+total: Nat, +population: Nat, +old: Bool, +delta: Bool,
  prior: {A.parity(total) == old : Bool}, column: {A.parity(population) == delta : Bool}) ->
  {A.parity(Nat.add(total, population)) == HoleFree.flip(old, delta) : Bool}:
  +a = A.parity(total)
  +b = A.parity(population)
  Equal.trans(Bool, A.parity(Nat.add(total, population)), Bool.xor(a, b), HoleFree.flip(old, delta),
    Parity.add(total, population),
    Equal.trans(Bool, Bool.xor(a, b), Bool.xor(old, b), HoleFree.flip(old, delta),
      Equal.cong(Bool, Bool, bit => Bool.xor(bit, b), a, old, prior),
      Equal.trans(Bool, Bool.xor(old, b), Bool.xor(old, delta), HoleFree.flip(old, delta),
        Equal.cong(Bool, Bool, bit => Bool.xor(old, bit), b, delta, column), xor_flip(old, delta))))

def append_stats(+stats: Catalog.BoardStats, +mask: U32,
  +solid: Bool, +empty: Bool, +odd: Bool, +holes: Nat, +added_solid: Bool, +added_empty: Bool, +added_odd: Bool, +added_holes: Nat,
  before: Envelope(stats, solid, empty, odd, holes), delta: ColumnStats<mask, added_solid, added_empty, added_odd, added_holes>) ->
  Envelope(Catalog.add_column(mask, Cells.column_count(mask), stats),
    Bool.or(added_solid, solid), Bool.or(added_empty, empty), HoleFree.flip(odd, added_odd), Nat.add(holes, added_holes)):
  match stats before delta:
    case Catalog.Stats{+common, +occupied, total, actual}
        BoardStats{+before_bound, before_full, before_empty, before_parity, before_debit}
        ColumnStats{+column_bound, column_full, column_empty, column_parity, column_debit}:
      BoardStats{height_union(occupied, mask, before_bound, column_bound),
        occupied_if_full(occupied, mask, solid, added_solid, before_bound, column_bound, before_full, column_full),
        vacancy_if_empty(common, mask, empty, added_empty, before_empty, column_empty),
        parity_applied(total, Cells.column_count(mask), odd, added_odd, before_parity, column_parity),
        Query.sum_exact(actual, Nat.sub(Game.height(mask), Cells.column_count(mask)), holes, added_holes, before_debit, column_debit)}

def NeedAfter(need: Bool, added_empty: Bool) -> Bool:
  match added_empty:
    case False{}: need
    case True{}: False{}

def role_stats(+roles: Gap.Roles, +odd: Bool, +need: Bool, stats: Catalog.BoardStats) -> Data:
  match roles:
    case Gap.NeedBoth{}: Envelope(stats, False{}, Bool.not(need), odd, 0n)
    case Gap.NeedSolid{_}: Envelope(stats, False{}, Bool.not(need), odd, 2n)
    case Gap.NeedGap{_}: Envelope(stats, True{}, Bool.not(need), odd, 0n)
    case Gap.Complete{}: Envelope(stats, True{}, Bool.not(need), odd, 2n)
    case Gap.Rejected{}: Unit

def phase_stats(state: Board.Phase, stats: Catalog.BoardStats) -> Data:
  match state:
    case Board.Rejected{}: Unit
    case Board.Between{roles, odd, need}: role_stats(roles, odd, need, stats)

def keep_same_holes(+stats: Catalog.BoardStats, +solid: Bool, +empty: Bool, +odd: Bool, +holes: Nat,
  evidence: Envelope(stats, solid, empty, odd, Nat.add(holes, 0n))) -> Envelope(stats, solid, empty, odd, holes):
  match stats evidence:
    case Catalog.Stats{_, _, _, actual} BoardStats{bound, cap, vacancy, parity, check}:
      BoardStats{bound, cap, vacancy, parity,
        Equal.trans(Nat, actual, Nat.add(holes, 0n), holes, check, A.add_zero(holes))}

def append_ordinary(+stats: Catalog.BoardStats, +mask: U32,
  +solid: Bool, +need: Bool, +odd: Bool, +holes: Nat, +added_odd: Bool, vacant: Bool,
  before: Envelope(stats, solid, Bool.not(need), odd, holes), delta: ColumnStats<mask, False{}, vacant, added_odd, 0n>) ->
  Envelope(Catalog.add_column(mask, Cells.column_count(mask), stats),
    solid, Bool.not(NeedAfter(need, vacant)), HoleFree.flip(odd, added_odd), holes):
  match vacant:
    case False{}:
      keep_same_holes(Catalog.add_column(mask, Cells.column_count(mask), stats), solid, Bool.not(need), HoleFree.flip(odd, added_odd), holes,
        append_stats(stats, mask, solid, Bool.not(need), odd, holes, False{}, False{}, added_odd, 0n, before, delta))
    case True{}:
      keep_same_holes(Catalog.add_column(mask, Cells.column_count(mask), stats), solid, True{}, HoleFree.flip(odd, added_odd), holes,
        append_stats(stats, mask, solid, Bool.not(need), odd, holes, False{}, True{}, added_odd, 0n, before, delta))

def ordinary_step(+stats: Catalog.BoardStats, +mask: U32, roles: Gap.Roles, +odd: Bool, +need: Bool, +vacant: Bool, +bit: Bool,
  before: role_stats(roles, odd, need, stats), delta: ColumnStats<mask, False{}, vacant, bit, 0n>) ->
  role_stats(Gap.empty_column(roles), HoleFree.flip(odd, bit), NeedAfter(need, vacant),
    Catalog.add_column(mask, Cells.column_count(mask), stats)):
  match roles:
    case Gap.NeedBoth{}: append_ordinary(stats, mask, False{}, need, odd, 0n, bit, vacant, before, delta)
    case Gap.NeedSolid{_}: append_ordinary(stats, mask, False{}, need, odd, 2n, bit, vacant, before, delta)
    case Gap.NeedGap{_}: append_ordinary(stats, mask, True{}, need, odd, 0n, bit, vacant, before, delta)
    case Gap.Complete{}: append_ordinary(stats, mask, True{}, need, odd, 2n, bit, vacant, before, delta)
    case Gap.Rejected{}: Unit{}

def solid_step(+stats: Catalog.BoardStats, +mask: U32, roles: Gap.Roles, +odd: Bool, +need: Bool,
  before: role_stats(roles, odd, need, stats), delta: ColumnStats<mask, True{}, False{}, False{}, 0n>) ->
  role_stats(Gap.solid_column(roles), odd, need, Catalog.add_column(mask, Cells.column_count(mask), stats)):
  match roles:
    case Gap.NeedBoth{}: append_stats(stats, mask, False{}, Bool.not(need), odd, 0n, True{}, False{}, False{}, 0n, before, delta)
    case Gap.NeedSolid{False{}}: append_stats(stats, mask, False{}, Bool.not(need), odd, 2n, True{}, False{}, False{}, 0n, before, delta)
    case Gap.NeedSolid{True{}}: Unit{}
    case Gap.NeedGap{_}: Unit{}
    case Gap.Complete{}: Unit{}
    case Gap.Rejected{}: Unit{}

def gapped_step(+stats: Catalog.BoardStats, +mask: U32, roles: Gap.Roles, +odd: Bool, +need: Bool,
  before: role_stats(roles, odd, need, stats), delta: ColumnStats<mask, False{}, False{}, False{}, 2n>) ->
  role_stats(Gap.gap_column(roles), odd, need, Catalog.add_column(mask, Cells.column_count(mask), stats)):
  match roles:
    case Gap.NeedBoth{}: append_stats(stats, mask, False{}, Bool.not(need), odd, 0n, False{}, False{}, False{}, 2n, before, delta)
    case Gap.NeedGap{False{}}: append_stats(stats, mask, True{}, Bool.not(need), odd, 0n, False{}, False{}, False{}, 2n, before, delta)
    case Gap.NeedGap{True{}}: Unit{}
    case Gap.NeedSolid{_}: Unit{}
    case Gap.Complete{}: Unit{}
    case Gap.Rejected{}: Unit{}

def subtract_equal(+h: Nat) -> {Nat.sub(h, h) == 0n : Nat}:
  match h:
    case 0n: {==}
    case 1n+k: subtract_equal(k)

def height_parity(+h: Nat) -> {HoleFree.parity(h) == A.parity(h) : Bool}:
  match h:
    case 0n: {==}
    case 1n+k:
      Equal.cong(Bool, Bool, bit => Bool.not(bit), HoleFree.parity(k), A.parity(k), height_parity(k))

def debit_measured(+mask: U32, +h: Nat, +p: Nat, height: {Game.height(mask) == h : Nat},
  population: {Cells.column_count(mask) == p : Nat}) ->
  {Nat.sub(Game.height(mask), Cells.column_count(mask)) == Nat.sub(h, p) : Nat}:
  %Equal.sym(Nat, Game.height(mask), h, height) : {Nat.sub(_, Cells.column_count(mask)) == Nat.sub(h, p) : Nat}
  %Equal.sym(Nat, Cells.column_count(mask), p, population) : {Nat.sub(h, _) == Nat.sub(h, p) : Nat}
  {==}

def empty_stats(+y: Nat, +mask: U32, shape: {mask == 0 : U32} &
  {Nat.is_le(0n, y) == True{} : Bool}) -> ColumnStats<mask, False{}, True{}, False{}, 0n>:
  (zero, _) = shape
  %Equal.sym(U32, mask, 0, zero) : ColumnStats<_, False{}, True{}, False{}, 0n>
  ColumnStats{{==}, Unit{}, {==}, {==}, {==}}

def solid_stats(+mask: U32, shape: {mask == 1048575 : U32}) -> ColumnStats<mask, True{}, False{}, False{}, 0n>:
  %Equal.sym(U32, mask, 1048575, shape) : ColumnStats<_, True{}, False{}, False{}, 0n>
  ColumnStats{{==}, {==}, Unit{}, {==}, {==}}

def gap_stats(+mask: U32, measured: Physical.Measure<mask, 20n, 18n>) ->
  ColumnStats<mask, False{}, False{}, False{}, 2n>:
  match measured:
    case Physical.Measure{+height, +pop}:
      ColumnStats{A.le_left(20n, Game.height(mask), 20n, Equal.sym(Nat, Game.height(mask), 20n, height), {==}),
        Unit{}, Unit{}, Equal.cong(Nat, Bool, A.parity, Cells.column_count(mask), 18n, pop),
        debit_measured(mask, 20n, 18n, height, pop)}

def ordinary_stats(+mask: U32, +h: Nat, bound: {Nat.is_le(Game.height(mask), 20n) == True{} : Bool},
  measured: Physical.Measure<mask, h, h>) -> ColumnStats<mask, False{}, False{}, Counts.odd_rows(h), 0n>:
  match measured:
    case Physical.Measure{height, +pop}:
      +cells = Cells.column_count(mask)
      +is_odd = Counts.odd_rows(h)
      ColumnStats{bound, Unit{}, Unit{},
        Equal.trans(Bool, A.parity(cells), A.parity(h), is_odd,
          Equal.cong(Nat, Bool, A.parity, cells, h, pop),
          Equal.sym(Bool, is_odd, A.parity(h),
            Equal.trans(Bool, is_odd, HoleFree.parity(h), A.parity(h), Arithmetic.codec_arithmetic_height_parity(h), height_parity(h)))),
        Equal.trans(Nat, Nat.sub(Game.height(mask), cells), Nat.sub(h, h), 0n,
          debit_measured(mask, h, h, height, pop), subtract_equal(h))}

def advance_stats(+bucket: Board.Bucket, +word: Word(20n), +state: Board.Phase, +form: Column.Form, +stats: Catalog.BoardStats,
  actual: {Board.classify(bucket, word) == form : Column.Form}, before: phase_stats(state, stats)) ->
  phase_stats(Board.apply_column(state, form), Catalog.add_column(Mask.word_mask(20n, word), Cells.column_count(Mask.word_mask(20n, word)), stats)):
  match state form:
    case Board.Rejected{} _: Unit{}
    case Board.Between{roles, odd, need} Column.Invalid{}: Unit{}
    case Board.Between{roles, odd, need} Column.Ordinary{0n}:
      +mask = Mask.word_mask(20n, word)
      ordinary_step(stats, mask, roles, odd, need, True{}, False{}, before,
        empty_stats(Board.highest(bucket), mask, Physical.codec_ordinary_physical_mask(bucket, word, 0n, actual)))
    case Board.Between{roles, odd, need} Column.Ordinary{1n++h}:
      +mask = Mask.word_mask(20n, word)
      ordinary_step(stats, mask, roles, odd, need, False{}, Counts.odd_rows(1n+h), before,
        ordinary_stats(mask, 1n+h, HoleBound.codec_catalog_mask_height(20n, Codec.collect(20n, [], word)),
          Physical.codec_cap_column_measure_exact(bucket, word, Column.Ordinary{1n+h}, actual)))
    case Board.Between{roles, odd, need} Column.SolidCap{}:
      +mask = Mask.word_mask(20n, word)
      solid_step(stats, mask, roles, odd, need, before,
        solid_stats(mask, Physical.codec_solid_cap_physical_mask(bucket, word, actual)))
    case Board.Between{roles, odd, need} Column.GappedCap{}:
      +mask = Mask.word_mask(20n, word)
      gapped_step(stats, mask, roles, odd, need, before,
        gap_stats(mask, Physical.codec_cap_column_measure_exact(bucket, word, Column.GappedCap{}, actual)))

def layout_stats(+columns: Nat, +bucket: Board.Bucket, +phase: Board.Phase, +layout: Geometry.Columns(columns),
  +acc: +List<U32>, proof: phase_stats(phase, Catalog.measure(acc))) ->
  phase_stats(Geometry.parse_columns(columns, bucket, phase, layout), Catalog.measure(Carrier.reverse_masks(columns, layout, acc))):
  match columns layout:
    case 0n Unit{}: proof
    case 1n+k Geometry.ColumnCons{+head, +tail}:
      +form = Board.classify(bucket, head)
      +mask = Mask.word_mask(20n, head)
      layout_stats(k, bucket, Board.apply_column(phase, form), tail, Con{mask, acc},
        advance_stats(bucket, head, phase, form, Catalog.measure(acc), {==}, proof))

def parity_remainder(+n: Nat) -> {Nat.mod(n, 2n) == Bool.pick(Nat, A.parity(n), 1n, 0n) : Nat}:
  match n:
    case 0n: {==}
    case 1n: {==}
    case 2n+k:
      Equal.trans(Nat, Nat.mod(2n+k, 2n), Nat.mod(k, 2n), Bool.pick(Nat, A.parity(2n+k), 1n, 0n),
        ArithmeticProofs.remainder_pair(k),
        Equal.trans(Nat, Nat.mod(k, 2n), Bool.pick(Nat, A.parity(k), 1n, 0n), Bool.pick(Nat, A.parity(2n+k), 1n, 0n),
          parity_remainder(k), Equal.cong(Bool, Nat, bit => Bool.pick(Nat, bit, 1n, 0n), A.parity(k), A.parity(2n+k),
            Equal.sym(Bool, A.parity(2n+k), A.parity(k), Parity.not_not(A.parity(k))))))

def even_remainder(+n: Nat, even: {A.parity(n) == False{} : Bool}) ->
  {Nat.mod(n, 2n) == 0n : Nat}:
  Equal.trans(Nat, Nat.mod(n, 2n), Bool.pick(Nat, A.parity(n), 1n, 0n), 0n,
    parity_remainder(n), Equal.cong(Bool, Nat, bit => Bool.pick(Nat, bit, 1n, 0n), A.parity(n), False{}, even))

def complete_stats(+stats: Catalog.BoardStats, +extra: Nat, ready: Envelope(stats, True{}, True{}, False{}, 2n)) ->
  {Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}:
  match stats ready:
    case Catalog.Stats{common, occupied, +total, holes} BoardStats{bounded, ceiling, empty, even, debit}:
      %Equal.sym(U32, common, 0, empty) : {Catalog.accepts_stats(10n, 2n+extra, Catalog.Stats{_, occupied, total, holes}) == True{} : Bool}
      %Equal.sym(U32, occupied, 1048575, ceiling) : {Catalog.accepts_stats(10n, 2n+extra, Catalog.Stats{0, _, total, holes}) == True{} : Bool}
      %Equal.sym(Nat, holes, 2n, debit) : {Catalog.accepts_stats(10n, 2n+extra, Catalog.Stats{0, 1048575, total, _}) == True{} : Bool}
      %Equal.sym(Nat, Nat.mod(total, 2n), 0n, even_remainder(total, even)) :
        {Bool.and(Nat.is_le(2n, 2n+extra), Nat.is_eq(_, 0n)) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(2n, 2n+extra), True{}, A.zero_le(extra)) :
        {Bool.and(_, True{}) == True{} : Bool}
      {==}

def can_finish(+stats: Catalog.BoardStats, +extra: Nat, +phase: Board.Phase,
  yes: {Board.phase_accepts(phase) == True{} : Bool}, invariant: phase_stats(phase, stats)) ->
  {Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}:
  match phase:
    case Board.Rejected{}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))
    case Board.Between{roles, odd, need}:
      match roles odd need:
        case Gap.Complete{} False{} False{}: complete_stats(stats, extra, invariant)
        case Gap.Complete{} True{} _: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))
        case Gap.Complete{} False{} True{}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))
        case Gap.NeedBoth{} _ _: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))
        case Gap.NeedSolid{_} _ _: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))
        case Gap.NeedGap{_} _ _: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))
        case Gap.Rejected{} _ _: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(yes))

def bucket_has_carrier(+word: Word(200n), +bucket: Board.Bucket, +extra: Nat, accepted: {HistoryProofs.accepted_by(bucket, word) == True{} : Bool}) ->
  {Catalog.structural(Laws.carrier_key(2n+extra), Codec.collect(200n, [], word)) == True{} : Bool}:
  +layout = Geometry.split_columns(10n, word)
  +state = Board.parse(10n, bucket, Board.start(), word)
  +split_state = Geometry.parse_columns(10n, bucket, Board.start(), layout)
  +from_cursor = Board.codec_cap_board_acceptance_exact(10n, bucket, word)
  +from_split = Geometry.codec_cap_parse_split_exact(10n, bucket, Board.start(), word)
  +parsed = Board.phase_accepts(state)
  +final = Board.phase_accepts(split_state)
  +from_grammar = Equal.trans(Bool, final, parsed, True{},
    Equal.cong(Board.Phase, Bool, phase => Board.phase_accepts(phase), split_state, state,
      Equal.sym(Board.Phase, state, split_state, from_split)),
    Equal.trans(Bool, parsed, HistoryProofs.accepted_by(bucket, word), True{},
      Equal.sym(Bool, HistoryProofs.accepted_by(bucket, word), parsed, from_cursor), accepted))
  +stats = Catalog.measure(Carrier.reverse_masks(10n, layout, []))
  +invariant = layout_stats(10n, bucket, Board.start(), layout, [], BoardStats{{==}, Unit{}, Unit{}, {==}, {==}})
  +columns = Catalog.columns(10n, 20n, Codec.collect(200n, [], word))
  %Equal.sym(+List<U32>, columns, Carrier.reverse_masks(10n, layout, []), CarrierProofs.catalog_masks_for_split(word)) :
    {Catalog.accepts_stats(10n, 2n+extra, Catalog.measure(_)) == True{} : Bool}
  can_finish(stats, extra, split_state, from_grammar, invariant)

def check_chosen(+word: Word(200n), +extra: Nat, selected: HistoryProofs.AcceptedBucket<word>) ->
  {Catalog.structural(Laws.carrier_key(2n+extra), Codec.collect(200n, [], word)) == True{} : Bool}:
  match selected:
    case HistoryProofs.AcceptedBucket{bucket, evidence}: bucket_has_carrier(word, bucket, extra, evidence)

def Laws.codec_two_cap_filter_inside_catalog(word, extra_holes, accepted):
  check_chosen(word, extra_holes, HistoryProofs.locate_bucket(word, accepted))
