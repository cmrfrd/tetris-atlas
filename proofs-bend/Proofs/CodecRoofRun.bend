import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBand.bend as BandProof
import ./CodecRoofBandDecision.bend as Decision
import ./CodecRoofBandLaws.bend as Band
import ./CodecRoofRunLaws.bend as Laws
import ./Equality.bend as Eq
import ./FilterIndex.bend as Index
import ./Height.bend as Height
import ./Rows.bend as Rows
import ./Scan.bend as Scan
import ./RowRunLists.bend as Zero
import ./CodecRoofProfile.bend as Slice
import ./CodecRoofProfileLaws.bend as SliceLaws

# Only the physical rows of the packed lane can be queried in its run.
def lower_impossible(+start: Nat, +row: Nat, before: {Nat.is_lt(row, start) == True{} : Bool},
  after: {Nat.is_le(start, row) == True{} : Bool}) -> Empty:
  match start row:
    case 0n 0n: A.false_true(before)
    case 0n 1n+r: A.false_true(before)
    case 1n+s 0n: A.false_true(after)
    case 1n+s 1n+r: lower_impossible(s, r, before, after)

def packed_offset(+raw: U32, +offset: Nat,
  r28: Laws.PackedRows(raw, 28n), r29: Laws.PackedRows(raw, 29n),
  r30: Laws.PackedRows(raw, 30n), r31: Laws.PackedRows(raw, 31n)) -> Laws.PackedRows(raw, 28n+offset):
  match offset:
    case 0n: r28
    case 1n: r29
    case 2n: r30
    case 3n: r31
    case 4n+k:
      low => top => Empty.absurd({Cells.cell(Game.packed_cells(raw), 32n+k) == True{} : Bool},
        lower_impossible(Game.height(Game.packed_cells(raw)), 32n+k, top,
          A.le_trans(Game.height(Game.packed_cells(raw)), 32n, 32n+k, BandProof.height_bound(Game.packed_cells(raw)), A.zero_le(k))))

def row_transport(+raw: U32, +source: Nat, +target: Nat, +exact: {source == target : Nat},
  result: Laws.PackedRows(raw, source)) -> Laws.PackedRows(raw, target):
  +first : Nat = 28n+Game.bottom(raw)
  +bits = Game.packed_cells(raw)
  +height = Game.height(bits)
  low => high => Equal.trans(Bool, Cells.cell(bits, target), Cells.cell(bits, source), True{},
    Equal.cong(Nat, Bool, row => Cells.cell(bits, row), target, source, Equal.sym(Nat, source, target, exact)),
    result(A.le_right(first, target, source, Equal.sym(Nat, source, target, exact), low),
      Equal.trans(Bool, Nat.is_lt(source, height), Nat.is_lt(target, height), True{},
        Equal.cong(Nat, Bool, row => Nat.is_lt(row, height), source, target, exact), high)))

def packed_side(+raw: U32, +row: Nat, side: A.RowCut(row, 28n),
  r28: Laws.PackedRows(raw, 28n), r29: Laws.PackedRows(raw, 29n),
  r30: Laws.PackedRows(raw, 30n), r31: Laws.PackedRows(raw, 31n)) -> Laws.PackedRows(raw, row):
  match side:
    case Inl{early}:
      low => top => Empty.absurd({Cells.cell(Game.packed_cells(raw), row) == True{} : Bool},
        lower_impossible(28n, row, early,
          A.le_trans(28n, 28n+Game.bottom(raw), row, A.zero_le(Game.bottom(raw)), low)))
    case Inr{late}:
      row_transport(raw, 28n+Nat.sub(row, 28n), row, A.sub_partition(row, 28n, late),
        packed_offset(raw, Nat.sub(row, 28n), r28, r29, r30, r31))

def packed_row(+raw: U32, +row: Nat,
  r28: Laws.PackedRows(raw, 28n), r29: Laws.PackedRows(raw, 29n),
  r30: Laws.PackedRows(raw, 30n), r31: Laws.PackedRows(raw, 31n)) -> Laws.PackedRows(raw, row):
  packed_side(raw, row, A.cut(row, 28n), r28, r29, r30, r31)

def interval_test(+raw: U32, +row: Nat) -> Bool:
  Bool.or(Bool.not(Nat.is_le(28n+Game.bottom(raw), row)),
    Bool.or(Bool.not(Nat.is_lt(row, Game.height(Game.packed_cells(raw)))), Cells.cell(Game.packed_cells(raw), row)))

def tested_row(+raw: U32, +row: Nat, passes: {interval_test(raw, row) == True{} : Bool}) -> Laws.PackedRows(raw, row):
  +starts = Nat.is_le(28n+Game.bottom(raw), row)
  +ends = Nat.is_lt(row, Game.height(Game.packed_cells(raw)))
  +bit = Cells.cell(Game.packed_cells(raw), row)
  low => high => Equal.trans(Bool, bit, Bool.or(Bool.not(ends), bit), True{},
    Equal.cong(Bool, Bool, flag => Bool.or(Bool.not(flag), bit), True{}, ends, Equal.sym(Bool, ends, True{}, high)),
    Equal.trans(Bool, Bool.or(Bool.not(ends), bit), interval_test(raw, row), True{},
      Equal.cong(Bool, Bool, flag => Bool.or(Bool.not(flag), Bool.or(Bool.not(ends), bit)),
        True{}, starts, Equal.sym(Bool, starts, True{}, low)), passes))

def tested_run(+raw: U32, bottom: {Nat.is_le(28n+Game.bottom(raw), U32.ctz(Game.packed_cells(raw))) == True{} : Bool},
  tests: {interval_test(raw, 28n) == True{} : Bool} & {interval_test(raw, 29n) == True{} : Bool} &
  {interval_test(raw, 30n) == True{} : Bool} & {interval_test(raw, 31n) == True{} : Bool}) -> Laws.PackedRun(raw):
  (r28, r29, r30, r31) = tests
  (bottom, +row => packed_row(raw, row, tested_row(raw, 28n, r28), tested_row(raw, 29n, r29),
    tested_row(raw, 30n, r30), tested_row(raw, 31n, r31)))

def lane_1000() -> Laws.PackedRun(Game.col_1000()):
  tested_run(Game.col_1000(), {==}, ({==}, {==}, {==}, {==}))

def lane_1100() -> Laws.PackedRun(Game.col_1100()):
  tested_run(Game.col_1100(), {==}, ({==}, {==}, {==}, {==}))

def lane_0100() -> Laws.PackedRun(Game.col_0100()):
  tested_run(Game.col_0100(), {==}, ({==}, {==}, {==}, {==}))

def lane_1111() -> Laws.PackedRun(Game.col_1111()):
  tested_run(Game.col_1111(), {==}, ({==}, {==}, {==}, {==}))

def lane_0110() -> Laws.PackedRun(Game.col_0110()):
  tested_run(Game.col_0110(), {==}, ({==}, {==}, {==}, {==}))

def lane_1110() -> Laws.PackedRun(Game.col_1110()):
  tested_run(Game.col_1110(), {==}, ({==}, {==}, {==}, {==}))

def lane_0010() -> Laws.PackedRun(Game.col_0010()):
  tested_run(Game.col_0010(), {==}, ({==}, {==}, {==}, {==}))

def lane_0() -> Laws.PackedRun(0):
  tested_run(0, {==}, ({==}, {==}, {==}, {==}))

def Laws.codec_roof_canonical_lane_runs(piece, rotation):
  match piece rotation:
    case Game.O{} _: (lane_1100(), lane_1100(), lane_0(), lane_0())
    case Game.I{} Game.R0{}: (lane_1000(), lane_1000(), lane_1000(), lane_1000())
    case Game.I{} Game.R90{}: (lane_1111(), lane_0(), lane_0(), lane_0())
    case Game.I{} Game.R180{}: (lane_1000(), lane_1000(), lane_1000(), lane_1000())
    case Game.I{} Game.R270{}: (lane_1111(), lane_0(), lane_0(), lane_0())
    case Game.S{} Game.R0{}: (lane_0100(), lane_1100(), lane_1000(), lane_0())
    case Game.S{} Game.R90{}: (lane_1100(), lane_0110(), lane_0(), lane_0())
    case Game.S{} Game.R180{}: (lane_0100(), lane_1100(), lane_1000(), lane_0())
    case Game.S{} Game.R270{}: (lane_1100(), lane_0110(), lane_0(), lane_0())
    case Game.Z{} Game.R0{}: (lane_1000(), lane_1100(), lane_0100(), lane_0())
    case Game.Z{} Game.R90{}: (lane_0110(), lane_1100(), lane_0(), lane_0())
    case Game.Z{} Game.R180{}: (lane_1000(), lane_1100(), lane_0100(), lane_0())
    case Game.Z{} Game.R270{}: (lane_0110(), lane_1100(), lane_0(), lane_0())
    case Game.T{} Game.R0{}: (lane_1000(), lane_1100(), lane_1000(), lane_0())
    case Game.T{} Game.R90{}: (lane_0100(), lane_1110(), lane_0(), lane_0())
    case Game.T{} Game.R180{}: (lane_0100(), lane_1100(), lane_0100(), lane_0())
    case Game.T{} Game.R270{}: (lane_1110(), lane_0100(), lane_0(), lane_0())
    case Game.L{} Game.R0{}: (lane_0100(), lane_0100(), lane_1100(), lane_0())
    case Game.L{} Game.R90{}: (lane_1110(), lane_0010(), lane_0(), lane_0())
    case Game.L{} Game.R180{}: (lane_1100(), lane_1000(), lane_1000(), lane_0())
    case Game.L{} Game.R270{}: (lane_1000(), lane_1110(), lane_0(), lane_0())
    case Game.J{} Game.R0{}: (lane_1100(), lane_0100(), lane_0100(), lane_0())
    case Game.J{} Game.R90{}: (lane_0010(), lane_1110(), lane_0(), lane_0())
    case Game.J{} Game.R180{}: (lane_1000(), lane_1000(), lane_1100(), lane_0())
    case Game.J{} Game.R270{}: (lane_1110(), lane_1000(), lane_0(), lane_0())

def shift_inside(+shift: Nat, +row: Nat, +height: Nat,
  inside: {Nat.is_lt(row, Nat.sub(height, shift)) == True{} : Bool}) ->
  {Nat.is_lt(Nat.add(shift, row), height) == True{} : Bool}:
  match shift height:
    case 0n h:
      Equal.trans(Bool, Nat.is_lt(row, h), Nat.is_lt(row, Nat.sub(h, 0n)), True{},
        Equal.cong(Nat, Bool, h => Nat.is_lt(row, h), h, Nat.sub(h, 0n), Equal.sym(Nat, Nat.sub(h, 0n), h, A.sub_zero(h))), inside)
    case 1n+s 0n: Empty.absurd({False{} == True{} : Bool}, lower_impossible(0n, row, inside, A.zero_le(row)))
    case 1n+s 1n+h: shift_inside(s, row, h, inside)

def Laws.codec_roof_landed_run_cell(raw, shift, row, run, floor, low, high):
  (_, span) = run
  +base : Nat = 28n+Game.bottom(raw)
  +contact = Band.contact(raw, shift)
  +bits = Game.packed_cells(raw)
  +height = Game.height(bits)
  +landed = Band.landed(raw, shift)
  +source = Nat.add(shift, row)
  +packed_low = A.le_left(Nat.add(shift, contact), base, source, A.sub_partition(base, shift, floor),
    A.add_left(shift, contact, row, low))
  +inside = Equal.trans(Bool, Nat.is_lt(row, Nat.sub(height, shift)), Nat.is_lt(row, Game.height(landed)), True{},
    Equal.cong(Nat, Bool, k => Nat.is_lt(row, k), Nat.sub(height, shift), Game.height(landed),
      Equal.sym(Nat, Game.height(landed), Nat.sub(height, shift), Height.shrn(shift, bits))), high)
  Equal.trans(Bool, Cells.cell(landed, row), Cells.cell(bits, Nat.add(row, shift)), True{},
    Index.shrn_cell_index(bits, shift, row),
    Equal.trans(Bool, Cells.cell(bits, Nat.add(row, shift)), Cells.cell(bits, source), True{},
      Equal.cong(Nat, Bool, k => Cells.cell(bits, k), Nat.add(row, shift), source, A.add_comm(row, shift)),
      span(source)(packed_low, shift_inside(shift, row, height, inside))))

def absent_conflict(+column: U32, +row: Nat, missing: {Cells.cell(column, row) == False{} : Bool},
  present: {Cells.cell(column, row) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, Cells.cell(column, row), True{},
    Equal.sym(Bool, Cells.cell(column, row), False{}, missing), present))

def cell_excludes_zero(+bits: U32, +row: Nat, +flag: Bool, observes: {U32.is_zero(bits) == flag : Bool},
  set: {Cells.cell(bits, row) == True{} : Bool}) -> {U32.is_zero(bits) == False{} : Bool}:
  match flag:
    case False{}: observes
    case True{}:
      Empty.absurd({U32.is_zero(bits) == False{} : Bool}, absent_conflict(bits, row,
        Equal.trans(Bool, Cells.cell(bits, row), Cells.cell(0, row), False{},
          Equal.cong(U32, Bool, mask => Cells.cell(mask, row), bits, 0, Eq.column_sound(bits, 0, observes)),
          Zero.cell_zero(row)), set))

def cell_excludes_cover(+child: U32, +sprite: U32, +row: Nat, +flag: Bool,
  sees: {U32.is_eq(U32.and(child, sprite), sprite) == flag : Bool},
  missing: {Cells.cell(child, row) == False{} : Bool}, set: {Cells.cell(sprite, row) == True{} : Bool}) ->
  {U32.is_eq(U32.and(child, sprite), sprite) == False{} : Bool}:
  match flag:
    case False{}: sees
    case True{}:
      +overlap = U32.and(child, sprite)
      +same = Eq.column_sound(overlap, sprite, sees)
      +and_bit = Bool.and(Cells.cell(child, row), Cells.cell(sprite, row))
      +clear = Equal.trans(Bool, Cells.cell(overlap, row), and_bit, False{}, Rows.cell_and(child, sprite, row),
        Equal.cong(Bool, Bool, bit => Bool.and(bit, Cells.cell(sprite, row)), Cells.cell(child, row), False{}, missing))
      Empty.absurd({U32.is_eq(overlap, sprite) == False{} : Bool}, absent_conflict(overlap, row, clear,
        Equal.trans(Bool, Cells.cell(overlap, row), Cells.cell(sprite, row), True{},
          Equal.cong(U32, Bool, mask => Cells.cell(mask, row), overlap, sprite, same), set)))

def missing_fit(+child: U32, +sprite: U32, +row: Nat, missing: {Cells.cell(child, row) == False{} : Bool},
  +set: {Cells.cell(sprite, row) == True{} : Bool}) -> {Roof.lane_ok(child, sprite) == False{} : Bool}:
  +heights = Nat.is_eq(Game.height(child), Game.height(sprite))
  +cover = U32.is_eq(U32.and(child, sprite), sprite)
  +zero = U32.is_zero(sprite)
  +active = cell_excludes_zero(sprite, row, zero, {==}, set)
  +gap = cell_excludes_cover(child, sprite, row, cover, {==}, missing, set)
  Equal.trans(Bool, Roof.lane_ok(child, sprite), Bool.and(heights, cover), False{},
    Equal.cong(Bool, Bool, flag => Bool.or(flag, Bool.and(heights, cover)), zero, False{}, active),
    Equal.trans(Bool, Bool.and(heights, cover), Bool.and(heights, False{}), False{},
      Equal.cong(Bool, Bool, flag => Bool.and(heights, flag), cover, False{}, gap), Slice.and_right_zero(heights)))

def Laws.codec_roof_gap_rejects_landed_lane(child, raw, shift, gap, run, floor, low, high, missing):
  missing_fit(child, Band.landed(raw, shift), gap, missing,
    Laws.codec_roof_landed_run_cell(raw, shift, gap, run, floor, low, high))

def add_lt_left(+offset: Nat, +a: Nat, +b: Nat, lt: {Nat.is_lt(a, b) == True{} : Bool}) ->
  {Nat.is_lt(Nat.add(offset, a), Nat.add(offset, b)) == True{} : Bool}:
  match offset:
    case 0n: lt
    case 1n+k: add_lt_left(k, a, b, lt)

def before_contact(+raw: U32, +shift: Nat, +row: Nat,
  floor: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool},
  bottom: {Nat.is_le(28n+Game.bottom(raw), U32.ctz(Game.packed_cells(raw))) == True{} : Bool},
  low: {Nat.is_lt(row, Band.contact(raw, shift)) == True{} : Bool}) ->
  {Cells.cell(Band.landed(raw, shift), row) == False{} : Bool}:
  +bits = Game.packed_cells(raw)
  +base : Nat = 28n+Game.bottom(raw)
  +contact = Band.contact(raw, shift)
  +source = Nat.add(shift, row)
  +translated = Nat.add(shift, contact)
  +old = U32.ctz(bits)
  +exact = A.sub_partition(base, shift, floor)
  +below = Equal.trans(Bool, Nat.is_lt(source, base), Nat.is_lt(source, translated), True{},
    Equal.cong(Nat, Bool, h => Nat.is_lt(source, h), base, translated, Equal.sym(Nat, translated, base, exact)),
    add_lt_left(shift, row, contact, low))
  +outside = A.le_lt(1n+source, old, A.le_trans(1n+source, base, old, A.lt_succ_le(source, base, below), bottom))
  Equal.trans(Bool, Cells.cell(Band.landed(raw, shift), row), Cells.cell(bits, Nat.add(row, shift)), False{},
    Index.shrn_cell_index(bits, shift, row),
    Equal.trans(Bool, Cells.cell(bits, Nat.add(row, shift)), Cells.cell(bits, source), False{},
      Equal.cong(Nat, Bool, r => Cells.cell(bits, r), Nat.add(row, shift), source, A.add_comm(row, shift)),
      Scan.below(bits, source, outside)))

def high_nonzero(+bits: U32, +row: Nat, +flag: Bool, observes: {U32.is_zero(bits) == flag : Bool},
  height: {Nat.is_lt(row, Game.height_if(bits, flag)) == True{} : Bool}) -> {U32.is_zero(bits) == False{} : Bool}:
  match flag:
    case True{}: Empty.absurd({U32.is_zero(bits) == False{} : Bool}, Scan.lt_zero(row, height))
    case False{}: observes

def cut_before_bottom(+raw: U32, +shift: Nat, +gap: Nat,
  floor: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool},
  bottom: {Nat.is_le(28n+Game.bottom(raw), U32.ctz(Game.packed_cells(raw))) == True{} : Bool},
  +above: {Nat.is_lt(gap, Band.contact(raw, shift)) == True{} : Bool},
  inside: {Nat.is_lt(gap, Game.height(Band.landed(raw, shift))) == True{} : Bool},
  side: A.RowCut(U32.ctz(Band.landed(raw, shift)), gap)) ->
  {Nat.is_le(gap, U32.ctz(Band.landed(raw, shift))) == True{} : Bool}:
  match side:
    case Inr{before}: before
    case Inl{early}:
      +sprite = Band.landed(raw, shift)
      +row = U32.ctz(sprite)
      +contact = Band.contact(raw, shift)
      +before = A.le_lt(1n+row, contact,
        A.le_trans(1n+row, 1n+gap, contact, A.le_step(1n+row, gap, A.lt_succ_le(row, gap, early)), A.lt_succ_le(gap, contact, above)))
      Empty.absurd({Nat.is_le(gap, row) == True{} : Bool}, absent_conflict(sprite, row,
        before_contact(raw, shift, row, floor, bottom, before),
        Scan.selected(sprite, high_nonzero(sprite, gap, U32.is_zero(sprite), {==}, inside))))

def distance_agreement(+left: U32, +right: U32, +raw: U32, +shift: Nat) -> Type:
  {Nat.cmp(Game.distance(raw, U32.and(left, U32.not(Band.landed(raw, shift)))), shift) ==
   Nat.cmp(Game.distance(raw, U32.and(right, U32.not(Band.landed(raw, shift)))), shift) : Cmp}

def packed_bottom(+raw: U32, run: Laws.PackedRun(raw)) ->
  {Nat.is_le(28n+Game.bottom(raw), U32.ctz(Game.packed_cells(raw))) == True{} : Bool}:
  (bottom, _) = run
  bottom

def gap_side(+left: U32, +right: U32, +raw: U32, +shift: Nat, +gap: Nat,
  run: Laws.PackedRun(raw), +floor: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool},
  active: {U32.is_zero(raw) == False{} : Bool}, positive: {Nat.is_lt(0n, shift) == True{} : Bool},
  height: {Game.height(left) == Game.height(right) : Nat},
  +upper: {U32.shrn(left, gap) == U32.shrn(right, gap) : U32},
  +inside: {Nat.is_lt(gap, Game.height(Band.landed(raw, shift))) == True{} : Bool},
  left_gap: {Cells.cell(left, gap) == False{} : Bool}, right_gap: {Cells.cell(right, gap) == False{} : Bool},
  side: A.RowCut(gap, Band.contact(raw, shift))) ->
  {Roof.lane_ok(left, Band.landed(raw, shift)) == Roof.lane_ok(right, Band.landed(raw, shift)) : Bool}
    & ({Roof.lane_ok(left, Band.landed(raw, shift)) == True{} : Bool} -> distance_agreement(left, right, raw, shift)):
  match side:
    case Inl{+above}:
      +sprite = Band.landed(raw, shift)
      (SliceLaws.codec_roof_fit_above_cut(left, right, sprite, gap, height, upper,
         cut_before_bottom(raw, shift, gap, floor, packed_bottom(raw, run), above, inside, A.cut(U32.ctz(sprite), gap))),
       ok => Decision.compare_on_side(raw, shift, left, right, gap, active, positive, floor, upper, Inr{above}))
    case Inr{+across}:
      +sprite = Band.landed(raw, shift)
      +l = Roof.lane_ok(left, sprite)
      +r = Roof.lane_ok(right, sprite)
      +on_lane = Laws.codec_roof_landed_run_cell(raw, shift, gap, run, floor, across, inside)
      +fail = missing_fit(left, sprite, gap, left_gap, on_lane)
      (Equal.trans(Bool, l, False{}, r, fail, Equal.sym(Bool, r, False{}, missing_fit(right, sprite, gap, right_gap, on_lane))),
       ok => Empty.absurd(distance_agreement(left, right, raw, shift), A.false_true(Equal.trans(Bool, False{}, l, True{},
         Equal.sym(Bool, l, False{}, fail), ok))))

def Laws.codec_roof_first_gap_lane_agreement(left, right, raw, shift, gap, run, floor, active, positive, height, upper, inside, left_gap, right_gap):
  gap_side(left, right, raw, shift, gap, run, floor, active, positive, height, upper, inside, left_gap, right_gap,
    A.cut(gap, Band.contact(raw, shift)))
