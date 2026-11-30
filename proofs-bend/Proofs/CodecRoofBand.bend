import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBandLaws.bend as Laws
import ./CodecRoofProfile.bend as Slice
import ./FilterIndex.bend as Index
import ./Height.bend as Height
import ./Rows.bend as Rows
import ./Scan.bend as Scan
import ./Support.bend as Support

def cons_bound(head: Bool, +height: Nat, +n: Nat, fits: {Nat.is_le(height, n) == True{} : Bool}) ->
  {Nat.is_le(Cells.height_cons(head, height), 1n+n) == True{} : Bool}:
  match head height:
    case False{} 0n: A.zero_le(1n+n)
    case True{} 0n: A.zero_le(n)
    case _ 1n+k: fits

def word_bound(+n: Nat, +word: Word(n)) -> {Nat.is_le(Cells.height(n, word), n) == True{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, +tail}: cons_bound(head, Cells.height(k, tail), k, word_bound(k, tail))

def height_bound(+column: U32) -> {Nat.is_le(Game.height(column), 32n) == True{} : Bool}:
  match column:
    case U32{word}:
      A.le_left(Cells.column_height(column), Game.height(column), 32n,
        Equal.sym(Nat, Game.height(column), Cells.column_height(column), Height.exact(column)), word_bound(32n, word))

def sub_fixed(+n: Nat, +x: Nat, +y: Nat, within: {Nat.is_le(x, y) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(x, n), Nat.sub(y, n)) == True{} : Bool}:
  match n x y:
    case 0n a b:
      A.le_right(Nat.sub(a, 0n), b, Nat.sub(b, 0n), Equal.sym(Nat, Nat.sub(b, 0n), b, A.sub_zero(b)),
        A.le_left(a, Nat.sub(a, 0n), b, Equal.sym(Nat, Nat.sub(a, 0n), a, A.sub_zero(a)), within))
    case 1n+k 0n b: A.zero_le(Nat.sub(b, 1n+k))
    case 1n+k 1n+a 0n: Empty.absurd({Nat.is_le(Nat.sub(a, k), 0n) == True{} : Bool}, A.false_true(within))
    case 1n+k 1n+a 1n+b: sub_fixed(k, a, b, within)

def landed_height_bound(+raw: U32, +shift: Nat) ->
  {Nat.is_le(Game.height(Laws.landed(raw, shift)), Nat.sub(32n, shift)) == True{} : Bool}:
  +mask = Game.packed_cells(raw)
  +height = Game.height(Laws.landed(raw, shift))
  +expected = Nat.sub(Game.height(mask), shift)
  A.le_left(expected, height, Nat.sub(32n, shift),
    Equal.sym(Nat, height, expected, Height.shrn(shift, mask)),
    sub_fixed(shift, Game.height(mask), 32n, height_bound(mask)))

def bit_from_band(+raw: U32, +shift: Nat, +row: Nat,
  below: {Nat.is_lt(Nat.add(row, shift), 28n) == True{} : Bool}) ->
  {Cells.cell(Laws.landed(raw, shift), row) == False{} : Bool}:
  +mask : U32 = 4026531840
  +source = Nat.add(row, shift)
  +bit = Cells.cell(Game.packed_cells(raw), source)
  +plain = Bool.and(Cells.cell(raw, source), Cells.cell(mask, source))
  Equal.trans(Bool, Cells.cell(Laws.landed(raw, shift), row), bit, False{},
    Index.shrn_cell_index(Game.packed_cells(raw), shift, row),
    Equal.trans(Bool, bit, plain, False{}, Rows.cell_and(raw, mask, source),
      Equal.trans(Bool, plain, Bool.and(Cells.cell(raw, source), False{}), False{},
        Equal.cong(Bool, Bool, cell => Bool.and(Cells.cell(raw, source), cell), Cells.cell(mask, source), False{},
          Scan.below(mask, source, below)), Slice.and_right_zero(Cells.cell(raw, source)))))

def positive_sub_bound(+removed: Nat, +total: Nat, +height: Nat,
  stays: {Nat.is_le(1n+height, Nat.sub(total, removed)) == True{} : Bool}) ->
  {Nat.is_le(removed, total) == True{} : Bool}:
  match removed total:
    case 0n t: A.zero_le(t)
    case 1n+r 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(stays))
    case 1n+r 1n+t: positive_sub_bound(r, t, height, stays)

def band_sum(+shift: Nat, +h: Nat,
  +bound: {Nat.is_le(6n+h, Nat.sub(32n, shift)) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(2n+h, shift), 28n) == True{} : Bool}:
  +within = Support.add_bound(shift, 32n, 6n+h, positive_sub_bound(shift, 32n, 5n+h, bound), bound)
  A.le_left(Nat.add(shift, 6n+h), Nat.add(6n+h, shift), 32n, A.add_comm(shift, 6n+h), within)

def contradiction(+raw: U32, +shift: Nat, +h: Nat, +low: Nat,
  +positive: {U32.is_zero(Laws.landed(raw, shift)) == False{} : Bool},
  +row: {U32.ctz(Laws.landed(raw, shift)) == low : Nat},
  below: {Nat.is_lt(low, 1n+h) == True{} : Bool}, room: {Nat.is_le(Nat.add(2n+h, shift), 28n) == True{} : Bool}) -> Empty:
  +goal : Nat = 28n
  +start = Nat.add(low, shift)
  +small = A.add_right(1n+low, 1n+h, shift, A.lt_succ_le(low, 1n+h, below))
  +large = A.le_step(Nat.add(1n+h, shift), Nat.add(1n+h, shift), A.le_refl(Nat.add(1n+h, shift)))
  +edge = A.le_trans(1n+start, Nat.add(2n+h, shift), goal,
    A.le_trans(1n+start, Nat.add(1n+h, shift), Nat.add(2n+h, shift), small, large), room)
  +value = Laws.landed(raw, shift)
  +set = Equal.trans(Bool, Cells.cell(value, low), Cells.cell(value, U32.ctz(value)), True{},
    Equal.cong(Nat, Bool, j => Cells.cell(value, j), low, U32.ctz(value), Equal.sym(Nat, U32.ctz(value), low, row)),
    Scan.selected(value, positive))
  A.false_true(Equal.trans(Bool, False{}, Cells.cell(value, low), True{},
    Equal.sym(Bool, Cells.cell(value, low), False{}, bit_from_band(raw, shift, low, A.le_lt(1n+start, goal, edge))), set))

def low_bound(+raw: U32, +shift: Nat, +h: Nat, +room: {Nat.is_le(Nat.add(2n+h, shift), 28n) == True{} : Bool},
  +nonzero: {U32.is_zero(Laws.landed(raw, shift)) == False{} : Bool},
  side: A.RowCut(U32.ctz(Laws.landed(raw, shift)), 1n+h)) ->
  {Nat.is_le(1n+h, U32.ctz(Laws.landed(raw, shift))) == True{} : Bool}:
  match side:
    case Inl{below}: Empty.absurd({Nat.is_le(1n+h, U32.ctz(Laws.landed(raw, shift))) == True{} : Bool},
      contradiction(raw, shift, h, U32.ctz(Laws.landed(raw, shift)), nonzero, {==}, below, room))
    case Inr{enough}: enough

def Band(+raw: U32, +shift: Nat, +k: Nat) -> Type:
  {Nat.is_le(k, U32.ctz(Laws.landed(raw, shift))) == True{} : Bool}
    & Either<&2, &2, {k == 0n : Nat}, {Nat.is_lt(k, Laws.contact(raw, shift)) == True{} : Bool}>

def zero_band(+raw: U32, +shift: Nat) -> Band(raw, shift, 0n):
  (A.zero_le(U32.ctz(Laws.landed(raw, shift))), Inl{{==}})

def nonzero_height(+value: U32, +h: Nat, zero: Bool,
  device: {U32.is_zero(value) == zero : Bool}, exact: {Game.height_if(value, zero) == 6n+h : Nat}) ->
  {U32.is_zero(value) == False{} : Bool}:
  match zero:
    case False{}: device
    case True{}: Empty.absurd({U32.is_zero(value) == False{} : Bool},
      A.false_true(Equal.cong(Nat, Bool, n => Nat.is_lt(0n, n), 0n, 6n+h, exact)))

def band_at(+raw: U32, +shift: Nat, +height: Nat,
  +exact_height: {Game.height(Laws.landed(raw, shift)) == height : Nat},
  bound: {Nat.is_le(height, Nat.sub(32n, shift)) == True{} : Bool}) ->
  Band(raw, shift, Nat.sub(height, 5n)):
  match height:
    case 0n: zero_band(raw, shift)
    case 1n: zero_band(raw, shift)
    case 2n: zero_band(raw, shift)
    case 3n: zero_band(raw, shift)
    case 4n: zero_band(raw, shift)
    case 5n: zero_band(raw, shift)
    case 6n++h:
      +room = band_sum(shift, h, bound)
      +base : Nat = 28n+Game.bottom(raw)
      +value = Laws.landed(raw, shift)
      +nonzero = nonzero_height(value, h, U32.is_zero(value), {==}, exact_height)
      (low_bound(raw, shift, h, room, nonzero, A.cut(U32.ctz(value), 1n+h)),
       Inr{A.le_lt(2n+h, Laws.contact(raw, shift),
         A.le_sub(shift, base, 2n+h, A.le_trans(Nat.add(2n+h, shift), 28n, base, room, A.zero_le(Game.bottom(raw)))))})

def Laws.codec_roof_five_cell_band(raw, shift):
  band_at(raw, shift, Game.height(Laws.landed(raw, shift)), {==}, landed_height_bound(raw, shift))
