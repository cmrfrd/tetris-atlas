import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./FilterIndex.bend as FilterIndex
import ./Predecessor.bend as Predecessor
import ./SpriteRows.bend as SpriteRows
import ./Horizontal.bend as Horizontal
import ./ReturnTerminal.bend as BoolProof
import ./FloorBarrier.bend as Columns
import ./Policy.bend as Policy
import ./Scan.bend as Scan
import ./Support.bend as Support

# A sprite at the ceiling would be isolated in a strip of at most three cells.
# Outside the four-lane window, a neighbor is represented by a zero column.
def strip_clear(left: U32, +center: U32, right: U32, +hole: Nat) -> Bool:
  Bool.and(Bool.not(C.cell(center, hole)),
    Bool.and(U32.is_zero(U32.shrn(center, 20n)),
      Bool.and(U32.is_zero(U32.shrn(left, 1n+hole)), U32.is_zero(U32.shrn(right, 1n+hole)))))

def isolated_ceiling_bit(left: U32, +center: U32, right: U32, hole: Nat) -> Bool:
  Bool.and(C.cell(center, 19n), strip_clear(left, center, right, hole))

def first_column(columns: +List<U32>) -> U32:
  match columns:
    case Nil{}: 0
    case Con{head, tail}: head

def columns_have_isolated_ceiling_bit(+columns: +List<U32>, +left: U32, +hole: Nat) -> Bool:
  match columns:
    case Nil{}: False{}
    case Con{+center, +right}:
      Bool.or(isolated_ceiling_bit(left, center, first_column(right), hole),
        columns_have_isolated_ceiling_bit(right, center, hole))

def window_columns(window: G.Window4) -> +List<U32>:
  G.Window4{a, b, c, d} = window
  [a, b, c, d]

def window_has_isolated_ceiling_bit(window: G.Window4, hole: Nat) -> Bool:
  columns_have_isolated_ceiling_bit(window_columns(window), 0, hole)

def columns_have_short_ceiling_strip(+columns: +List<U32>) -> Bool:
  Bool.or(columns_have_isolated_ceiling_bit(columns, 0, 16n),
    Bool.or(columns_have_isolated_ceiling_bit(columns, 0, 17n),
      columns_have_isolated_ceiling_bit(columns, 0, 18n)))

def window_has_short_ceiling_strip(window: G.Window4) -> Bool:
  columns_have_short_ceiling_strip(window_columns(window))

def board_has_short_ceiling_strip(board: G.Board) -> Bool:
  columns_have_short_ceiling_strip(C.columns(board))

def CeilingShifts(+shape: G.Shape) -> Type:
  {window_has_short_ceiling_strip(P.sprite_window(shape, 9n)) == False{} : Bool} &
  {window_has_short_ceiling_strip(P.sprite_window(shape, 10n)) == False{} : Bool} &
  {window_has_short_ceiling_strip(P.sprite_window(shape, 11n)) == False{} : Bool} &
  {window_has_short_ceiling_strip(P.sprite_window(shape, 12n)) == False{} : Bool}

def canonical_ceiling_shifts(+piece: G.Piece, +rotation: G.Rotation) -> CeilingShifts(G.shape(piece, rotation)):
  match piece rotation:
    case G.O{} _: ({==}, {==}, {==}, {==})
    case G.I{} G.R0{}: ({==}, {==}, {==}, {==})
    case G.I{} G.R90{}: ({==}, {==}, {==}, {==})
    case G.I{} G.R180{}: ({==}, {==}, {==}, {==})
    case G.I{} G.R270{}: ({==}, {==}, {==}, {==})
    case G.S{} G.R0{}: ({==}, {==}, {==}, {==})
    case G.S{} G.R90{}: ({==}, {==}, {==}, {==})
    case G.S{} G.R180{}: ({==}, {==}, {==}, {==})
    case G.S{} G.R270{}: ({==}, {==}, {==}, {==})
    case G.Z{} G.R0{}: ({==}, {==}, {==}, {==})
    case G.Z{} G.R90{}: ({==}, {==}, {==}, {==})
    case G.Z{} G.R180{}: ({==}, {==}, {==}, {==})
    case G.Z{} G.R270{}: ({==}, {==}, {==}, {==})
    case G.T{} G.R0{}: ({==}, {==}, {==}, {==})
    case G.T{} G.R90{}: ({==}, {==}, {==}, {==})
    case G.T{} G.R180{}: ({==}, {==}, {==}, {==})
    case G.T{} G.R270{}: ({==}, {==}, {==}, {==})
    case G.L{} G.R0{}: ({==}, {==}, {==}, {==})
    case G.L{} G.R90{}: ({==}, {==}, {==}, {==})
    case G.L{} G.R180{}: ({==}, {==}, {==}, {==})
    case G.L{} G.R270{}: ({==}, {==}, {==}, {==})
    case G.J{} G.R0{}: ({==}, {==}, {==}, {==})
    case G.J{} G.R90{}: ({==}, {==}, {==}, {==})
    case G.J{} G.R180{}: ({==}, {==}, {==}, {==})
    case G.J{} G.R270{}: ({==}, {==}, {==}, {==})

def or_zero(+a: Bool, +b: Bool, a0: {a == False{} : Bool}, b0: {b == False{} : Bool}) ->
  {Bool.or(a, b) == False{} : Bool}:
  %Equal.sym(Bool, a, False{}, a0) : {Bool.or(_, b) == False{} : Bool}
  b0

def no_top_no_isolation(+left: U32, +center: U32, +right: U32, +hole: Nat,
  absent: {C.cell(center, 19n) == False{} : Bool}) ->
  {isolated_ceiling_bit(left, center, right, hole) == False{} : Bool}:
  %Equal.sym(Bool, C.cell(center, 19n), False{}, absent) :
    {Bool.and(_, strip_clear(left, center, right, hole)) == False{} : Bool}
  {==}

def Outside(+source: Nat) -> Data:
  Either<&2, &2, {Nat.is_lt(source, 28n) == True{} : Bool}, {Nat.is_le(32n, source) == True{} : Bool}>

def packed_outside(+raw: U32, +source: Nat, outside: Outside(source)) ->
  {C.cell(G.packed_cells(raw), source) == False{} : Bool}:
  match outside:
    case Inl{below}: SpriteRows.packed_low_zero(raw, source, below)
    case Inr{above}: SpriteRows.packed_high_zero(raw, source, above)

def shifted_top_absent(+raw: U32, +shift: Nat, outside: Outside(Nat.add(19n, shift))) ->
  {C.cell(U32.shrn(G.packed_cells(raw), shift), 19n) == False{} : Bool}:
  Equal.trans(Bool,
    C.cell(U32.shrn(G.packed_cells(raw), shift), 19n), C.cell(G.packed_cells(raw), Nat.add(19n, shift)),
    False{}, FilterIndex.shrn_cell_index(G.packed_cells(raw), shift, 19n),
    packed_outside(raw, Nat.add(19n, shift), outside))

def outside_window(+shape: G.Shape, +shift: Nat, +hole: Nat, +outside: Outside(Nat.add(19n, shift))) ->
  {window_has_isolated_ceiling_bit(P.sprite_window(shape, shift), hole) == False{} : Bool}:
  match shape:
    case G.Shape{+p, +q, +r, +s, width}:
      +a = U32.shrn(G.packed_cells(p), shift)
      +b = U32.shrn(G.packed_cells(q), shift)
      +c = U32.shrn(G.packed_cells(r), shift)
      +d = U32.shrn(G.packed_cells(s), shift)
      +aa = isolated_ceiling_bit(0, a, b, hole)
      +bb = isolated_ceiling_bit(a, b, c, hole)
      +cc = isolated_ceiling_bit(b, c, d, hole)
      +dd = isolated_ceiling_bit(c, d, 0, hole)
      +last = Bool.or(dd, False{})
      or_zero(aa, Bool.or(bb, Bool.or(cc, last)),
        no_top_no_isolation(0, a, b, hole, shifted_top_absent(p, shift, outside)),
        or_zero(bb, Bool.or(cc, last),
          no_top_no_isolation(a, b, c, hole, shifted_top_absent(q, shift, outside)),
          or_zero(cc, last,
            no_top_no_isolation(b, c, d, hole, shifted_top_absent(r, shift, outside)),
            or_zero(dd, False{}, no_top_no_isolation(c, d, 0, hole, shifted_top_absent(s, shift, outside)), {==}))))

def outside_short(+shape: G.Shape, +shift: Nat, +outside: Outside(Nat.add(19n, shift))) ->
  {window_has_short_ceiling_strip(P.sprite_window(shape, shift)) == False{} : Bool}:
  +win = P.sprite_window(shape, shift)
  +a = window_has_isolated_ceiling_bit(win, 16n)
  +b = window_has_isolated_ceiling_bit(win, 17n)
  +c = window_has_isolated_ceiling_bit(win, 18n)
  or_zero(a, Bool.or(b, c), outside_window(shape, shift, 16n, outside),
    or_zero(b, c, outside_window(shape, shift, 17n, outside), outside_window(shape, shift, 18n, outside)))

def low_shift(+shape: G.Shape, +shift: Nat, below: {Nat.is_le(shift, 8n) == True{} : Bool}) ->
  {window_has_short_ceiling_strip(P.sprite_window(shape, shift)) == False{} : Bool}:
  outside_short(shape, shift, Inl{Predecessor.le_lt(Nat.add(19n, shift), 27n,
    A.add_left(19n, shift, 8n, below))})

def any_shift(+shape: G.Shape, +shift: Nat, catalog: CeilingShifts(shape)) ->
  {window_has_short_ceiling_strip(P.sprite_window(shape, shift)) == False{} : Bool}:
  match shift:
    case 0n: low_shift(shape, 0n, {==})
    case 1n: low_shift(shape, 1n, {==})
    case 2n: low_shift(shape, 2n, {==})
    case 3n: low_shift(shape, 3n, {==})
    case 4n: low_shift(shape, 4n, {==})
    case 5n: low_shift(shape, 5n, {==})
    case 6n: low_shift(shape, 6n, {==})
    case 7n: low_shift(shape, 7n, {==})
    case 8n: low_shift(shape, 8n, {==})
    case 9n:
      (selected, _, _, _) = catalog
      selected
    case 10n:
      (_, selected, _, _) = catalog
      selected
    case 11n:
      (_, _, selected, _) = catalog
      selected
    case 12n:
      (_, _, _, selected) = catalog
      selected
    case 13n+k: outside_short(shape, 13n+k, Inr{A.zero_le(k)})

def canonical_short_strips(+piece: G.Piece, +rotation: G.Rotation, +shift: Nat) ->
  {window_has_short_ceiling_strip(P.sprite_window(G.shape(piece, rotation), shift)) == False{} : Bool}:
  any_shift(G.shape(piece, rotation), shift, canonical_ceiling_shifts(piece, rotation))

def embed(+column: Nat, +window: G.Window4, fits: P.FitsWindow(column, window)) ->
  {board_has_short_ceiling_strip(G.put_window(column, G.empty(), window)) ==
    window_has_short_ceiling_strip(window) : Bool}:
  match column window:
    case 0n G.Window4{+a, +b, +c, +d}: {==}
    case 1n G.Window4{+a, +b, +c, +d}: {==}
    case 2n G.Window4{+a, +b, +c, +d}: {==}
    case 3n G.Window4{+a, +b, +c, +d}: {==}
    case 4n G.Window4{+a, +b, +c, +d}: {==}
    case 5n G.Window4{+a, +b, +c, +d}: {==}
    case 6n G.Window4{+a, +b, +c, +d}: {==}
    case 7n G.Window4{+a, +b, +c, +d}:
      %Equal.sym(U32, d, 0, fits) :
        {board_has_short_ceiling_strip(G.put_window(7n, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{a, b, c, _}) : Bool}
      {==}
    case 8n G.Window4{+a, +b, +c, +d}:
      (c0, d0) = fits
      %Equal.sym(U32, c, 0, c0) :
        {board_has_short_ceiling_strip(G.put_window(8n, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{a, b, _, d}) : Bool}
      %Equal.sym(U32, d, 0, d0) :
        {board_has_short_ceiling_strip(G.put_window(8n, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{a, b, 0, _}) : Bool}
      {==}
    case 9n G.Window4{+a, +b, +c, +d}:
      (b0, c0, d0) = fits
      %Equal.sym(U32, b, 0, b0) :
        {board_has_short_ceiling_strip(G.put_window(9n, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{a, _, c, d}) : Bool}
      %Equal.sym(U32, c, 0, c0) :
        {board_has_short_ceiling_strip(G.put_window(9n, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{a, 0, _, d}) : Bool}
      %Equal.sym(U32, d, 0, d0) :
        {board_has_short_ceiling_strip(G.put_window(9n, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{a, 0, 0, _}) : Bool}
      {==}
    case 10n+k G.Window4{+a, +b, +c, +d}:
      (a0, b0, c0, d0) = fits
      %Equal.sym(U32, a, 0, a0) :
        {board_has_short_ceiling_strip(G.put_window(10n+k, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{_, b, c, d}) : Bool}
      %Equal.sym(U32, b, 0, b0) :
        {board_has_short_ceiling_strip(G.put_window(10n+k, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{0, _, c, d}) : Bool}
      %Equal.sym(U32, c, 0, c0) :
        {board_has_short_ceiling_strip(G.put_window(10n+k, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{0, 0, _, d}) : Bool}
      %Equal.sym(U32, d, 0, d0) :
        {board_has_short_ceiling_strip(G.put_window(10n+k, G.empty(), G.Window4{a, b, c, d})) ==
          window_has_short_ceiling_strip(G.Window4{0, 0, 0, _}) : Bool}
      {==}

def landed_short_strips(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  fit: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool}) ->
  {board_has_short_ceiling_strip(P.sprite(board, G.shape(piece, rotation), column)) == False{} : Bool}:
  +shape = G.shape(piece, rotation)
  +shift = P.landing_shift(G.read_window(column, board), shape)
  +sprite = P.sprite_window(shape, shift)
  Equal.trans(Bool, board_has_short_ceiling_strip(G.put_window(column, G.empty(), sprite)),
    window_has_short_ceiling_strip(sprite), False{},
    embed(column, sprite, Horizontal.canonical_fit(piece, rotation, column, shift, fit)),
    canonical_short_strips(piece, rotation, shift))

type Neighborhood is Data:
  Neighborhood{left: U32, center: U32, right: U32}

def around(+columns: +List<U32>, left: U32, index: Nat) -> Neighborhood:
  match columns index:
    case Nil{} 0n: Neighborhood{left, 0, 0}
    case Nil{} 1n+i: Neighborhood{0, 0, 0}
    case Con{center, tail} 0n: Neighborhood{left, center, first_column(tail)}
    case Con{center, tail} 1n+i: around(tail, center, i)

def isolated(+local: Neighborhood, hole: Nat) -> Bool:
  Neighborhood{left, center, right} = local
  isolated_ceiling_bit(left, center, right, hole)

def at_index(+columns: +List<U32>, +left: U32, +index: Nat, +hole: Nat,
  none: {columns_have_isolated_ceiling_bit(columns, left, hole) == False{} : Bool}) ->
  {isolated(around(columns, left, index), hole) == False{} : Bool}:
  match columns index:
    case Nil{} 0n: {==}
    case Nil{} 1n+i: {==}
    case Con{+center, +tail} 0n:
      BoolProof.or_left(isolated_ceiling_bit(left, center, first_column(tail), hole),
        columns_have_isolated_ceiling_bit(tail, center, hole), none)
    case Con{+center, +tail} 1n+i:
      at_index(tail, center, i, hole,
        BoolProof.or_right(isolated_ceiling_bit(left, center, first_column(tail), hole),
          columns_have_isolated_ceiling_bit(tail, center, hole), none))

def rows_at(+columns: +List<U32>, +offset: Nat,
  within: {Nat.is_le(offset, 2n) == True{} : Bool},
  none: {columns_have_short_ceiling_strip(columns) == False{} : Bool}) ->
  {columns_have_isolated_ceiling_bit(columns, 0, 16n+offset) == False{} : Bool}:
  match offset:
    case 0n:
      BoolProof.or_left(columns_have_isolated_ceiling_bit(columns, 0, 16n),
        Bool.or(columns_have_isolated_ceiling_bit(columns, 0, 17n),
          columns_have_isolated_ceiling_bit(columns, 0, 18n)), none)
    case 1n:
      +next = BoolProof.or_right(columns_have_isolated_ceiling_bit(columns, 0, 16n),
        Bool.or(columns_have_isolated_ceiling_bit(columns, 0, 17n),
          columns_have_isolated_ceiling_bit(columns, 0, 18n)), none)
      BoolProof.or_left(columns_have_isolated_ceiling_bit(columns, 0, 17n),
        columns_have_isolated_ceiling_bit(columns, 0, 18n), next)
    case 2n:
      +next = BoolProof.or_right(columns_have_isolated_ceiling_bit(columns, 0, 16n),
        Bool.or(columns_have_isolated_ceiling_bit(columns, 0, 17n),
          columns_have_isolated_ceiling_bit(columns, 0, 18n)), none)
      BoolProof.or_right(columns_have_isolated_ceiling_bit(columns, 0, 17n),
        columns_have_isolated_ceiling_bit(columns, 0, 18n), next)
    case 3n+k:
      Empty.absurd({columns_have_isolated_ceiling_bit(columns, 0, 19n+k) == False{} : Bool},
        A.false_true(within))

def landed_at(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +index: Nat, +offset: Nat,
  fit: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool},
  within: {Nat.is_le(offset, 2n) == True{} : Bool}) ->
  {isolated(around(C.columns(P.sprite(board, G.shape(piece, rotation), column)), 0, index), 16n+offset)
    == False{} : Bool}:
  +sprite = P.sprite(board, G.shape(piece, rotation), column)
  at_index(C.columns(sprite), 0, index, 16n+offset,
    rows_at(C.columns(sprite), offset, within, landed_short_strips(board, piece, rotation, column, fit)))

def left_column(board: G.Board, index: Nat) -> U32:
  match index:
    case 0n: 0
    case 1n+i: Columns.at(board, i)

def board_around(+board: G.Board, +index: Nat) ->
  {around(C.columns(board), 0, index) ==
    Neighborhood{left_column(board, index), Columns.at(board, index), Columns.at(board, 1n+index)} : Neighborhood}:
  match board index:
    case G.Board{a, b, c, d, e, f, g, h, i, j} 0n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 1n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 2n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 3n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 4n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 5n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 6n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 7n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 8n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 9n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 10n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 11n+k: {==}

def above_height_if(+column: U32, +limit: Nat, zero: Bool,
  flag: {U32.is_zero(U32.shrn(column, limit)) == zero : Bool},
  bounded: {Nat.is_le(G.height(column), limit) == True{} : Bool}) ->
  {U32.is_zero(U32.shrn(column, limit)) == True{} : Bool}:
  match zero:
    case True{}: flag
    case False{}:
      +shifted = U32.shrn(column, limit)
      +row = U32.ctz(shifted)
      +source = Nat.add(row, limit)
      +below_source = A.le_trans(G.height(column), limit, source, bounded,
        A.add_right(0n, row, limit, A.zero_le(row)))
      +missing = Equal.trans(Bool, C.cell(shifted, row), C.cell(column, source), False{},
        FilterIndex.shrn_cell_index(column, limit, row),
        Support.column_bit_false(column, source, below_source))
      Empty.absurd({U32.is_zero(shifted) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, C.cell(shifted, row), True{},
          Equal.sym(Bool, C.cell(shifted, row), False{}, missing), Scan.selected(shifted, flag))))

def above_height_empty(+column: U32, +limit: Nat,
  bounded: {Nat.is_le(G.height(column), limit) == True{} : Bool}) ->
  {U32.is_zero(U32.shrn(column, limit)) == True{} : Bool}:
  above_height_if(column, limit, U32.is_zero(U32.shrn(column, limit)), {==}, bounded)

def clear_of_bounds(+left: U32, +center: U32, +right: U32, +hole: Nat,
  gap: {C.cell(center, hole) == False{} : Bool},
  center_bound: {Nat.is_le(G.height(center), 20n) == True{} : Bool},
  left_bound: {Nat.is_le(G.height(left), 1n+hole) == True{} : Bool},
  right_bound: {Nat.is_le(G.height(right), 1n+hole) == True{} : Bool}) ->
  {strip_clear(left, center, right, hole) == True{} : Bool}:
  +l = U32.is_zero(U32.shrn(left, 1n+hole))
  +r = U32.is_zero(U32.shrn(right, 1n+hole))
  +ceiling = U32.is_zero(U32.shrn(center, 20n))
  +gap_clear = Equal.cong(Bool, Bool, Bool.not, C.cell(center, hole), False{}, gap)
  Policy.and_intro(Bool.not(C.cell(center, hole)), Bool.and(ceiling, Bool.and(l, r)), gap_clear,
    Policy.and_intro(ceiling, Bool.and(l, r), above_height_empty(center, 20n, center_bound),
      Policy.and_intro(l, r, above_height_empty(left, 1n+hole, left_bound),
        above_height_empty(right, 1n+hole, right_bound))))

def and_true(+value: Bool) -> {Bool.and(value, True{}) == value : Bool}:
  match value:
    case False{}: {==}
    case True{}: {==}

def no_top_under_clear_strip(+left: U32, +center: U32, +right: U32, +hole: Nat,
  clear: {strip_clear(left, center, right, hole) == True{} : Bool},
  excluded: {isolated_ceiling_bit(left, center, right, hole) == False{} : Bool}) ->
  {C.cell(center, 19n) == False{} : Bool}:
  +top = C.cell(center, 19n)
  +guard = strip_clear(left, center, right, hole)
  Equal.trans(Bool, top, Bool.and(top, True{}), False{},
    Equal.sym(Bool, Bool.and(top, True{}), top, and_true(top)),
    Equal.trans(Bool, Bool.and(top, True{}), Bool.and(top, guard), False{},
      Equal.cong(Bool, Bool, value => Bool.and(top, value), True{}, guard,
        Equal.sym(Bool, guard, True{}, clear)), excluded))

def bounded_landed_top_absent(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +index: Nat, +offset: Nat,
  fit: {Nat.is_le(column, Nat.sub(10n, P.shape_width(G.shape(piece, rotation)))) == True{} : Bool},
  within: {Nat.is_le(offset, 2n) == True{} : Bool},
  gap: {C.cell(Columns.at(P.sprite(board, G.shape(piece, rotation), column), index), 16n+offset)
    == False{} : Bool},
  center_bound: {Nat.is_le(G.height(Columns.at(P.sprite(board, G.shape(piece, rotation), column), index)),
    20n) == True{} : Bool},
  left_bound: {Nat.is_le(G.height(left_column(P.sprite(board, G.shape(piece, rotation), column), index)),
    17n+offset) == True{} : Bool},
  right_bound: {Nat.is_le(G.height(Columns.at(P.sprite(board, G.shape(piece, rotation), column), 1n+index)),
    17n+offset) == True{} : Bool}) ->
  {C.cell(Columns.at(P.sprite(board, G.shape(piece, rotation), column), index), 19n) == False{} : Bool}:
  +sprite = P.sprite(board, G.shape(piece, rotation), column)
  +left = left_column(sprite, index)
  +center = Columns.at(sprite, index)
  +right = Columns.at(sprite, 1n+index)
  +hole: Nat = 16n+offset
  +excluded = Equal.trans(Bool, isolated_ceiling_bit(left, center, right, hole),
    isolated(around(C.columns(sprite), 0, index), hole), False{},
    Equal.cong(Neighborhood, Bool, local => isolated(local, hole),
      Neighborhood{left, center, right}, around(C.columns(sprite), 0, index),
      Equal.sym(Neighborhood, around(C.columns(sprite), 0, index), Neighborhood{left, center, right},
        board_around(sprite, index))),
    landed_at(board, piece, rotation, column, index, offset, fit, within))
  no_top_under_clear_strip(left, center, right, hole,
    clear_of_bounds(left, center, right, hole, gap, center_bound, left_bound, right_bound),
    excluded)
