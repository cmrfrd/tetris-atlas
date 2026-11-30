import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./FilterIndex.bend as FilterIndex
import ./Predecessor.bend as Predecessor
import ./SpriteRows.bend as SpriteRows
import ./Horizontal.bend as Horizontal

# A sprite at the ceiling would be isolated in a strip of at most three cells.
# Outside the four-lane window, a neighbor is represented by a zero column.
def isolated_ceiling_bit(+left: U32, +center: U32, +right: U32, +hole: Nat) -> Bool:
  Bool.and(C.cell(center, 19n), Bool.and(Bool.not(C.cell(center, hole)),
    Bool.and(U32.is_zero(U32.shrn(center, 20n)),
      Bool.and(U32.is_zero(U32.shrn(left, 1n+hole)), U32.is_zero(U32.shrn(right, 1n+hole))))))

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
    {Bool.and(_, Bool.and(Bool.not(C.cell(center, hole)),
      Bool.and(U32.is_zero(U32.shrn(center, 20n)),
        Bool.and(U32.is_zero(U32.shrn(left, 1n+hole)), U32.is_zero(U32.shrn(right, 1n+hole)))))) ==
      False{} : Bool}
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
