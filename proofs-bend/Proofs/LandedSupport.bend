import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./FilterIndex.bend as FilterIndex
import ./Scan.bend as Scan
import ./Support.bend as Support
import ./Sprite.bend as Sprite
import ./RowRunLists.bend as RowRunLists
import ./Predecessor.bend as Predecessor
import ../Tetris/Placement.bend as P
import ./Limits.bend as Limits
import ./FloorBarrier.bend as FloorBarrier

def packed_base_le_top(+offset: Nat) ->
  {Nat.is_le(28n, 28n+offset) == True{} : Bool}:
  match offset:
    case 0n: {==}
    case 1n+rest: A.le_step(28n, 28n+rest, packed_base_le_top(rest))

def shifted_packed_lane_below_parent_top(+sprite_column: U32, +old_column: U32,
  +shift: Nat, +row: Nat,
  nonzero: {U32.is_zero(sprite_column) == False{} : Bool},
  encoded_bottom: {U32.ctz(G.packed_cells(sprite_column)) == 28n+G.bottom(sprite_column) : Nat},
  live_height: {Nat.is_le(G.height(old_column), 20n) == True{} : Bool},
  shift_bound: {Nat.is_le(shift, G.distance(sprite_column, old_column)) == True{} : Bool},
  below: {Nat.is_lt(row, G.height(old_column)) == True{} : Bool}) ->
  {C.cell(U32.shrn(G.packed_cells(sprite_column), shift), row) == False{} : Bool}:
  +top: Nat = 28n+G.bottom(sprite_column)
  +distance_exact = Equal.trans(Nat, G.distance(sprite_column, old_column),
    G.distance_if(sprite_column, old_column, False{}), Nat.sub(top, G.height(old_column)),
    Equal.cong(Bool, Nat, zero => G.distance_if(sprite_column, old_column, zero),
      U32.is_zero(sprite_column), False{}, nonzero), {==})
  +distance_bound = Equal.trans(Bool, Nat.is_le(shift, Nat.sub(top, G.height(old_column))),
    Nat.is_le(shift, G.distance(sprite_column, old_column)), True{},
    Equal.sym(Bool, Nat.is_le(shift, G.distance(sprite_column, old_column)),
      Nat.is_le(shift, Nat.sub(top, G.height(old_column))),
      Equal.cong(Nat, Bool, bound => Nat.is_le(shift, bound), G.distance(sprite_column, old_column),
        Nat.sub(top, G.height(old_column)), distance_exact)), shift_bound)
  +height_bound = A.le_trans(G.height(old_column), 20n, top, live_height,
    A.le_trans(20n, 28n, top, {==}, packed_base_le_top(G.bottom(sprite_column))))
  +height_shift_bound = Support.add_bound(G.height(old_column), top, shift, height_bound, distance_bound)
  +row_shift_bound = A.add_right(1n+row, G.height(old_column), shift,
    A.lt_succ_le(row, G.height(old_column), below))
  +source_below = A.le_trans(Nat.add(1n+row, shift), Nat.add(G.height(old_column), shift), top,
    row_shift_bound, height_shift_bound)
  +source_lt = Predecessor.le_lt(Nat.add(row, shift), 27n+G.bottom(sprite_column), source_below)
  +source_prefix = Equal.cong(Nat, Bool, bound => Nat.is_lt(Nat.add(row, shift), bound),
    top, U32.ctz(G.packed_cells(sprite_column)),
    Equal.sym(Nat, U32.ctz(G.packed_cells(sprite_column)), top, encoded_bottom))
  Equal.trans(Bool,
    C.cell(U32.shrn(G.packed_cells(sprite_column), shift), row),
    C.cell(G.packed_cells(sprite_column), Nat.add(row, shift)), False{},
    FilterIndex.shrn_cell_index(G.packed_cells(sprite_column), shift, row),
    Scan.below(G.packed_cells(sprite_column), Nat.add(row, shift),
      Equal.trans(Bool,
        Nat.is_lt(Nat.add(row, shift), U32.ctz(G.packed_cells(sprite_column))),
        Nat.is_lt(Nat.add(row, shift), top), True{},
        Equal.sym(Bool, Nat.is_lt(Nat.add(row, shift), top),
          Nat.is_lt(Nat.add(row, shift), U32.ctz(G.packed_cells(sprite_column))), source_prefix),
        source_lt)))

def zero_lane_shifted_cell_false(+shift: Nat, +row: Nat) ->
  {C.cell(U32.shrn(G.packed_cells(0), shift), row) == False{} : Bool}:
  Equal.trans(Bool, C.cell(U32.shrn(G.packed_cells(0), shift), row), C.cell(0, row), False{},
    Equal.cong(U32, Bool, word => C.cell(word, row), U32.shrn(G.packed_cells(0), shift), 0, Sprite.zero_shift(shift)),
    RowRunLists.cell_zero(row))

def LaneEncoding(+raw: U32, empty: Bool) -> Type:
  match empty:
    case True{}: {raw == 0 : U32}
    case False{}: {U32.ctz(G.packed_cells(raw)) == 28n+G.bottom(raw) : Nat}

def ShapeEncoding(shape: G.Shape) -> Type:
  G.Shape{+a, +b, +c, +d, width} = shape
  LaneEncoding(a, U32.is_zero(a)) & LaneEncoding(b, U32.is_zero(b)) &
    LaneEncoding(c, U32.is_zero(c)) & LaneEncoding(d, U32.is_zero(d))

def canonical_encoding(+piece: G.Piece, +rotation: G.Rotation) -> ShapeEncoding(G.shape(piece, rotation)):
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

def ColumnSupport(+old: U32, +sprite: U32) -> Type:
  @+row: Nat -> {Nat.is_lt(row, G.height(old)) == True{} : Bool} ->
    {C.cell(sprite, row) == False{} : Bool}

def lane_if(+raw: U32, +old: U32, +shift: Nat, +row: Nat, +empty: Bool,
  flag: {U32.is_zero(raw) == empty : Bool},
  encoding: LaneEncoding(raw, empty),
  live: {Nat.is_le(G.height(old), 20n) == True{} : Bool},
  distance: {Nat.is_le(shift, G.distance(raw, old)) == True{} : Bool},
  below: {Nat.is_lt(row, G.height(old)) == True{} : Bool}) ->
  {C.cell(U32.shrn(G.packed_cells(raw), shift), row) == False{} : Bool}:
  match empty:
    case True{}:
      %Equal.sym(U32, raw, 0, encoding) :
        {C.cell(U32.shrn(G.packed_cells(_), shift), row) == False{} : Bool}
      zero_lane_shifted_cell_false(shift, row)
    case False{}:
      shifted_packed_lane_below_parent_top(raw, old, shift, row, flag, encoding, live, distance, below)

def lane(+raw: U32, +old: U32, +shift: Nat,
  encoding: LaneEncoding(raw, U32.is_zero(raw)),
  +live: {Nat.is_le(G.height(old), 20n) == True{} : Bool},
  +distance: {Nat.is_le(shift, G.distance(raw, old)) == True{} : Bool}) ->
  ColumnSupport(old, U32.shrn(G.packed_cells(raw), shift)):
  row => below => lane_if(raw, old, shift, row, U32.is_zero(raw), {==}, encoding, live, distance, below)

def WindowSupport(old: G.Window4, sprite: G.Window4) -> Type:
  G.Window4{a, b, c, d} = old
  G.Window4{p, q, r, s} = sprite
  ColumnSupport(a, p) & ColumnSupport(b, q) & ColumnSupport(c, r) & ColumnSupport(d, s)

def window(+old: G.Window4, +shape: G.Shape, encoding: ShapeEncoding(shape),
  heights: P.WindowHeights(old)) ->
  WindowSupport(old, P.sprite_window(shape, P.landing_shift(old, shape))):
  match old shape:
    case G.Window4{+a, +b, +c, +d} G.Shape{+p, +q, +r, +s, width}:
      (pa, pb, pc, pd) = encoding
      (ha, hb, hc, hd) = heights
      +da = G.distance(p, a)
      +db = G.distance(q, b)
      +dc = G.distance(r, c)
      +dd = G.distance(s, d)
      +left = Nat.min(da, db)
      +right = Nat.min(dc, dd)
      +shift = Nat.min(left, right)
      +left_bound = A.min_le_l(left, right)
      +right_bound = A.min_le_r(left, right)
      (lane(p, a, shift, pa, ha, A.le_trans(shift, left, da, left_bound, A.min_le_l(da, db))),
       lane(q, b, shift, pb, hb, A.le_trans(shift, left, db, left_bound, A.min_le_r(da, db))),
       lane(r, c, shift, pc, hc, A.le_trans(shift, right, dc, right_bound, A.min_le_l(dc, dd))),
       lane(s, d, shift, pd, hd, A.le_trans(shift, right, dd, right_bound, A.min_le_r(dc, dd))))

def zero_column(+old: U32) -> ColumnSupport(old, 0):
  row => below => RowRunLists.cell_zero(row)

def BoardSupport(old: G.Board, sprite: G.Board) -> Type:
  G.Board{a, b, c, d, e, f, g, h, i, j} = old
  G.Board{p, q, r, s, t, u, v, w, x, y} = sprite
  ColumnSupport(a, p) & ColumnSupport(b, q) & ColumnSupport(c, r) & ColumnSupport(d, s) &
    ColumnSupport(e, t) & ColumnSupport(f, u) & ColumnSupport(g, v) &
    ColumnSupport(h, w) & ColumnSupport(i, x) & ColumnSupport(j, y)

def insert(+column: Nat, +old: G.Board, +sprite: G.Window4,
  support: WindowSupport(G.read_window(column, old), sprite)) ->
  BoardSupport(old, G.put_window(column, G.empty(), sprite)):
  match column old sprite:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (pa, pb, pc, pd, zero_column(e),
       zero_column(f), zero_column(g), zero_column(h), zero_column(i), zero_column(j))
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), pa, pb, pc, pd,
       zero_column(f), zero_column(g), zero_column(h), zero_column(i), zero_column(j))
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), pa, pb, pc,
       pd, zero_column(g), zero_column(h), zero_column(i), zero_column(j))
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), pa, pb,
       pc, pd, zero_column(h), zero_column(i), zero_column(j))
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), pa,
       pb, pc, pd, zero_column(i), zero_column(j))
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), zero_column(e),
       pa, pb, pc, pd, zero_column(j))
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), zero_column(e),
       zero_column(f), pa, pb, pc, pd)
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), zero_column(e),
       zero_column(f), zero_column(g), pa, pb, pc)
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), zero_column(e),
       zero_column(f), zero_column(g), zero_column(h), pa, pb)
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (pa, pb, pc, pd) = support
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), zero_column(e),
       zero_column(f), zero_column(g), zero_column(h), zero_column(i), pa)
    case 10n+k G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (zero_column(a), zero_column(b), zero_column(c), zero_column(d), zero_column(e),
       zero_column(f), zero_column(g), zero_column(h), zero_column(i), zero_column(j))

def actual(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  live: {G.is_lost(board) == False{} : Bool}) ->
  BoardSupport(board, P.sprite(board, G.shape(piece, rotation), column)):
  +old = G.read_window(column, board)
  +shape = G.shape(piece, rotation)
  insert(column, board, P.sprite_window(shape, P.landing_shift(old, shape)),
    window(old, shape, canonical_encoding(piece, rotation), Limits.window_of_live(column, board, live)))

def at(+index: Nat, +old: G.Board, +sprite: G.Board, support: BoardSupport(old, sprite)) ->
  ColumnSupport(FloorBarrier.at(old, index), FloorBarrier.at(sprite, index)):
  match index old sprite:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (selected, _, _, _, _, _, _, _, _, _) = support
      selected
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, selected, _, _, _, _, _, _, _, _) = support
      selected
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, selected, _, _, _, _, _, _, _) = support
      selected
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, selected, _, _, _, _, _, _) = support
      selected
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, _, selected, _, _, _, _, _) = support
      selected
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, _, _, selected, _, _, _, _) = support
      selected
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, _, _, _, selected, _, _, _) = support
      selected
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, _, _, _, _, selected, _, _) = support
      selected
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, _, _, _, _, _, selected, _) = support
      selected
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      (_, _, _, _, _, _, _, _, _, selected) = support
      selected
    case 10n+k G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y}:
      zero_column(0)

def cell_at(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +index: Nat, +row: Nat,
  live: {G.is_lost(board) == False{} : Bool},
  below: {Nat.is_lt(row, G.height(FloorBarrier.at(board, index))) == True{} : Bool}) ->
  {C.cell(FloorBarrier.at(P.sprite(board, G.shape(piece, rotation), column), index), row)
    == False{} : Bool}:
  +sprite = P.sprite(board, G.shape(piece, rotation), column)
  at(index, board, sprite, actual(board, piece, rotation, column, live))(row, below)
