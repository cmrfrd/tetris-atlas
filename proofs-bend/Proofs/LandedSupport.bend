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
