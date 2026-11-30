import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ../Tetris/State.bend as State
import ../Tetris/Occupancy.bend as Rows
import ./Arithmetic.bend as A
import ./FloorBarrier.bend as Columns
import ./FullClear.bend as FullClear
import ./GameHistory.bend as GameHistory
import ./InverseGrid.bend as InverseGrid
import ./LandedSupport.bend as LandedSupport
import ./Limits.bend as Limits
import ./Merge.bend as Merge
import ./Occupancy.bend as Occupancy
import ./ReturnTerminal.bend as BoolProof
import ./Scan.bend as Scan
import ./Support.bend as Support
import ./BoardHeight.bend as BoardHeight
import ./Capacity.bend as Capacity
import ./CapStrip.bend as CapStrip
import ./RowSupport.bend as RowSupport
import ./CapCoverage.bend as CapCoverage
import ./Predecessor.bend as Predecessor

def RowCut(+row: Nat, +height: Nat) -> Data:
  Either<&2, &2, {Nat.is_lt(row, height) == True{} : Bool},
    {Nat.is_le(height, row) == True{} : Bool}>

def cut(+row: Nat, +height: Nat) -> RowCut(row, height):
  match row height:
    case _ 0n: Inr{{==}}
    case 0n 1n+h: Inl{{==}}
    case 1n+r 1n+h: cut(r, h)

def sprite_cell_absent(+old: U32, +sprite: U32, +row: Nat,
  side: RowCut(row, G.height(old)),
  land: LandedSupport.ColumnSupport(old, sprite),
  bounded: {Nat.is_le(G.height(U32.or(old, sprite)), G.height(old)) == True{} : Bool}) ->
  {C.cell(sprite, row) == False{} : Bool}:
  match side:
    case Inl{below}: land(row, below)
    case Inr{above}:
      +prior = C.cell(old, row)
      +added = C.cell(sprite, row)
      +merged = U32.or(old, sprite)
      +absent = Support.column_bit_false(merged, row,
        A.le_trans(G.height(merged), G.height(old), row, bounded, above))
      BoolProof.or_right(prior, added,
        Equal.trans(Bool, Bool.or(prior, added), C.cell(merged, row), False{},
          Equal.sym(Bool, C.cell(merged, row), Bool.or(prior, added), Occupancy.cell_or(old, sprite, row)),
          absent))

def unchanged_if(+old: U32, +sprite: U32, +zero: Bool,
  flag: {U32.is_zero(sprite) == zero : Bool}, land: LandedSupport.ColumnSupport(old, sprite),
  bounded: {Nat.is_le(G.height(U32.or(old, sprite)), G.height(old)) == True{} : Bool}) ->
  {U32.or(old, sprite) == old : U32}:
  match zero:
    case True{}:
      %Equal.sym(U32, sprite, 0, FullClear.zero_true(sprite, flag)) :
        {U32.or(old, _) == old : U32}
      Merge.column_zero(old)
    case False{}:
      +row = U32.ctz(sprite)
      +absent = sprite_cell_absent(old, sprite, row, cut(row, G.height(old)), land, bounded)
      Empty.absurd({U32.or(old, sprite) == old : U32},
        A.false_true(Equal.trans(Bool, False{}, C.cell(sprite, row), True{},
          Equal.sym(Bool, C.cell(sprite, row), False{}, absent), Scan.selected(sprite, flag))))

def bounded_unchanged(+old: U32, +sprite: U32, land: LandedSupport.ColumnSupport(old,sprite),
  bounded: {Nat.is_le(G.height(U32.or(old,sprite)), G.height(old)) == True{} : Bool}) ->
  {U32.or(old,sprite) == old : U32}:
  unchanged_if(old, sprite, U32.is_zero(sprite), {==}, land, bounded)

def height_at(+index: Nat, +board: G.Board, heights: P.Heights(board)) ->
  {Nat.is_le(G.height(Columns.at(board, index)), 20n) == True{} : Bool}:
  match index board:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (selected, _, _, _, _, _, _, _, _, _) = heights
      selected
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, selected, _, _, _, _, _, _, _, _) = heights
      selected
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, selected, _, _, _, _, _, _, _) = heights
      selected
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, selected, _, _, _, _, _, _) = heights
      selected
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, _, selected, _, _, _, _, _) = heights
      selected
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, _, _, selected, _, _, _, _) = heights
      selected
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, _, _, _, selected, _, _, _) = heights
      selected
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, _, _, _, _, selected, _, _) = heights
      selected
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, _, _, _, _, _, selected, _) = heights
      selected
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j}:
      (_, _, _, _, _, _, _, _, _, selected) = heights
      selected
    case 10n+k G.Board{a, b, c, d, e, f, g, h, i, j}: {==}

def cell_lifts_height_if(+bits: U32, +row: Nat, side: RowCut(row, G.height(bits)),
  present: {C.cell(bits, row) == True{} : Bool}) ->
  {Nat.is_le(1n+row, G.height(bits)) == True{} : Bool}:
  match side:
    case Inl{below}: A.lt_succ_le(row, G.height(bits), below)
    case Inr{above}:
      Empty.absurd({Nat.is_le(1n+row, G.height(bits)) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, C.cell(bits, row), True{},
          Equal.sym(Bool, C.cell(bits, row), False{}, Support.column_bit_false(bits, row, above)),
          present)))

def cell_lifts_height(+bits: U32, +row: Nat, present: {C.cell(bits, row) == True{} : Bool}) ->
  {Nat.is_le(1n+row, G.height(bits)) == True{} : Bool}:
  cell_lifts_height_if(bits, row, cut(row, G.height(bits)), present)

def successor_column_union(+parent: G.Board, +sprite: G.Board, +child: G.Board, +index: Nat,
  child_union: {child == P.or_board(parent, sprite) : G.Board}) ->
  {Columns.at(child, index) == U32.or(Columns.at(parent, index), Columns.at(sprite, index)) : U32}:
  Equal.trans(U32, Columns.at(child, index), Columns.at(P.or_board(parent, sprite), index),
    U32.or(Columns.at(parent, index), Columns.at(sprite, index)),
    Equal.cong(G.Board, U32, board => Columns.at(board, index), child, P.or_board(parent, sprite), child_union),
    Columns.at_or(parent, sprite, index))

def valid_live(+board: G.Board, valid: State.BoardValid(board)) ->
  {G.is_lost(board) == False{} : Bool}:
  (_, live) = valid
  live

def next_live(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +lines: Nat, valid: State.BoardValid(State.state_board(parent)),
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {G.is_lost(State.state_board(next)) == False{} : Bool}:
  +child = State.state_board(next)
  +board = State.state_board(parent)
  valid_live(child, Pair.fst(State.BoardValid(child),
    {Nat.add(C.total(child), Nat.mul(lines, 10n)) == Nat.add(C.total(board), 4n) : Nat},
    GameHistory.step(parent, piece, rotation, column, next, lines, valid, accepted)))

def ceiling_column(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +index: Nat,
  +live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  already_top: {C.cell(Columns.at(State.state_board(parent), index), 19n) == True{} : Bool}) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  +board = State.state_board(parent)
  +child = State.state_board(next)
  +sprite = P.sprite(board, G.shape(piece, rotation), column)
  +old = Columns.at(board, index)
  +added = Columns.at(sprite, index)
  +after = Columns.at(child, index)
  +merged = U32.or(old, added)
  +child_live = next_live(parent, piece, rotation, column, next, 0n, (normalized, live), accepted)
  +local_union = successor_column_union(board, sprite, child, index,
    InverseGrid.successful_zero_clear_union(parent, piece, rotation, column, next, normalized, accepted))
  +height_union = Equal.cong(U32, Nat, bits => G.height(bits), after, merged, local_union)
  +child_bound = height_at(index, child, Limits.of_board(child, child_live))
  +bounded = A.le_trans(G.height(merged), 20n, G.height(old),
    A.le_left(G.height(after), G.height(merged), 20n, height_union, child_bound),
    cell_lifts_height(old, 19n, already_top))
  land = LandedSupport.at(index, board, sprite, LandedSupport.actual(board, piece, rotation, column, live))
  Equal.trans(U32, after, merged, old, local_union, bounded_unchanged(old, added, land, bounded))

def left_union(+parent: G.Board, +sprite: G.Board, +child: G.Board, +index: Nat,
  child_union: {child == P.or_board(parent, sprite) : G.Board}) ->
  {CapStrip.left_column(child, index) ==
    U32.or(CapStrip.left_column(parent, index), CapStrip.left_column(sprite, index)) : U32}:
  match index:
    case 0n: {==}
    case 1n+i: successor_column_union(parent, sprite, child, i, child_union)

def added_height_bound(+old: U32, +added: U32, +child: U32, +bound: Nat,
  union: {child == U32.or(old, added) : U32},
  within: {Nat.is_le(G.height(child), bound) == True{} : Bool}) ->
  {Nat.is_le(G.height(added), bound) == True{} : Bool}:
  +both = U32.or(old, added)
  +h = Equal.trans(Nat, G.height(child), G.height(both), Nat.max(G.height(old), G.height(added)),
    Equal.cong(U32, Nat, bits => G.height(bits), child, both, union), BoardHeight.column_or(old, added))
  Capacity.max_right(G.height(old), G.height(added), bound,
    A.le_left(G.height(child), Nat.max(G.height(old), G.height(added)), bound, h, within))

def observed_union_bit(+old: U32, +added: U32, +child: U32, +row: Nat,
  union: {child == U32.or(old, added) : U32}) ->
  {C.cell(child, row) == Bool.or(C.cell(old, row), C.cell(added, row)) : Bool}:
  Equal.trans(Bool, C.cell(child, row), C.cell(U32.or(old, added), row),
    Bool.or(C.cell(old, row), C.cell(added, row)),
    Equal.cong(U32, Bool, bits => C.cell(bits, row), child, U32.or(old, added), union),
    Occupancy.cell_or(old, added, row))

def sprite_bit_absent(+old: U32, +added: U32, +child: U32, +row: Nat,
  union: {child == U32.or(old, added) : U32},
  missing: {C.cell(child, row) == False{} : Bool}) ->
  {C.cell(added, row) == False{} : Bool}:
  +prior = C.cell(old, row)
  +sprite = C.cell(added, row)
  BoolProof.or_right(prior, sprite,
    Equal.trans(Bool, Bool.or(prior, sprite), C.cell(child, row), False{},
      Equal.sym(Bool, C.cell(child, row), Bool.or(prior, sprite), observed_union_bit(old, added, child, row, union)),
      missing))

def old_top_present(+old: U32, +added: U32, +child: U32,
  union: {child == U32.or(old, added) : U32},
  present: {C.cell(child, 19n) == True{} : Bool},
  missing: {C.cell(added, 19n) == False{} : Bool}) ->
  {C.cell(old, 19n) == True{} : Bool}:
  +prior = C.cell(old, 19n)
  +sprite = C.cell(added, 19n)
  +after = C.cell(child, 19n)
  +no_change = Equal.trans(Bool, after, Bool.or(prior, sprite), prior,
    observed_union_bit(old, added, child, 19n, union),
    Equal.trans(Bool, Bool.or(prior, sprite), Bool.or(prior, False{}), prior,
      Equal.cong(Bool, Bool, bit => Bool.or(prior, bit), sprite, False{}, missing),
      RowSupport.or_false(prior)))
  Equal.trans(Bool, prior, after, True{}, Equal.sym(Bool, after, prior, no_change), present)

def isolated_column_from_sprite_gap(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State, +index: Nat, +offset: Nat,
  +live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  within: {Nat.is_le(offset, 2n) == True{} : Bool},
  top: {C.cell(Columns.at(State.state_board(next), index), 19n) == True{} : Bool},
  left_bound: {Nat.is_le(G.height(CapStrip.left_column(State.state_board(next), index)), 17n+offset) == True{} : Bool},
  right_bound: {Nat.is_le(G.height(Columns.at(State.state_board(next), 1n+index)), 17n+offset) == True{} : Bool},
  sprite_gap: {C.cell(Columns.at(P.sprite(State.state_board(parent), G.shape(piece, rotation), column), index),
    16n+offset) == False{} : Bool}) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  +board = State.state_board(parent)
  +child = State.state_board(next)
  +sprite = P.sprite(board, G.shape(piece, rotation), column)
  +old = Columns.at(board, index)
  +added = Columns.at(sprite, index)
  +after = Columns.at(child, index)
  +union = InverseGrid.successful_zero_clear_union(parent, piece, rotation, column, next, normalized, accepted)
  +local = successor_column_union(board, sprite, child, index, union)
  +child_live = next_live(parent, piece, rotation, column, next, 0n, (normalized, live), accepted)
  +center = added_height_bound(old, added, after, 20n, local,
    height_at(index, child, Limits.of_board(child, child_live)))
  +left = added_height_bound(CapStrip.left_column(board, index), CapStrip.left_column(sprite, index),
    CapStrip.left_column(child, index), 17n+offset, left_union(board, sprite, child, index, union), left_bound)
  +right = added_height_bound(Columns.at(board, 1n+index), Columns.at(sprite, 1n+index),
    Columns.at(child, 1n+index), 17n+offset, successor_column_union(board, sprite, child, 1n+index, union),
    right_bound)
  +missing = CapStrip.bounded_landed_top_absent(board, piece, rotation, column, index, offset,
    InverseGrid.successful_draw_fits(parent, piece, rotation, column, next, 0n, accepted),
    within, sprite_gap, center, left, right)
  ceiling_column(parent, piece, rotation, column, next, index, live, normalized, accepted,
    old_top_present(old, added, after, local, top, missing))

def isolated_gapped_column(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State, +index: Nat, +offset: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  within: {Nat.is_le(offset, 2n) == True{} : Bool},
  top: {C.cell(Columns.at(State.state_board(next), index), 19n) == True{} : Bool},
  left_bound: {Nat.is_le(G.height(CapStrip.left_column(State.state_board(next), index)), 17n+offset) == True{} : Bool},
  right_bound: {Nat.is_le(G.height(Columns.at(State.state_board(next), 1n+index)), 17n+offset) == True{} : Bool},
  gap: {C.cell(Columns.at(State.state_board(next), index), 16n+offset) == False{} : Bool}) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  +board = State.state_board(parent)
  +child = State.state_board(next)
  +sprite = P.sprite(board, G.shape(piece, rotation), column)
  +union = InverseGrid.successful_zero_clear_union(parent, piece, rotation, column, next, normalized, accepted)
  isolated_column_from_sprite_gap(parent, piece, rotation, column, next, index, offset, live,
    normalized, accepted, within, top, left_bound, right_bound,
    sprite_bit_absent(Columns.at(board, index), Columns.at(sprite, index), Columns.at(child, index),
      16n+offset, successor_column_union(board, sprite, child, index, union), gap))

def below_height(+row: Nat, +height: Nat, high: {Nat.is_le(1n+row, height) == True{} : Bool}) ->
  {Nat.is_lt(row, height) == True{} : Bool}:
  match height:
    case 0n:
      Empty.absurd({Nat.is_lt(row, 0n) == True{} : Bool}, A.false_true(high))
    case 1n+h: Predecessor.le_lt(row, h, high)

def isolated_column_from_parent_support(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State, +index: Nat, +offset: Nat,
  +live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  within: {Nat.is_le(offset, 2n) == True{} : Bool},
  top: {C.cell(Columns.at(State.state_board(next), index), 19n) == True{} : Bool},
  left_bound: {Nat.is_le(G.height(CapStrip.left_column(State.state_board(next), index)), 17n+offset) == True{} : Bool},
  right_bound: {Nat.is_le(G.height(Columns.at(State.state_board(next), 1n+index)), 17n+offset) == True{} : Bool},
  parent_support: {C.cell(Columns.at(State.state_board(parent), index), 16n+offset) == True{} : Bool}) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  +board = State.state_board(parent)
  +old = Columns.at(board, index)
  +row: Nat = 16n+offset
  +missing = LandedSupport.cell_at(board, piece, rotation, column, index, row, live,
    below_height(row, G.height(old), cell_lifts_height(old, row, parent_support)))
  isolated_column_from_sprite_gap(parent, piece, rotation, column, next, index, offset, live,
    normalized, accepted, within, top, left_bound, right_bound, missing)

def isolated_column_from_packed_parent(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation,
  +column: Nat, +next: G.State, +index: Nat, +offset: Nat,
  +before: +List<U32>, +after: +List<U32>,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  +within: {Nat.is_le(offset, 2n) == True{} : Bool},
  top: {C.cell(Columns.at(State.state_board(next), index), 19n) == True{} : Bool},
  left_bound: {Nat.is_le(G.height(CapStrip.left_column(State.state_board(next), index)), 17n+offset) == True{} : Bool},
  right_bound: {Nat.is_le(G.height(Columns.at(State.state_board(next), 1n+index)), 17n+offset) == True{} : Bool},
  layout: {C.columns(State.state_board(parent)) == List.append(&2, U32, before,
    Con{Columns.at(State.state_board(parent), index), after}) : +List<U32>},
  packed: {Rows.packed(State.state_board(parent)) == True{} : Bool},
  occupied: {C.cell(Rows.rows(State.state_board(parent)), 19n) == True{} : Bool},
  prefix: CapCoverage.NoRowCells(before, 16n+offset),
  suffix: CapCoverage.NoRowCells(after, 16n+offset)) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  +board = State.state_board(parent)
  +old = Columns.at(board, index)
  +row: Nat = 16n+offset
  +ordered = A.le_step(row, 18n, A.add_left(16n, offset, 2n, within))
  +support = CapCoverage.packed_row_forces_only_column(board, before, old, after, row, 19n,
    layout, packed, ordered, occupied, prefix, suffix)
  isolated_column_from_parent_support(parent, piece, rotation, column, next, index, offset,
    live, normalized, accepted, within, top, left_bound, right_bound, support)
