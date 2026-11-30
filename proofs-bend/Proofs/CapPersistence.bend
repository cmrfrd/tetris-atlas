import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Placement.bend as P
import ../Tetris/State.bend as State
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
  +child_live = valid_live(child, Pair.fst(State.BoardValid(child),
    {Nat.add(C.total(child), Nat.mul(0n, 10n)) == Nat.add(C.total(board), 4n) : Nat},
    GameHistory.step(parent, piece, rotation, column, next, 0n, (normalized, live), accepted)))
  +local_union = successor_column_union(board, sprite, child, index,
    InverseGrid.successful_zero_clear_union(parent, piece, rotation, column, next, normalized, accepted))
  +height_union = Equal.cong(U32, Nat, bits => G.height(bits), after, merged, local_union)
  +child_bound = height_at(index, child, Limits.of_board(child, child_live))
  +bounded = A.le_trans(G.height(merged), 20n, G.height(old),
    A.le_left(G.height(after), G.height(merged), 20n, height_union, child_bound),
    cell_lifts_height(old, 19n, already_top))
  land = LandedSupport.at(index, board, sprite, LandedSupport.actual(board, piece, rotation, column, live))
  Equal.trans(U32, after, merged, old, local_union, bounded_unchanged(old, added, land, bounded))
