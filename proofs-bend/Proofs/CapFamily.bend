import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Occupancy.bend as Rows
import ../Tetris/Placement.bend as Placement
import ../Tetris/State.bend as State
import ../Tetris/Solid.bend as Solid
import ../Tetris/CodecArithmetic.bend as Counts
import ./Arithmetic.bend as A
import ./CapCoverage.bend as Coverage
import ./CapLayout.bend as Layout
import ./CapPersistence.bend as Persistence
import ./CapStrip.bend as Strip
import ./Equality.bend as Equality
import ./FloorBarrier.bend as Columns
import ./InverseGrid.bend as InverseGrid
import ./OverflowAttribution.bend as Overflow
import ./Policy.bend as Policy
import ./Predecessor.bend as Predecessor
import ./RowRunLists.bend as RowRunLists
import ./Support.bend as Support

# A fixed pair of nonadjacent ceiling columns. Hole rows are zero-based.
type Pattern is Data:
  Pattern{left: Nat, spacer_tail: Nat, hole_offset: Nat, gap_on_left: Bool}

def hole_row(offset: Nat) -> Nat:
  16n+offset

def gap_index(+left: Nat, +spacer_tail: Nat, gap_on_left: Bool) -> Nat:
  match gap_on_left:
    case True{}: left
    case False{}: Layout.right_index(left, spacer_tail)

def other_index(+left: Nat, +spacer_tail: Nat, gap_on_left: Bool) -> Nat:
  match gap_on_left:
    case True{}: Layout.right_index(left, spacer_tail)
    case False{}: left

def fits_offset(offset: Nat) -> Bool:
  Nat.is_le(offset, 2n)

def layout_low(+board: G.Board, +left: Nat, +spacer_tail: Nat, offset: Nat) -> Bool:
  Layout.ordinary_low(C.columns(board), left, spacer_tail, hole_row(offset))

def top_at(board: G.Board, index: Nat) -> Bool:
  C.cell(Columns.at(board, index), 19n)

def hole_at(board: G.Board, index: Nat, offset: Nat) -> Bool:
  Bool.not(C.cell(Columns.at(board, index), hole_row(offset)))

# This geometry contains the counted two-hole family and also permits other masks.
def member(pattern: Pattern, +board: G.Board) -> Bool:
  Pattern{+left, +spacer_tail, +offset, gap_on_left} = pattern
  Bool.and(fits_offset(offset),
    Bool.and(layout_low(board, left, spacer_tail, offset),
      Bool.and(top_at(board, left),
        Bool.and(top_at(board, Layout.right_index(left, spacer_tail)),
          hole_at(board, gap_index(left, spacer_tail, gap_on_left), offset)))))

def Evidence(pattern: Pattern, +board: G.Board) -> Type:
  Pattern{+left, +spacer_tail, +offset, gap_on_left} = pattern
  {fits_offset(offset) == True{} : Bool} &
    {layout_low(board, left, spacer_tail, offset) == True{} : Bool} &
    {top_at(board, left) == True{} : Bool} &
    {top_at(board, Layout.right_index(left, spacer_tail)) == True{} : Bool} &
    {hole_at(board, gap_index(left, spacer_tail, gap_on_left), offset) == True{} : Bool}

def unpack(+pattern: Pattern, +board: G.Board, +yes: {member(pattern, board) == True{} : Bool}) ->
  Evidence(pattern, board):
  match pattern:
    case Pattern{+left, +spacer_tail, +offset, gap_on_left}:
      +oa = fits_offset(offset)
      +ob = layout_low(board, left, spacer_tail, offset)
      +oc = top_at(board, left)
      +od = top_at(board, Layout.right_index(left, spacer_tail))
      +oe = hole_at(board, gap_index(left, spacer_tail, gap_on_left), offset)
      +cd = Bool.and(oc, Bool.and(od, oe))
      +bd = Bool.and(ob, cd)
      +de = Bool.and(od, oe)
      +after_a = Equality.and_right(oa, bd, yes)
      +after_b = Equality.and_right(ob, cd, after_a)
      +after_c = Equality.and_right(oc, de, after_b)
      (Equality.and_left(oa, bd, yes), Equality.and_left(ob, cd, after_a),
        Equality.and_left(oc, de, after_b), Equality.and_left(od, oe, after_c),
        Equality.and_right(od, oe, after_c))

def pack_member(+pattern: Pattern, +board: G.Board, evidence: Evidence(pattern, board)) ->
  {member(pattern, board) == True{} : Bool}:
  match pattern:
    case Pattern{+left, +spacer_tail, +offset, gap_on_left}:
      (a, b, c, d, e) = evidence
      +oa = fits_offset(offset)
      +ob = layout_low(board, left, spacer_tail, offset)
      +oc = top_at(board, left)
      +od = top_at(board, Layout.right_index(left, spacer_tail))
      +oe = hole_at(board, gap_index(left, spacer_tail, gap_on_left), offset)
      Policy.and_intro(oa, Bool.and(ob, Bool.and(oc, Bool.and(od, oe))), a,
        Policy.and_intro(ob, Bool.and(oc, Bool.and(od, oe)), b,
          Policy.and_intro(oc, Bool.and(od, oe), c,
            Policy.and_intro(od, oe, d, e))))

def Apart(+small: Nat, +large: Nat) -> Type:
  {Nat.is_eq(small, large) == False{} : Bool} & {Nat.is_eq(large, small) == False{} : Bool}

def apart(+small: Nat, +large: Nat, less: {Nat.is_lt(small, large) == True{} : Bool}) -> Apart(small, large):
  match small large:
    case 0n 0n: Empty.absurd(Apart(0n, 0n), A.false_true(less))
    case 0n 1n+l: ({==}, {==})
    case 1n+s 0n: Empty.absurd(Apart(1n+s, 0n), A.false_true(less))
    case 1n+s 1n+l: apart(s, l, less)

def le_sum(+base: Nat, +tail: Nat) -> {Nat.is_le(base, Nat.add(base, tail)) == True{} : Bool}:
  match base:
    case 0n: A.zero_le(tail)
    case 1n+n: le_sum(n, tail)

def earlier_diff(+small: Nat, +large: Nat, less: {Nat.is_lt(small, large) == True{} : Bool}) ->
  {Nat.is_eq(small, large) == False{} : Bool}:
  Pair.fst({Nat.is_eq(small, large) == False{} : Bool}, {Nat.is_eq(large, small) == False{} : Bool},
    apart(small, large, less))

def later_diff(+small: Nat, +large: Nat, less: {Nat.is_lt(small, large) == True{} : Bool}) ->
  {Nat.is_eq(large, small) == False{} : Bool}:
  Pair.snd({Nat.is_eq(small, large) == False{} : Bool}, {Nat.is_eq(large, small) == False{} : Bool},
    apart(small, large, less))

def before_successor_diff(+base: Nat) -> {Nat.is_eq(base, 1n+base) == False{} : Bool}:
  earlier_diff(base, 1n+base, Predecessor.le_lt(base, base, A.le_refl(base)))

def after_successor_diff(+base: Nat) -> {Nat.is_eq(1n+base, base) == False{} : Bool}:
  later_diff(base, 1n+base, Predecessor.le_lt(base, base, A.le_refl(base)))

def NeighborhoodBounds(+board: G.Board, +index: Nat, +offset: Nat) -> Type:
  {Layout.height_fits(Strip.left_column(board, index), 17n+offset) == True{} : Bool} &
    {Layout.height_fits(Columns.at(board, 1n+index), 17n+offset) == True{} : Bool}

def left_right_low(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  {Layout.height_fits(Columns.at(board, 1n+left), hole_row(offset)) == True{} : Bool}:
  +right = Layout.right_index(left, spacer_tail)
  x = after_successor_diff(left)
  y = earlier_diff(1n+left, right,
    Predecessor.le_lt(1n+left, 1n+Nat.add(left, spacer_tail), le_sum(left, spacer_tail)))
  Layout.board_ordinary_low_at(board, left, spacer_tail, 1n+left, hole_row(offset), within, x, y)

def left_left_low(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  {Layout.height_fits(Strip.left_column(board, left), hole_row(offset)) == True{} : Bool}:
  match left:
    case 0n: A.zero_le(hole_row(offset))
    case 1n+l:
      x = before_successor_diff(l)
      +right = Layout.right_index(1n+l, spacer_tail)
      y = earlier_diff(l, right, Predecessor.le_lt(l, 2n+Nat.add(l, spacer_tail),
        A.le_step(l, 1n+Nat.add(l, spacer_tail), A.le_step(l, Nat.add(l, spacer_tail), le_sum(l, spacer_tail)))))
      Layout.board_ordinary_low_at(board, 1n+l, spacer_tail, l, hole_row(offset), within, x, y)

def right_left_low(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  {Layout.height_fits(Strip.left_column(board, Layout.right_index(left, spacer_tail)), hole_row(offset))
    == True{} : Bool}:
  +index: Nat = 1n+Nat.add(left, spacer_tail)
  x = later_diff(left, index, Predecessor.le_lt(left, Nat.add(left, spacer_tail), le_sum(left, spacer_tail)))
  y = before_successor_diff(index)
  Layout.board_ordinary_low_at(board, left, spacer_tail, index, hole_row(offset), within, x, y)

def right_right_low(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  {Layout.height_fits(Columns.at(board, 1n+Layout.right_index(left, spacer_tail)), hole_row(offset))
    == True{} : Bool}:
  +right = Layout.right_index(left, spacer_tail)
  +index: Nat = 1n+right
  x = later_diff(left, index, Predecessor.le_lt(left, right,
    A.le_step(left, 1n+Nat.add(left, spacer_tail), A.le_step(left, Nat.add(left, spacer_tail), le_sum(left, spacer_tail)))))
  y = after_successor_diff(right)
  Layout.board_ordinary_low_at(board, left, spacer_tail, index, hole_row(offset), within, x, y)

def left_neighbors(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  +within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) -> NeighborhoodBounds(board, left, offset):
  +row = hole_row(offset)
  (A.le_step(G.height(Strip.left_column(board, left)), row, left_left_low(board, left, spacer_tail, offset, within)),
    A.le_step(G.height(Columns.at(board, 1n+left)), row, left_right_low(board, left, spacer_tail, offset, within)))

def right_neighbors(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  +within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  NeighborhoodBounds(board, Layout.right_index(left, spacer_tail), offset):
  +right = Layout.right_index(left, spacer_tail)
  +row = hole_row(offset)
  (A.le_step(G.height(Strip.left_column(board, right)), row, right_left_low(board, left, spacer_tail, offset, within)),
    A.le_step(G.height(Columns.at(board, 1n+right)), row, right_right_low(board, left, spacer_tail, offset, within)))

def role_neighbors(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat, +choose_left: Bool,
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  NeighborhoodBounds(board, gap_index(left, spacer_tail, choose_left), offset):
  match choose_left:
    case True{}: left_neighbors(board, left, spacer_tail, offset, within)
    case False{}: right_neighbors(board, left, spacer_tail, offset, within)

def orient_top(+board: G.Board, +left: Nat, +spacer_tail: Nat, +choose_left: Bool,
  a: {top_at(board, left) == True{} : Bool},
  b: {top_at(board, Layout.right_index(left, spacer_tail)) == True{} : Bool}) ->
  {top_at(board, gap_index(left, spacer_tail, choose_left)) == True{} : Bool}:
  match choose_left:
    case True{}: a
    case False{}: b

def other_neighbors(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat, +gap_on_left: Bool,
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool}) ->
  NeighborhoodBounds(board, other_index(left, spacer_tail, gap_on_left), offset):
  match gap_on_left:
    case True{}: right_neighbors(board, left, spacer_tail, offset, within)
    case False{}: left_neighbors(board, left, spacer_tail, offset, within)

def other_top(+board: G.Board, +left: Nat, +spacer_tail: Nat, +gap_on_left: Bool,
  a: {top_at(board, left) == True{} : Bool},
  b: {top_at(board, Layout.right_index(left, spacer_tail)) == True{} : Bool}) ->
  {top_at(board, other_index(left, spacer_tail, gap_on_left)) == True{} : Bool}:
  match gap_on_left:
    case True{}: b
    case False{}: a

def reorder_top(+board: G.Board, +left: Nat, +spacer_tail: Nat, +gap_on_left: Bool,
  gapped: {top_at(board, gap_index(left, spacer_tail, gap_on_left)) == True{} : Bool},
  other: {top_at(board, other_index(left, spacer_tail, gap_on_left)) == True{} : Bool}) ->
  {top_at(board, left) == True{} : Bool} &
    {top_at(board, Layout.right_index(left, spacer_tail)) == True{} : Bool}:
  match gap_on_left:
    case True{}: (gapped, other)
    case False{}: (other, gapped)

def not_true_is_false(+bit: Bool, yes: {Bool.not(bit) == True{} : Bool}) -> {bit == False{} : Bool}:
  match bit:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(yes))

def not_false_is_true(+bit: Bool, no: {bit == False{} : Bool}) -> {Bool.not(bit) == True{} : Bool}:
  Equal.cong(Bool, Bool, Bool.not, bit, False{}, no)

def bit_from_child(+parent: U32, +child: U32, +row: Nat, +value: Bool, same: {child == parent : U32},
  observed: {C.cell(child, row) == value : Bool}) ->
  {C.cell(parent, row) == value : Bool}:
  Equal.trans(Bool, C.cell(parent, row), C.cell(child, row), value,
    Equal.cong(U32, Bool, bits => C.cell(bits, row), parent, child,
      Equal.sym(U32, child, parent, same)), observed)

def absent_in_list(+board: G.Board, +index: Nat, +row: Nat,
  missing: {C.cell(Columns.at(board, index), row) == False{} : Bool}) ->
  {C.cell(Layout.column_at(C.columns(board), index), row) == False{} : Bool}:
  Equal.trans(Bool, C.cell(Layout.column_at(C.columns(board), index), row),
    C.cell(Columns.at(board, index), row), False{},
    Equal.cong(U32, Bool, bits => C.cell(bits, row), Layout.column_at(C.columns(board), index),
      Columns.at(board, index), Layout.board_at(board, index)), missing)

def only_other(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat, +gap_on_left: Bool,
  low: {layout_low(board, left, spacer_tail, offset) == True{} : Bool},
  hole: {C.cell(Columns.at(board, gap_index(left, spacer_tail, gap_on_left)), hole_row(offset)) == False{} : Bool}) ->
  Layout.MissingExcept(C.columns(board), other_index(left, spacer_tail, gap_on_left), hole_row(offset)):
  match gap_on_left:
    case True{}:
      Layout.only_second_can_cover(C.columns(board), left, spacer_tail, hole_row(offset), low,
        absent_in_list(board, left, hole_row(offset), hole))
    case False{}:
      Layout.only_first_can_cover(C.columns(board), left, spacer_tail, hole_row(offset), low,
        absent_in_list(board, Layout.right_index(left, spacer_tail), hole_row(offset), hole))

def hole_row_fits(+offset: Nat, within: {fits_offset(offset) == True{} : Bool}) ->
  {Nat.is_le(hole_row(offset), 19n) == True{} : Bool}:
  A.le_step(hole_row(offset), 18n, A.add_left(16n, offset, 2n, within))

def forced_support(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat, +gap_on_left: Bool,
  within: {fits_offset(offset) == True{} : Bool},
  +low: {layout_low(board, left, spacer_tail, offset) == True{} : Bool},
  packed: {Rows.packed(board) == True{} : Bool},
  gap_top: {top_at(board, gap_index(left, spacer_tail, gap_on_left)) == True{} : Bool},
  absent: {C.cell(Columns.at(board, gap_index(left, spacer_tail, gap_on_left)), hole_row(offset)) == False{} : Bool}) ->
  {C.cell(Columns.at(board, other_index(left, spacer_tail, gap_on_left)), hole_row(offset)) == True{} : Bool}:
  +higher = Layout.occupied_from_column(board, gap_index(left, spacer_tail, gap_on_left), 19n, gap_top)
  +at_hole = Coverage.packed_lower_word(Rows.rows(board), hole_row(offset), 19n, packed,
    hole_row_fits(offset, within), higher)
  Layout.unique_occupied_column(board, other_index(left, spacer_tail, gap_on_left), hole_row(offset),
    only_other(board, left, spacer_tail, offset, gap_on_left, low, absent), at_hole)

def as_zero_clear(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +lines: Nat,
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  zero: {lines == 0n : Nat}) ->
  {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome}:
  Equal.trans(G.Outcome, State.play_draw(G.draw(parent, piece), rotation, column), G.Played{next, lines},
    G.Played{next, 0n}, accepted, Equal.cong(Nat, G.Outcome, k => G.Played{next, k}, lines, 0n, zero))

def zero_for_pair(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +lines: Nat, +left: Nat, +spacer_tail: Nat, +offset: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  +accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  within: {fits_offset(offset) == True{} : Bool},
  low: {layout_low(State.state_board(next), left, spacer_tail, offset) == True{} : Bool},
  a: {top_at(State.state_board(next), left) == True{} : Bool},
  b: {top_at(State.state_board(next), Layout.right_index(left, spacer_tail)) == True{} : Bool}) ->
  {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome}:
  +child = State.state_board(next)
  +spacer = Columns.at(child, 1n+left)
  +spacer_low = A.le_trans(G.height(spacer), hole_row(offset), 19n,
    left_right_low(child, left, spacer_tail, offset, low), hole_row_fits(offset, within))
  +split = Layout.board_separated_caps_gap(child, left, spacer_tail, a,
    Support.column_bit_false(spacer, 19n, spacer_low), b)
  +zero = Overflow.successful_draw_row_19_gap_implies_zero_lines(parent, piece, rotation, column, next,
    lines, live, normalized, accepted, split)
  as_zero_clear(parent, piece, rotation, column, next, lines, accepted, zero)

def keep_gapped(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +index: Nat, +offset: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  within: {fits_offset(offset) == True{} : Bool},
  top: {top_at(State.state_board(next), index) == True{} : Bool},
  gap: {C.cell(Columns.at(State.state_board(next), index), hole_row(offset)) == False{} : Bool},
  neighbors: NeighborhoodBounds(State.state_board(next), index, offset)) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  (before, after) = neighbors
  Persistence.isolated_gapped_column(parent, piece, rotation, column, next, index, offset,
    live, normalized, accepted, within, top, before, after, gap)

def keep_other(+parent: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +next: G.State, +index: Nat, +offset: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, 0n} : G.Outcome},
  within: {fits_offset(offset) == True{} : Bool},
  top: {top_at(State.state_board(next), index) == True{} : Bool},
  support: {C.cell(Columns.at(State.state_board(parent), index), hole_row(offset)) == True{} : Bool},
  neighbors: NeighborhoodBounds(State.state_board(next), index, offset)) ->
  {Columns.at(State.state_board(next), index) == Columns.at(State.state_board(parent), index) : U32}:
  (before, after) = neighbors
  Persistence.isolated_column_from_parent_support(parent, piece, rotation, column, next, index, offset,
    live, normalized, accepted, within, top, before, after, support)

def member_from_roles(+board: G.Board, +left: Nat, +spacer_tail: Nat, +offset: Nat, +gap_on_left: Bool,
  offset_ok: {fits_offset(offset) == True{} : Bool},
  within: {layout_low(board, left, spacer_tail, offset) == True{} : Bool},
  hole: {hole_at(board, gap_index(left, spacer_tail, gap_on_left), offset) == True{} : Bool},
  caps: {top_at(board, left) == True{} : Bool} &
    {top_at(board, Layout.right_index(left, spacer_tail)) == True{} : Bool}) ->
  {member(Pattern{left, spacer_tail, offset, gap_on_left}, board) == True{} : Bool}:
  (top_left, top_right) = caps
  pack_member(Pattern{left, spacer_tail, offset, gap_on_left}, board,
    (offset_ok, within, top_left, top_right, hole))

def predecessor_from_geometry(+pattern: Pattern, +parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  +live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  +normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  packed: {Rows.packed(State.state_board(parent)) == True{} : Bool},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  child_member: Evidence(pattern, State.state_board(next))) ->
  {member(pattern, State.state_board(parent)) == True{} : Bool}:
  match pattern:
    case Pattern{+left, +spacer_tail, +offset, +gap_on_left}:
      (+offset_ok, +within, +a, +b, child_hole) = child_member
      +board = State.state_board(parent)
      +child = State.state_board(next)
      +sprite = Placement.sprite(board, G.shape(piece, rotation), column)
      +gap_col = gap_index(left, spacer_tail, gap_on_left)
      +other_col = other_index(left, spacer_tail, gap_on_left)
      +gap_old = Columns.at(board, gap_col)
      +gap_new = Columns.at(child, gap_col)
      +other_old = Columns.at(board, other_col)
      +other_new = Columns.at(child, other_col)
      +row = hole_row(offset)
      +zero = zero_for_pair(parent, piece, rotation, column, next, lines, left, spacer_tail,
        offset, live, normalized, accepted, offset_ok, within, a, b)
      +union = InverseGrid.successful_zero_clear_union(parent, piece, rotation, column, next, normalized, zero)
      +past_low = Layout.board_ordinary_low_before_union(board, sprite, child, left, spacer_tail, row, union, within)
      +gap_top = orient_top(child, left, spacer_tail, gap_on_left, a, b)
      +second_top = other_top(child, left, spacer_tail, gap_on_left, a, b)
      +hole_new = not_true_is_false(C.cell(gap_new, row), child_hole)
      +gap_same = keep_gapped(parent, piece, rotation, column, next, gap_col, offset,
        live, normalized, zero, offset_ok, gap_top, hole_new, role_neighbors(child, left, spacer_tail, offset, gap_on_left, within))
      +past_gap_top = bit_from_child(gap_old, gap_new, 19n, True{}, gap_same, gap_top)
      +past_hole = bit_from_child(gap_old, gap_new, row, False{}, gap_same, hole_new)
      +support = forced_support(board, left, spacer_tail, offset, gap_on_left,
        offset_ok, past_low, packed, past_gap_top, past_hole)
      +other_same = keep_other(parent, piece, rotation, column, next, other_col, offset,
        live, normalized, zero, offset_ok, second_top, support, other_neighbors(child, left, spacer_tail, offset, gap_on_left, within))
      +past_other_top = bit_from_child(other_old, other_new, 19n, True{}, other_same, second_top)
      member_from_roles(board, left, spacer_tail, offset, gap_on_left,
        offset_ok, past_low, not_false_is_true(C.cell(gap_old, row), past_hole),
        reorder_top(board, left, spacer_tail, gap_on_left, past_gap_top, past_other_top))

def predecessor(+pattern: Pattern, +parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(State.state_board(parent)) == False{} : Bool},
  normalized: {G.full_rows(State.state_board(parent)) == 0 : U32},
  packed: {Rows.packed(State.state_board(parent)) == True{} : Bool},
  accepted: {State.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  child: {member(pattern, State.state_board(next)) == True{} : Bool}) ->
  {member(pattern, State.state_board(parent)) == True{} : Bool}:
  predecessor_from_geometry(pattern, parent, piece, rotation, column, next, lines,
    live, normalized, packed, accepted, unpack(pattern, State.state_board(next), child))

def empty_list_at(+count: Nat, +index: Nat) ->
  {Layout.column_at(RowRunLists.zero_columns(count), index) == 0 : U32}:
  match count index:
    case 0n _: {==}
    case 1n+n 0n: {==}
    case 1n+n 1n+i: empty_list_at(n, i)

def empty_top_absent(+index: Nat) -> {top_at(G.empty(), index) == False{} : Bool}:
  %Layout.board_at(G.empty(), index) : {C.cell(_, 19n) == False{} : Bool}
  %Equal.sym(U32, Layout.column_at(RowRunLists.zero_columns(10n), index), 0, empty_list_at(10n, index)) :
    {C.cell(_, 19n) == False{} : Bool}
  {==}

def reject_empty_evidence(+pattern: Pattern, evidence: Evidence(pattern, G.empty())) -> Empty:
  match pattern:
    case Pattern{+left, spacer_tail, offset, gap_on_left}:
      (_, _, top, _, _) = evidence
      A.false_true(Equal.trans(Bool, False{}, top_at(G.empty(), left), True{},
        Equal.sym(Bool, top_at(G.empty(), left), False{}, empty_top_absent(left)), top))

def empty_if(+pattern: Pattern, found: Bool, checked: {member(pattern, G.empty()) == found : Bool}) ->
  {member(pattern, G.empty()) == False{} : Bool}:
  match found:
    case False{}: checked
    case True{}: Empty.absurd({member(pattern, G.empty()) == False{} : Bool},
      reject_empty_evidence(pattern, unpack(pattern, G.empty(), checked)))

def empty_outside(+pattern: Pattern) -> {member(pattern, G.empty()) == False{} : Bool}:
  empty_if(pattern, member(pattern, G.empty()), {==})

def ordinary_columns(+columns: +List<U32>, +left: Nat, +spacer_tail: Nat) -> +List<U32>:
  +remaining = List.drop(&2, U32, columns, 1n+left)
  List.append(&2, U32, List.take(&2, U32, columns, left),
    List.append(&2, U32, List.take(&2, U32, remaining, 1n+spacer_tail),
      List.drop(&2, U32, remaining, 2n+spacer_tail)))

type Profile is Data:
  Profile{solid: Bool, empty: Bool, height_sum: Nat}

def profile_cons(+head: U32, suffix: Profile) -> Profile:
  Profile{solid, empty, total} = suffix
  Profile{Bool.and(Solid.column(head), solid), Bool.or(U32.is_zero(head), empty),
    Nat.add(G.height(head), total)}

def profile(+columns: +List<U32>) -> Profile:
  match columns:
    case Nil{}: Profile{True{}, False{}, 0n}
    case Con{head, tail}: profile_cons(head, profile(tail))

def ordinary_profile_fits(profile: Profile, odd: Bool) -> Bool:
  Profile{solid, empty, total} = profile
  +parity = Counts.odd_rows(total)
  Bool.and(solid, Bool.and(empty, Bool.pick(Bool, odd, parity, Bool.not(parity))))

def upper_filled(column: U32, start: Nat, count: Nat) -> Bool:
  U32.is_eq(U32.shrn(column, start), U32{C.low_mask(32n, count)})

def ordinary_fits(board: G.Board, left: Nat, spacer_tail: Nat, odd: Bool) -> Bool:
  ordinary_profile_fits(profile(ordinary_columns(C.columns(board), left, spacer_tail)), odd)

# The member guard supplies the fixed hole and the ordinary-height limit.
# The requested population determines whether a lower gap is allowed.
def solid_cap_profile(pattern: Pattern, +board: G.Board, population: Nat, ordinary_odd: Bool) -> Bool:
  Pattern{+left, +spacer_tail, +offset, +gap_on_left} = pattern
  +gapped = Columns.at(board, gap_index(left, spacer_tail, gap_on_left))
  +solid = Columns.at(board, other_index(left, spacer_tail, gap_on_left))
  Bool.and(U32.is_eq(solid, 1048575),
    Bool.and(upper_filled(gapped, 17n+offset, Nat.sub(3n, offset)),
      Bool.and(Nat.is_eq(C.column_count(gapped), population),
        ordinary_fits(board, left, spacer_tail, ordinary_odd))))

def counted_profile(pattern: Pattern, board: G.Board) -> Bool:
  solid_cap_profile(pattern, board, 18n, False{})

def one_hole_member(+pattern: Pattern, +board: G.Board) -> Bool:
  Bool.and(member(pattern, board), solid_cap_profile(pattern, board, 19n, True{}))

def counted_member(+pattern: Pattern, +board: G.Board) -> Bool:
  Bool.and(member(pattern, board), counted_profile(pattern, board))

# One cap holds the highest hole at y. The other cap holds exactly one
# lower hole and remains filled at y. Their roles are determined by y.
def split_profile(pattern: Pattern, +board: G.Board) -> Bool:
  Pattern{+left, +spacer_tail, +offset, +gap_on_left} = pattern
  +gapped = Columns.at(board, gap_index(left, spacer_tail, gap_on_left))
  +other = Columns.at(board, other_index(left, spacer_tail, gap_on_left))
  Bool.and(upper_filled(gapped, 17n+offset, Nat.sub(3n, offset)),
    Bool.and(upper_filled(other, 16n+offset, Nat.sub(4n, offset)),
      Bool.and(Nat.is_eq(C.column_count(gapped), 19n),
        Bool.and(Nat.is_eq(C.column_count(other), 19n), ordinary_fits(board, left, spacer_tail, False{})))))

def split_member(+pattern: Pattern, +board: G.Board) -> Bool:
  Bool.and(member(pattern, board), split_profile(pattern, board))

def refine_outside(+base: Bool, refinement: Bool, outside: {base == False{} : Bool}) ->
  {Bool.and(base, refinement) == False{} : Bool}:
  Equal.cong(Bool, Bool, bit => Bool.and(bit, refinement), base, False{}, outside)

def counted_outside(+pattern: Pattern, +board: G.Board,
  outside: {member(pattern, board) == False{} : Bool}) ->
  {counted_member(pattern, board) == False{} : Bool}:
  refine_outside(member(pattern, board), counted_profile(pattern, board), outside)

def split_outside(+pattern: Pattern, +board: G.Board,
  outside: {member(pattern, board) == False{} : Bool}) ->
  {split_member(pattern, board) == False{} : Bool}:
  refine_outside(member(pattern, board), split_profile(pattern, board), outside)


def one_hole_outside(+pattern: Pattern, +board: G.Board,
  outside: {member(pattern, board) == False{} : Bool}) ->
  {one_hole_member(pattern, board) == False{} : Bool}:
  refine_outside(member(pattern, board), solid_cap_profile(pattern, board, 19n, True{}), outside)
