import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ../Tetris/Cells.bend as C
import ../Tetris/Occupancy.bend as O
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./BoardHeight.bend as BoardHeight
import ./Capacity.bend as Capacity
import ./Equality.bend as Equality
import ./Policy.bend as Policy
import ./CapCoverage.bend as Coverage
import ./FloorBarrier.bend as Columns
import ./Occupancy.bend as Occupancy
import ./RowRunLists.bend as RowRunLists
import ./RowSupport.bend as RowSupport
import ./Support.bend as Support

def column_at(+columns: +List<U32>, index: Nat) -> U32:
  match columns index:
    case Nil{} _: 0
    case Con{head, tail} 0n: head
    case Con{head, tail} 1n+i: column_at(tail, i)

def board_at(+board: G.Board, +index: Nat) ->
  {column_at(C.columns(board), index) == Columns.at(board, index) : U32}:
  match board index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n: {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n+i: {==}

def fold_cell_present(+columns: +List<U32>, +index: Nat, +row: Nat, +acc: Bool,
  present: {C.cell(column_at(columns, index), row) == True{} : Bool}) ->
  {Occupancy.at_fold(columns, row, acc) == True{} : Bool}:
  match columns index:
    case Nil{} _:
      Empty.absurd({acc == True{} : Bool}, A.false_true(Equal.trans(Bool, False{}, C.cell(0, row), True{},
        Equal.sym(Bool, C.cell(0, row), False{}, RowRunLists.cell_zero(row)), present)))
    case Con{+head, +tail} 0n:
      +next = Bool.or(acc, C.cell(head, row))
      +seen = Equal.trans(Bool, next, Bool.or(acc, True{}), True{},
        Equal.cong(Bool, Bool, bit => Bool.or(acc, bit), C.cell(head, row), True{}, present),
        Bits.or_true(acc))
      %Equal.sym(Bool, next, True{}, seen) : {Occupancy.at_fold(tail, row, _) == True{} : Bool}
      Coverage.fold_seen(tail, row)
    case Con{head, tail} 1n+i: fold_cell_present(tail, i, row, Bool.or(acc, C.cell(head, row)), present)

def occupied_from_column(+board: G.Board, +index: Nat, +row: Nat,
  present: {C.cell(Columns.at(board, index), row) == True{} : Bool}) ->
  {C.cell(O.rows(board), row) == True{} : Bool}:
  +columns = C.columns(board)
  +selected = Equal.cong(U32, Bool, mask => C.cell(mask, row),
    column_at(columns, index), Columns.at(board, index), board_at(board, index))
  Equal.trans(Bool, C.cell(O.rows(board), row), Occupancy.at_fold(columns, row, False{}), True{},
    Coverage.folded_board_row(board, row),
    fold_cell_present(columns, index, row, False{},
      Equal.trans(Bool, C.cell(column_at(columns, index), row), C.cell(Columns.at(board, index), row),
        True{}, selected, present)))

def MissingExcept(+columns: +List<U32>, +keep: Nat, +row: Nat) -> Type:
  match columns keep:
    case Nil{} _: Unit
    case Con{head, tail} 0n: Coverage.NoRowCells(tail, row)
    case Con{head, tail} 1n+i: {C.cell(head, row) == False{} : Bool} & MissingExcept(tail, i, row)

def fold_only_column(+columns: +List<U32>, +keep: Nat, +row: Nat, missing: MissingExcept(columns, keep, row)) ->
  {Occupancy.at_fold(columns, row, False{}) == C.cell(column_at(columns, keep), row) : Bool}:
  match columns keep:
    case Nil{} _: Equal.sym(Bool, C.cell(0, row), False{}, RowRunLists.cell_zero(row))
    case Con{+head, +tail} 0n:
      Coverage.fold_empty(tail, row, C.cell(head, row), missing)
    case Con{+head, +tail} 1n+i:
      (absent, others) = missing
      %Equal.sym(Bool, C.cell(head, row), False{}, absent) :
        {Occupancy.at_fold(tail, row, _) == C.cell(column_at(tail, i), row) : Bool}
      fold_only_column(tail, i, row, others)

def unique_occupied_column(+board: G.Board, +keep: Nat, +row: Nat,
  missing: MissingExcept(C.columns(board), keep, row), occupied: {C.cell(O.rows(board), row) == True{} : Bool}) ->
  {C.cell(Columns.at(board, keep), row) == True{} : Bool}:
  +columns = C.columns(board)
  +wanted = C.cell(Columns.at(board, keep), row)
  +observed = C.cell(O.rows(board), row)
  +folded = Occupancy.at_fold(columns, row, False{})
  +picked = C.cell(column_at(columns, keep), row)
  +exact = Equal.trans(Bool, observed, folded, wanted,
    Coverage.folded_board_row(board, row),
    Equal.trans(Bool, folded, picked, wanted,
      fold_only_column(columns, keep, row, missing),
      Equal.cong(U32, Bool, mask => C.cell(mask, row), column_at(columns, keep), Columns.at(board, keep),
        board_at(board, keep))))
  Equal.trans(Bool, wanted, observed, True{}, Equal.sym(Bool, observed, wanted, exact), occupied)

def right_index(+left: Nat, +spacer_tail: Nat) -> Nat:
  2n+Nat.add(left, spacer_tail)

def height_fits(column: U32, limit: Nat) -> Bool:
  Nat.is_le(G.height(column), limit)

def all_low(+columns: +List<U32>, +limit: Nat) -> Bool:
  match columns:
    case Nil{}: True{}
    case Con{head, tail}: Bool.and(height_fits(head, limit), all_low(tail, limit))

# Scan to the second cap. Ordinary columns must fit on both sides of its slot.
def low_after_first(+columns: +List<U32>, +remaining: Nat, +limit: Nat) -> Bool:
  match columns remaining:
    case Nil{} _: False{}
    case Con{head, tail} 0n: all_low(tail, limit)
    case Con{head, tail} 1n+n:
      Bool.and(height_fits(head, limit), low_after_first(tail, n, limit))

# Both cap positions must occur, with at least one ordinary column between them.
def ordinary_low(+columns: +List<U32>, +left: Nat, +spacer_tail: Nat, +limit: Nat) -> Bool:
  match columns left:
    case Nil{} _: False{}
    case Con{head, tail} 0n: low_after_first(tail, 1n+spacer_tail, limit)
    case Con{head, tail} 1n+n:
      Bool.and(height_fits(head, limit), ordinary_low(tail, n, spacer_tail, limit))

def union_height_left(+old: U32, +sprite: U32, +limit: Nat,
  within: {height_fits(U32.or(old, sprite), limit) == True{} : Bool}) ->
  {height_fits(old, limit) == True{} : Bool}:
  Capacity.max_left(G.height(old), G.height(sprite), limit,
    A.le_left(G.height(U32.or(old, sprite)), Nat.max(G.height(old), G.height(sprite)), limit,
      BoardHeight.column_or(old, sprite), within))

def all_low_parent(+pairs: +List<C.ColumnPair>, +limit: Nat,
  +within: {all_low(C.unions(pairs), limit) == True{} : Bool}) ->
  {all_low(C.lefts(pairs), limit) == True{} : Bool}:
  match pairs:
    case Nil{}: {==}
    case Con{C.ColumnPair{+old, +sprite}, +tail}:
      +head = height_fits(U32.or(old, sprite), limit)
      +rest = all_low(C.unions(tail), limit)
      Policy.and_intro(height_fits(old, limit), all_low(C.lefts(tail), limit),
        union_height_left(old, sprite, limit, Equality.and_left(head, rest, within)),
        all_low_parent(tail, limit, Equality.and_right(head, rest, within)))

def low_after_first_parent(+pairs: +List<C.ColumnPair>, +remaining: Nat, +limit: Nat,
  +within: {low_after_first(C.unions(pairs), remaining, limit) == True{} : Bool}) ->
  {low_after_first(C.lefts(pairs), remaining, limit) == True{} : Bool}:
  match pairs remaining:
    case Nil{} _: within
    case Con{C.ColumnPair{old, sprite}, +tail} 0n: all_low_parent(tail, limit, within)
    case Con{C.ColumnPair{+old, +sprite}, +tail} 1n+n:
      +head = height_fits(U32.or(old, sprite), limit)
      +rest = low_after_first(C.unions(tail), n, limit)
      Policy.and_intro(height_fits(old, limit), low_after_first(C.lefts(tail), n, limit),
        union_height_left(old, sprite, limit, Equality.and_left(head, rest, within)),
        low_after_first_parent(tail, n, limit, Equality.and_right(head, rest, within)))

def ordinary_low_parent(+pairs: +List<C.ColumnPair>, +left: Nat, +spacer_tail: Nat, +limit: Nat,
  +within: {ordinary_low(C.unions(pairs), left, spacer_tail, limit) == True{} : Bool}) ->
  {ordinary_low(C.lefts(pairs), left, spacer_tail, limit) == True{} : Bool}:
  match pairs left:
    case Nil{} _: within
    case Con{C.ColumnPair{old, sprite}, +tail} 0n:
      low_after_first_parent(tail, 1n+spacer_tail, limit, within)
    case Con{C.ColumnPair{+old, +sprite}, +tail} 1n+n:
      +head = height_fits(U32.or(old, sprite), limit)
      +rest = ordinary_low(C.unions(tail), n, spacer_tail, limit)
      Policy.and_intro(height_fits(old, limit), ordinary_low(C.lefts(tail), n, spacer_tail, limit),
        union_height_left(old, sprite, limit, Equality.and_left(head, rest, within)),
        ordinary_low_parent(tail, n, spacer_tail, limit, Equality.and_right(head, rest, within)))

def left_views(+parent: G.Board, +sprite: G.Board) ->
  {C.lefts(C.boards(parent, sprite)) == C.columns(parent) : +List<U32>}:
  match parent sprite:
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y}: {==}

def union_views(+parent: G.Board, +sprite: G.Board) ->
  {C.unions(C.boards(parent, sprite)) == C.columns(P.or_board(parent, sprite)) : +List<U32>}:
  match parent sprite:
    case G.Board{a,b,c,d,e,f,g,h,i,j} G.Board{p,q,r,s,t,u,v,w,x,y}: {==}

def board_ordinary_low_before_union(+parent: G.Board, +sprite: G.Board, +child: G.Board,
  +left: Nat, +spacer_tail: Nat, +limit: Nat,
  merged: {child == P.or_board(parent, sprite) : G.Board},
  within: {ordinary_low(C.columns(child), left, spacer_tail, limit) == True{} : Bool}) ->
  {ordinary_low(C.columns(parent), left, spacer_tail, limit) == True{} : Bool}:
  +pairs = C.boards(parent, sprite)
  +columns = C.columns(child)
  +union = C.unions(pairs)
  +same_child = Equal.trans(+List<U32>, union, C.columns(P.or_board(parent, sprite)), columns,
    union_views(parent, sprite),
    Equal.cong(G.Board, +List<U32>, board => C.columns(board), P.or_board(parent, sprite), child,
      Equal.sym(G.Board, child, P.or_board(parent, sprite), merged)))
  +union_ok = Equal.trans(Bool, ordinary_low(union, left, spacer_tail, limit),
    ordinary_low(columns, left, spacer_tail, limit), True{},
    Equal.cong(+List<U32>, Bool, cols => ordinary_low(cols, left, spacer_tail, limit),
      union, columns, same_child), within)
  %left_views(parent, sprite) : {ordinary_low(_, left, spacer_tail, limit) == True{} : Bool}
  ordinary_low_parent(pairs, left, spacer_tail, limit, union_ok)

def all_low_at(+columns: +List<U32>, +index: Nat, +limit: Nat,
  within: {all_low(columns, limit) == True{} : Bool}) ->
  {height_fits(column_at(columns, index), limit) == True{} : Bool}:
  match columns index:
    case Nil{} _: A.zero_le(limit)
    case Con{+head, +tail} 0n:
      Equality.and_left(height_fits(head, limit), all_low(tail, limit), within)
    case Con{+head, +tail} 1n+i: all_low_at(tail, i, limit,
      Equality.and_right(height_fits(head, limit), all_low(tail, limit), within))

def low_after_first_at(+columns: +List<U32>, +remaining: Nat, +index: Nat, +limit: Nat,
  within: {low_after_first(columns, remaining, limit) == True{} : Bool},
  ordinary: {Nat.is_eq(index, remaining) == False{} : Bool}) ->
  {height_fits(column_at(columns, index), limit) == True{} : Bool}:
  match columns remaining index:
    case Nil{} _ _: A.zero_le(limit)
    case Con{head, tail} 0n 0n:
      Empty.absurd({height_fits(head, limit) == True{} : Bool},
        A.false_true(Equal.sym(Bool, True{}, False{}, ordinary)))
    case Con{head, tail} 0n 1n+i: all_low_at(tail, i, limit, within)
    case Con{+head, +tail} 1n+n 0n:
      Equality.and_left(height_fits(head, limit), low_after_first(tail, n, limit), within)
    case Con{+head, +tail} 1n+n 1n+i:
      low_after_first_at(tail, n, i, limit,
        Equality.and_right(height_fits(head, limit), low_after_first(tail, n, limit), within), ordinary)

def ordinary_low_at(+columns: +List<U32>, +left: Nat, +spacer_tail: Nat, +index: Nat, +limit: Nat,
  within: {ordinary_low(columns, left, spacer_tail, limit) == True{} : Bool},
  apart_left: {Nat.is_eq(index, left) == False{} : Bool},
  apart_right: {Nat.is_eq(index, right_index(left, spacer_tail)) == False{} : Bool}) ->
  {height_fits(column_at(columns, index), limit) == True{} : Bool}:
  match columns left index:
    case Nil{} _ _: A.zero_le(limit)
    case Con{head, tail} 0n 0n:
      Empty.absurd({height_fits(head, limit) == True{} : Bool},
        A.false_true(Equal.sym(Bool, True{}, False{}, apart_left)))
    case Con{head, tail} 0n 1n+i:
      low_after_first_at(tail, 1n+spacer_tail, i, limit, within, apart_right)
    case Con{+head, +tail} 1n+n 0n:
      Equality.and_left(height_fits(head, limit), ordinary_low(tail, n, spacer_tail, limit), within)
    case Con{+head, +tail} 1n+n 1n+i:
      ordinary_low_at(tail, n, spacer_tail, i, limit,
        Equality.and_right(height_fits(head, limit), ordinary_low(tail, n, spacer_tail, limit), within),
        apart_left, apart_right)

def board_ordinary_low_at(+board: G.Board, +left: Nat, +spacer_tail: Nat, +index: Nat, +limit: Nat,
  within: {ordinary_low(C.columns(board), left, spacer_tail, limit) == True{} : Bool},
  apart_left: {Nat.is_eq(index, left) == False{} : Bool},
  apart_right: {Nat.is_eq(index, right_index(left, spacer_tail)) == False{} : Bool}) ->
  {height_fits(Columns.at(board, index), limit) == True{} : Bool}:
  %board_at(board, index) : {height_fits(_, limit) == True{} : Bool}
  ordinary_low_at(C.columns(board), left, spacer_tail, index, limit, within, apart_left, apart_right)

def low_misses_row(+columns: +List<U32>, +row: Nat,
  +within: {all_low(columns, row) == True{} : Bool}) -> Coverage.NoRowCells(columns, row):
  match columns:
    case Nil{}: Unit{}
    case Con{+head, +tail}:
      +h = height_fits(head, row)
      +t = all_low(tail, row)
      (Support.column_bit_false(head, row, Equality.and_left(h, t, within)),
        low_misses_row(tail, row, Equality.and_right(h, t, within)))

def only_second_can_cover_after_first(+columns: +List<U32>, +remaining: Nat, +row: Nat,
  +within: {low_after_first(columns, remaining, row) == True{} : Bool}) ->
  MissingExcept(columns, remaining, row):
  match columns remaining:
    case Nil{} _: Unit{}
    case Con{head, tail} 0n: low_misses_row(tail, row, within)
    case Con{+head, +tail} 1n+n:
      +h = height_fits(head, row)
      +t = low_after_first(tail, n, row)
      (Support.column_bit_false(head, row, Equality.and_left(h, t, within)),
        only_second_can_cover_after_first(tail, n, row, Equality.and_right(h, t, within)))

def only_second_can_cover(+columns: +List<U32>, +left: Nat, +spacer_tail: Nat, +row: Nat,
  +within: {ordinary_low(columns, left, spacer_tail, row) == True{} : Bool},
  left_gap: {C.cell(column_at(columns, left), row) == False{} : Bool}) ->
  MissingExcept(columns, right_index(left, spacer_tail), row):
  match columns left:
    case Nil{} _: Unit{}
    case Con{head, tail} 0n: (left_gap, only_second_can_cover_after_first(tail, 1n+spacer_tail, row, within))
    case Con{+head, +tail} 1n+n:
      +h = height_fits(head, row)
      +t = ordinary_low(tail, n, spacer_tail, row)
      (Support.column_bit_false(head, row, Equality.and_left(h, t, within)),
        only_second_can_cover(tail, n, spacer_tail, row, Equality.and_right(h, t, within), left_gap))

def second_gap_clears_suffix(+columns: +List<U32>, +remaining: Nat, +row: Nat,
  +within: {low_after_first(columns, remaining, row) == True{} : Bool},
  gap: {C.cell(column_at(columns, remaining), row) == False{} : Bool}) ->
  Coverage.NoRowCells(columns, row):
  match columns remaining:
    case Nil{} _: Unit{}
    case Con{head, tail} 0n: (gap, low_misses_row(tail, row, within))
    case Con{+head, +tail} 1n+n:
      +h = height_fits(head, row)
      +t = low_after_first(tail, n, row)
      (Support.column_bit_false(head, row, Equality.and_left(h, t, within)),
        second_gap_clears_suffix(tail, n, row, Equality.and_right(h, t, within), gap))

def only_first_can_cover(+columns: +List<U32>, +left: Nat, +spacer_tail: Nat, +row: Nat,
  +within: {ordinary_low(columns, left, spacer_tail, row) == True{} : Bool},
  right_gap: {C.cell(column_at(columns, right_index(left, spacer_tail)), row) == False{} : Bool}) ->
  MissingExcept(columns, left, row):
  match columns left:
    case Nil{} _: Unit{}
    case Con{head, tail} 0n:
      second_gap_clears_suffix(tail, 1n+spacer_tail, row, within, right_gap)
    case Con{+head, +tail} 1n+n:
      +h = height_fits(head, row)
      +t = ordinary_low(tail, n, spacer_tail, row)
      (Support.column_bit_false(head, row, Equality.and_left(h, t, within)),
        only_first_can_cover(tail, n, spacer_tail, row, Equality.and_right(h, t, within), right_gap))

def row_at(+bits: +List<Bool>, index: Nat) -> Bool:
  match bits index:
    case Nil{} _: False{}
    case Con{head, tail} 0n: head
    case Con{head, tail} 1n+i: row_at(tail, i)

def row_lists_at(+columns: +List<U32>, +row: Nat, +index: Nat) ->
  {row_at(C.row_bits(columns, row), index) == C.cell(column_at(columns, index), row) : Bool}:
  match columns index:
    case Nil{} _: Equal.sym(Bool, C.cell(0, row), False{}, RowRunLists.cell_zero(row))
    case Con{head, tail} 0n: {==}
    case Con{head, tail} 1n+i: row_lists_at(tail, row, i)

def board_row_at(+board: G.Board, +row: Nat, +index: Nat) ->
  {row_at(C.row_observation(board, row), index) == C.cell(Columns.at(board, index), row) : Bool}:
  +columns = C.columns(board)
  Equal.trans(Bool, row_at(C.row_observation(board, row), index), C.cell(column_at(columns, index), row),
    C.cell(Columns.at(board, index), row), row_lists_at(columns, row, index),
    Equal.cong(U32, Bool, bits => C.cell(bits, row), column_at(columns, index), Columns.at(board, index),
      board_at(board, index)))

def any_bit_rejects_all_false(+bits: +List<Bool>, +index: Nat,
  present: {row_at(bits, index) == True{} : Bool}) -> {C.row_all_false(bits) == False{} : Bool}:
  match bits index:
    case Nil{} _: Empty.absurd({True{} == False{} : Bool}, A.false_true(present))
    case Con{True{}, tail} _: {==}
    case Con{False{}, tail} 0n: Empty.absurd({C.row_all_false(tail) == False{} : Bool}, A.false_true(present))
    case Con{False{}, tail} 1n+i: any_bit_rejects_all_false(tail, i, present)

def zero_then_set_rejects_suffix(+bits: +List<Bool>, +tail_index: Nat,
  missing: {row_at(bits, 0n) == False{} : Bool}, present: {row_at(bits, 1n+tail_index) == True{} : Bool}) ->
  {C.row_run_suffix(bits) == False{} : Bool}:
  match bits:
    case Nil{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(present))
    case Con{False{}, tail}: any_bit_rejects_all_false(tail, tail_index, present)
    case Con{True{}, tail}: Empty.absurd({C.row_run_suffix(tail) == False{} : Bool},
      A.false_true(Equal.sym(Bool, True{}, False{}, missing)))

def GapProof(+bits: +List<Bool>) -> Type:
  {C.row_at_most_one_run(bits) == False{} : Bool} & {C.row_run_suffix(bits) == False{} : Bool}

def prepend_gap(head: Bool, +tail: +List<Bool>, tail_gap: GapProof(tail),
  tail_present: {C.row_all_false(tail) == False{} : Bool}) -> GapProof(Con{head, tail}):
  match head:
    case False{}:
      (row, _) = tail_gap
      (row, tail_present)
    case True{}:
      (_, +suffix) = tail_gap
      (suffix, suffix)

def separated_caps_gap(+bits: +List<Bool>, +left: Nat, +spacer_tail: Nat,
  left_top: {row_at(bits, left) == True{} : Bool},
  spacer: {row_at(bits, 1n+left) == False{} : Bool},
  +right_top: {row_at(bits, right_index(left, spacer_tail)) == True{} : Bool}) ->
  GapProof(bits):
  match bits left:
    case Nil{} _: Empty.absurd(GapProof([]), A.false_true(left_top))
    case Con{False{}, tail} 0n: Empty.absurd(GapProof(Con{False{}, tail}), A.false_true(left_top))
    case Con{True{}, tail} 0n:
      +bad = zero_then_set_rejects_suffix(tail, spacer_tail, spacer, right_top)
      (bad, bad)
    case Con{head, +tail} 1n+n:
      prepend_gap(head, tail, separated_caps_gap(tail, n, spacer_tail, left_top, spacer, right_top),
        any_bit_rejects_all_false(tail, right_index(n, spacer_tail), right_top))

def seen_at(+board: G.Board, +index: Nat, +row: Nat,
  present: {C.cell(Columns.at(board, index), row) == True{} : Bool}) ->
  {row_at(C.row_observation(board, row), index) == True{} : Bool}:
  Equal.trans(Bool, row_at(C.row_observation(board, row), index), C.cell(Columns.at(board, index), row),
    True{}, board_row_at(board, row, index), present)

def board_separated_caps_gap(+board: G.Board, +left: Nat, +spacer_tail: Nat,
  left_top: {C.cell(Columns.at(board, left), 19n) == True{} : Bool},
  spacer: {C.cell(Columns.at(board, 1n+left), 19n) == False{} : Bool},
  right_top: {C.cell(Columns.at(board, right_index(left, spacer_tail)), 19n) == True{} : Bool}) ->
  {C.row_at_most_one_run(C.row_observation(board, 19n)) == False{} : Bool}:
  +bits = C.row_observation(board, 19n)
  +missing = Equal.trans(Bool, row_at(bits, 1n+left), C.cell(Columns.at(board, 1n+left), 19n),
    False{}, board_row_at(board, 19n, 1n+left), spacer)
  Pair.fst({C.row_at_most_one_run(bits) == False{} : Bool}, {C.row_run_suffix(bits) == False{} : Bool},
    separated_caps_gap(bits, left, spacer_tail, seen_at(board, left, 19n, left_top), missing,
      seen_at(board, right_index(left, spacer_tail), 19n, right_top)))
