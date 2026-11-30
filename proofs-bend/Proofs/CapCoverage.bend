import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Occupancy.bend as O
import ../Tetris/Solid.bend as S
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./Occupancy.bend as Occupancy
import ./RowSupport.bend as RowSupport

def zero_misses(+n: Nat, +word: Word(n), +row: Nat,
  zero: {S.zero_bits(n, word) == True{} : Bool}) -> {C.bit(n, word, row) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k:
      match word row:
        case WCon{False{}, tail} 0n: {==}
        case WCon{False{}, tail} 1n+r: zero_misses(k, tail, r, zero)
        case WCon{True{}, tail} r:
          Empty.absurd({C.bit(1n+k, WCon{True{}, tail}, r) == False{} : Bool}, A.false_true(zero))

def prefix_lower(+n: Nat, +word: Word(n), +lower: Nat, +upper: Nat,
  prefix: {S.prefix_bits(n, word) == True{} : Bool},
  ordered: {Nat.is_le(lower, upper) == True{} : Bool},
  occupied: {C.bit(n, word, upper) == True{} : Bool}) -> {C.bit(n, word, lower) == True{} : Bool}:
  match n:
    case 0n: occupied
    case 1n+k:
      match word lower upper:
        case WCon{True{}, tail} 0n _: {==}
        case WCon{True{}, tail} 1n+r 0n:
          Empty.absurd({C.bit(k, tail, r) == True{} : Bool}, A.false_true(ordered))
        case WCon{True{}, tail} 1n+r 1n+s:
          prefix_lower(k, tail, r, s, prefix, ordered, occupied)
        case WCon{False{}, tail} r s:
          +missing = zero_misses(1n+k, WCon{False{}, tail}, s, prefix)
          Empty.absurd({C.bit(1n+k, WCon{False{}, tail}, r) == True{} : Bool},
            A.false_true(Equal.trans(Bool, False{}, C.bit(1n+k, WCon{False{}, tail}, s), True{},
              Equal.sym(Bool, C.bit(1n+k, WCon{False{}, tail}, s), False{}, missing), occupied)))

def packed_lower_word(+word: U32, +lower: Nat, +upper: Nat,
  prefix: {S.column_prefix(word) == True{} : Bool},
  ordered: {Nat.is_le(lower, upper) == True{} : Bool},
  occupied: {C.cell(word, upper) == True{} : Bool}) -> {C.cell(word, lower) == True{} : Bool}:
  match word:
    case U32{raw}: prefix_lower(32n, raw, lower, upper, prefix, ordered, occupied)

def folded_board_row(+board: G.Board, +row: Nat) ->
  {C.cell(O.rows(board), row) == Occupancy.at_fold(C.columns(board), row, False{}) : Bool}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      Occupancy.exact(G.Board{a, b, c, d, e, f, g, h, i, j}, row)

def fold_seen(+columns: +List<U32>, +row: Nat) ->
  {Occupancy.at_fold(columns, row, True{}) == True{} : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{_, tail}: fold_seen(tail, row)

def fold_anywhere(+before: +List<U32>, +marked: U32, +after: +List<U32>, +row: Nat, +acc: Bool,
  occupied: {C.cell(marked, row) == True{} : Bool}) ->
  {Occupancy.at_fold(List.append(&2, U32, before, Con{marked, after}), row, acc) == True{} : Bool}:
  match before:
    case Nil{}:
      +new = Bool.or(acc, C.cell(marked, row))
      +seen = Equal.trans(Bool, new, Bool.or(acc, True{}), True{},
        Equal.cong(Bool, Bool, value => Bool.or(acc, value), C.cell(marked, row), True{}, occupied),
        Bits.or_true(acc))
      %Equal.sym(Bool, new, True{}, seen) :
        {Occupancy.at_fold(after, row, _) == True{} : Bool}
      fold_seen(after, row)
    case Con{head, tail}: fold_anywhere(tail, marked, after, row, Bool.or(acc, C.cell(head, row)), occupied)

def occupied_row_from_marked_column(+board: G.Board, +before: +List<U32>, +marked: U32,
  +after: +List<U32>, +row: Nat,
  layout: {C.columns(board) == List.append(&2, U32, before, Con{marked, after}) : +List<U32>},
  occupied: {C.cell(marked, row) == True{} : Bool}) ->
  {C.cell(O.rows(board), row) == True{} : Bool}:
  +columns = C.columns(board)
  +placed = List.append(&2, U32, before, Con{marked, after})
  Equal.trans(Bool, C.cell(O.rows(board), row), Occupancy.at_fold(columns, row, False{}), True{},
    folded_board_row(board, row),
    Equal.trans(Bool, Occupancy.at_fold(columns, row, False{}),
      Occupancy.at_fold(placed, row, False{}), True{},
      Equal.cong(+List<U32>, Bool, cols => Occupancy.at_fold(cols, row, False{}),
        columns, placed, layout),
      fold_anywhere(before, marked, after, row, False{}, occupied)))

def NoRowCells(+columns: +List<U32>, +row: Nat) -> Type:
  match columns:
    case Nil{}: Unit
    case Con{head, tail}: {C.cell(head, row) == False{} : Bool} & NoRowCells(tail, row)

def fold_empty_prefix(+before: +List<U32>, +after: +List<U32>, +row: Nat, +acc: Bool,
  empty: NoRowCells(before, row)) ->
  {Occupancy.at_fold(List.append(&2, U32, before, after), row, acc) ==
    Occupancy.at_fold(after, row, acc) : Bool}:
  match before empty:
    case Nil{} Unit{}: {==}
    case Con{+head, +tail} Tuple{none, rest}:
      +bit = C.cell(head, row)
      +next = Bool.or(acc, bit)
      +reduced = Equal.trans(Bool, next, Bool.or(acc, False{}), acc,
        Equal.cong(Bool, Bool, value => Bool.or(acc, value), bit, False{}, none), RowSupport.or_false(acc))
      +suffix = List.append(&2, U32, tail, after)
      Equal.trans(Bool, Occupancy.at_fold(suffix, row, next), Occupancy.at_fold(suffix, row, acc),
        Occupancy.at_fold(after, row, acc), Equal.cong(Bool, Bool, value => Occupancy.at_fold(suffix, row, value),
          next, acc, reduced), fold_empty_prefix(tail, after, row, acc, rest))

def append_empty(+columns: +List<U32>) ->
  {List.append(&2, U32, columns, []) == columns : +List<U32>}:
  match columns:
    case Nil{}: {==}
    case Con{+head, +tail}:
      Equal.cong(+List<U32>, +List<U32>, rest => Con{head, rest}, List.append(&2, U32, tail, []),
        tail, append_empty(tail))

def fold_empty(+columns: +List<U32>, +row: Nat, +acc: Bool, empty: NoRowCells(columns, row)) ->
  {Occupancy.at_fold(columns, row, acc) == acc : Bool}:
  %append_empty(columns) : {Occupancy.at_fold(_, row, acc) == acc : Bool}
  fold_empty_prefix(columns, [], row, acc, empty)

def fold_only_marked(+before: +List<U32>, +marked: U32, +after: +List<U32>, +row: Nat,
  prefix: NoRowCells(before, row), suffix: NoRowCells(after, row)) ->
  {Occupancy.at_fold(List.append(&2, U32, before, Con{marked, after}), row, False{}) ==
    C.cell(marked, row) : Bool}:
  Equal.trans(Bool,
    Occupancy.at_fold(List.append(&2, U32, before, Con{marked, after}), row, False{}),
    Occupancy.at_fold(Con{marked, after}, row, False{}), C.cell(marked, row),
    fold_empty_prefix(before, Con{marked, after}, row, False{}, prefix),
    fold_empty(after, row, C.cell(marked, row), suffix))

def packed_row_forces_only_column(+board: G.Board, +before: +List<U32>, +marked: U32,
  +after: +List<U32>, +row: Nat, +upper: Nat,
  layout: {C.columns(board) == List.append(&2, U32, before, Con{marked, after}) : +List<U32>},
  packed: {O.packed(board) == True{} : Bool},
  ordered: {Nat.is_le(row, upper) == True{} : Bool},
  occupied: {C.cell(O.rows(board), upper) == True{} : Bool},
  prefix: NoRowCells(before, row), suffix: NoRowCells(after, row)) ->
  {C.cell(marked, row) == True{} : Bool}:
  +columns = C.columns(board)
  +placed = List.append(&2, U32, before, Con{marked, after})
  +observed = C.cell(O.rows(board), row)
  +reads_layout = Equal.cong(+List<U32>, Bool, cols => Occupancy.at_fold(cols, row, False{}),
    columns, placed, layout)
  +reads_marked = Equal.trans(Bool, observed, Occupancy.at_fold(placed, row, False{}), C.cell(marked, row),
    Equal.trans(Bool, observed, Occupancy.at_fold(columns, row, False{}),
      Occupancy.at_fold(placed, row, False{}), folded_board_row(board, row), reads_layout),
    fold_only_marked(before, marked, after, row, prefix, suffix))
  Equal.trans(Bool, C.cell(marked, row), observed, True{},
    Equal.sym(Bool, observed, C.cell(marked, row), reads_marked),
    packed_lower_word(O.rows(board), row, upper, packed, ordered, occupied))
