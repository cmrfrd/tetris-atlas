import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ./Support.bend as Support
import ./RowRunLists.bend as RowRunLists

def LowColumns(+columns: +List<U32>, +row: Nat) -> Type:
  match columns:
    case Nil{}: Unit
    case Con{head, tail}:
      {Nat.is_le(G.height(head), row) == True{} : Bool} & LowColumns(tail, row)

def low_columns_row_zero(+columns: +List<U32>, +row: Nat,
  low: LowColumns(columns, row)) ->
  {C.row_bits(columns, row) == C.bool_zeros(List.length(&2, U32, columns)) : +List<Bool>}:
  match columns low:
    case Nil{} Unit{}: {==}
    case Con{head, tail} Tuple{head_low, tail_low}:
      +head_false = Support.column_bit_false(head, row, head_low)
      +tail_zero = low_columns_row_zero(tail, row, tail_low)
      +head_step = Equal.cong(Bool, +List<Bool>, bit => Con{bit, C.row_bits(tail, row)},
        C.cell(head, row), False{}, head_false)
      +tail_step = Equal.cong(+List<Bool>, +List<Bool>, bits => Con{False{}, bits},
        C.row_bits(tail, row), C.bool_zeros(List.length(&2, U32, tail)), tail_zero)
      +head_and_tail = Equal.trans(+List<Bool>,
        C.row_bits(Con{head, tail}, row),
        Con{False{}, C.row_bits(tail, row)},
        Con{False{}, C.bool_zeros(List.length(&2, U32, tail))},
        head_step, tail_step)
      Equal.trans(+List<Bool>,
        C.row_bits(Con{head, tail}, row),
        Con{False{}, C.bool_zeros(List.length(&2, U32, tail))},
        C.bool_zeros(List.length(&2, U32, Con{head, tail})),
        head_and_tail, {==})

def low_prefix_observation(+columns: +List<U32>, +tail: +List<U32>, +row: Nat,
  low: LowColumns(columns, row)) ->
  {C.row_bits(List.append(&2, U32, columns, tail), row) ==
    C.row_zero_prefix(List.length(&2, U32, columns), C.row_bits(tail, row)) : +List<Bool>}:
  +append_rows = RowRunLists.row_bits_append(columns, tail, row)
  +zero = low_columns_row_zero(columns, row, low)
  +zero_mapped = Equal.cong(+List<Bool>, +List<Bool>, prefix =>
      C.bool_append(prefix, C.row_bits(tail, row)),
    C.row_bits(columns, row), C.bool_zeros(List.length(&2, U32, columns)), zero)
  Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, columns, tail), row),
    C.bool_append(C.row_bits(columns, row), C.row_bits(tail, row)),
    C.row_zero_prefix(List.length(&2, U32, columns), C.row_bits(tail, row)),
    append_rows, zero_mapped)

def two_caps_row_bits(+before: +List<U32>, +left: U32, +middle: +List<U32>,
  +right: U32, +after: +List<U32>, +row: Nat,
  before_low: LowColumns(before, row), middle_low: LowColumns(middle, row),
  after_low: LowColumns(after, row),
  left_top: {C.cell(left, row) == True{} : Bool},
  right_top: {C.cell(right, row) == True{} : Bool}) ->
  {C.row_bits(List.append(&2, U32, before,
    Con{left, List.append(&2, U32, middle, Con{right, after})}), row) ==
    C.row_zero_prefix(List.length(&2, U32, before),
      Con{True{}, C.row_zero_prefix(List.length(&2, U32, middle),
        Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}) : +List<Bool>}:
  +after_zero = low_columns_row_zero(after, row, after_low)
  +right_top = Equal.cong(Bool, +List<Bool>, bit => Con{bit, C.row_bits(after, row)},
    C.cell(right, row), True{}, right_top)
  +right_zero = Equal.cong(+List<Bool>, +List<Bool>, tail => Con{True{}, tail},
    C.row_bits(after, row), C.bool_zeros(List.length(&2, U32, after)), after_zero)
  +right_row = Equal.trans(+List<Bool>,
    C.row_bits(Con{right, after}, row),
    Con{True{}, C.row_bits(after, row)},
    Con{True{}, C.bool_zeros(List.length(&2, U32, after))},
    right_top, right_zero)
  +middle_observation = low_prefix_observation(middle, Con{right, after}, row, middle_low)
  +middle_tail = Equal.cong(+List<Bool>, +List<Bool>, bits =>
      C.row_zero_prefix(List.length(&2, U32, middle), bits),
    C.row_bits(Con{right, after}, row),
    Con{True{}, C.bool_zeros(List.length(&2, U32, after))}, right_row)
  +middle_row = Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, middle, Con{right, after}), row),
    C.row_zero_prefix(List.length(&2, U32, middle), C.row_bits(Con{right, after}, row)),
    C.row_zero_prefix(List.length(&2, U32, middle),
      Con{True{}, C.bool_zeros(List.length(&2, U32, after))}),
    middle_observation, middle_tail)
  +left_top = Equal.cong(Bool, +List<Bool>, bit =>
      Con{bit, C.row_bits(List.append(&2, U32, middle, Con{right, after}), row)},
    C.cell(left, row), True{}, left_top)
  +left_row = Equal.trans(+List<Bool>,
    C.row_bits(Con{left, List.append(&2, U32, middle, Con{right, after})}, row),
    Con{True{}, C.row_bits(List.append(&2, U32, middle, Con{right, after}), row)},
    Con{True{}, C.row_zero_prefix(List.length(&2, U32, middle),
      Con{True{}, C.bool_zeros(List.length(&2, U32, after))})},
    left_top, Equal.cong(+List<Bool>, +List<Bool>, bits => Con{True{}, bits},
      C.row_bits(List.append(&2, U32, middle, Con{right, after}), row),
      C.row_zero_prefix(List.length(&2, U32, middle),
        Con{True{}, C.bool_zeros(List.length(&2, U32, after))}), middle_row))
  +before_observation = low_prefix_observation(before,
    Con{left, List.append(&2, U32, middle, Con{right, after})}, row, before_low)
  +tail_observation = Equal.cong(+List<Bool>, +List<Bool>, bits =>
      C.row_zero_prefix(List.length(&2, U32, before), bits),
    C.row_bits(Con{left, List.append(&2, U32, middle, Con{right, after})}, row),
    Con{True{}, C.row_zero_prefix(List.length(&2, U32, middle),
      Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}, left_row)
  Equal.trans(+List<Bool>,
    C.row_bits(List.append(&2, U32, before,
      Con{left, List.append(&2, U32, middle, Con{right, after})}), row),
    C.row_zero_prefix(List.length(&2, U32, before),
      C.row_bits(Con{left, List.append(&2, U32, middle, Con{right, after})}, row)),
    C.row_zero_prefix(List.length(&2, U32, before),
      Con{True{}, C.row_zero_prefix(List.length(&2, U32, middle),
        Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}),
    before_observation, tail_observation)

def two_caps_row_19_shape(+board: G.Board, +before: +List<U32>, +left: U32,
  +between_head: U32, +between_tail: +List<U32>, +right: U32, +after: +List<U32>,
  columns_exact: {C.columns(board) == List.append(&2, U32, before,
    Con{left, List.append(&2, U32, Con{between_head, between_tail}, Con{right, after})}) : +List<U32>},
  before_low: LowColumns(before, 19n),
  middle_low: LowColumns(Con{between_head, between_tail}, 19n),
  after_low: LowColumns(after, 19n),
  left_top: {C.cell(left, 19n) == True{} : Bool},
  right_top: {C.cell(right, 19n) == True{} : Bool}) ->
  {C.row_observation(board, 19n) == C.row_zero_prefix(List.length(&2, U32, before),
    Con{True{}, C.row_zero_prefix(1n+List.length(&2, U32, between_tail),
      Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}) : +List<Bool>}:
  +row_bits = two_caps_row_bits(before, left, Con{between_head, between_tail}, right, after, 19n,
    before_low, middle_low, after_low, left_top, right_top)
  +board_row = Equal.cong(+List<U32>, +List<Bool>, columns => C.row_bits(columns, 19n),
    C.columns(board), List.append(&2, U32, before,
      Con{left, List.append(&2, U32, Con{between_head, between_tail}, Con{right, after})}), columns_exact)
  Equal.trans(+List<Bool>,
    C.row_observation(board, 19n),
    C.row_bits(List.append(&2, U32, before,
      Con{left, List.append(&2, U32, Con{between_head, between_tail}, Con{right, after})}), 19n),
    C.row_zero_prefix(List.length(&2, U32, before),
      Con{True{}, C.row_zero_prefix(1n+List.length(&2, U32, between_tail),
        Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}),
    board_row, Equal.trans(+List<Bool>,
      C.row_bits(List.append(&2, U32, before,
        Con{left, List.append(&2, U32, Con{between_head, between_tail}, Con{right, after})}), 19n),
      C.row_zero_prefix(List.length(&2, U32, before),
        Con{True{}, C.row_zero_prefix(List.length(&2, U32, Con{between_head, between_tail}),
          Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}),
      C.row_zero_prefix(List.length(&2, U32, before),
        Con{True{}, C.row_zero_prefix(1n+List.length(&2, U32, between_tail),
          Con{True{}, C.bool_zeros(List.length(&2, U32, after))})}),
      row_bits, {==}))
