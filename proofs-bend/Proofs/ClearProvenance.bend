import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as R
import ./Arithmetic.bend as A
import ./Budget.bend as Budget
import ./Count.bend as Count
import ./FilterIndex.bend as FilterIndex
import ./FullClear.bend as FullClear
import ./GeometryBridge.bend as GeometryBridge
import ./Height.bend as Height
import ./Limits.bend as Limits
import ./PotentialCount.bend as PotentialCount
import ./Predecessor.bend as Predecessor
import ./Support.bend as Support
import ../Tetris/Occupancy.bend as Occupancy

def filter_columns(columns: +List<U32>, +mask: U32) -> +List<U32>:
  match columns:
    case Nil{}: Nil{}
    case Con{head, tail}: Con{C.filter_column(head, mask), filter_columns(tail, mask)}

def filter_cell(+column: U32, +mask: U32, +source: Nat,
  within: {Nat.is_lt(source, 32n) == True{} : Bool},
  retained: {C.cell(mask, source) == False{} : Bool},
  below: {C.column_count(mask) == C.column_count(U32.and(mask, U32{C.low_mask(32n, source)})) : Nat},
  index: {Nat.sub(source, C.column_count(mask)) == 19n : Nat}) ->
  {C.cell(C.filter_column(column, mask), 19n) == C.cell(column, source) : Bool}:
  match column mask:
    case U32{word} U32{rows}:
      +at_compacted = FilterIndex.exact(32n, word, rows, source, within, retained, below)
      +move_index = Equal.cong(Nat, Bool,
        value => C.bit(32n, C.filter(32n, word, rows), value),
        Nat.sub(source, C.column_count(U32{rows})), 19n, index)
      Equal.trans(Bool,
        C.bit(32n, C.filter(32n, word, rows), 19n),
        C.bit(32n, C.filter(32n, word, rows), Nat.sub(source, C.column_count(U32{rows}))),
        C.bit(32n, word, source),
        Equal.sym(Bool,
          C.bit(32n, C.filter(32n, word, rows), Nat.sub(source, C.column_count(U32{rows}))),
          C.bit(32n, C.filter(32n, word, rows), 19n), move_index),
        at_compacted)

def filter_row(+columns: +List<U32>, +mask: U32, +source: Nat,
  +within: {Nat.is_lt(source, 32n) == True{} : Bool},
  +retained: {C.cell(mask, source) == False{} : Bool},
  +below: {C.column_count(mask) == C.column_count(U32.and(mask, U32{C.low_mask(32n, source)})) : Nat},
  +index: {Nat.sub(source, C.column_count(mask)) == 19n : Nat}) ->
  {C.row_bits(filter_columns(columns, mask), 19n) == C.row_bits(columns, source) : +List<Bool>}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      +head_eq = filter_cell(head, mask, source, within, retained, below, index)
      +tail_eq = filter_row(tail, mask, source, within, retained, below, index)
      +head_step = Equal.cong(Bool, +List<Bool>, value => Con{value, C.row_bits(filter_columns(tail, mask), 19n)},
        C.cell(C.filter_column(head, mask), 19n), C.cell(head, source), head_eq)
      +tail_step = Equal.cong(+List<Bool>, +List<Bool>, value => Con{C.cell(head, source), value},
        C.row_bits(filter_columns(tail, mask), 19n), C.row_bits(tail, source), tail_eq)
      Equal.trans(+List<Bool>,
        Con{C.cell(C.filter_column(head, mask), 19n), C.row_bits(filter_columns(tail, mask), 19n)},
        Con{C.cell(head, source), C.row_bits(filter_columns(tail, mask), 19n)},
        Con{C.cell(head, source), C.row_bits(tail, source)}, head_step, tail_step)

def filter_board_row(+board: G.Board, +mask: U32, +source: Nat,
  within: {Nat.is_lt(source, 32n) == True{} : Bool},
  retained: {C.cell(mask, source) == False{} : Bool},
  below: {C.column_count(mask) == C.column_count(U32.and(mask, U32{C.low_mask(32n, source)})) : Nat},
  index: {Nat.sub(source, C.column_count(mask)) == 19n : Nat}) ->
  {C.row_observation(C.filter_board(board, mask), 19n) == C.row_observation(board, source) : +List<Bool>}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      filter_row([a, b, c, d, e, f, g, h, i, j], mask, source, within, retained, below, index)

# A row-count mask supported below source has exactly its source-prefix count.
def mask_prefix_count(+mask: U32, +source: Nat,
  bound: {Nat.is_le(G.height(mask), source) == True{} : Bool}) ->
  {C.column_count(mask) == C.column_count(U32.and(mask, U32{C.low_mask(32n, source)})) : Nat}:
  match mask:
    case U32{word}:
      +height_bound = A.le_left(G.height(U32{word}), C.column_height(U32{word}), source,
        Height.exact(U32{word}), bound)
      +low = C.low_mask(32n, source)
      +high = Word.and(32n, word, Word.not(32n, low))
      +support = Support.word(32n, word, source, height_bound)
      +high_zero = Equal.trans(Nat, C.count(32n, high), C.count(32n, Word.zero(32n)), 0n,
        Equal.cong(Word(32n), Nat, value => C.count(32n, value), high, Word.zero(32n), support),
        FilterIndex.count_zero(32n))
      +low_count = C.count(32n, Word.and(32n, word, low))
      +high_count = C.count(32n, high)
      +split = Count.partition(32n, word, low)
      +zeroed_split = Equal.trans(Nat,
        Nat.add(low_count, 0n), Nat.add(low_count, high_count), C.count(32n, word),
        Equal.cong(Nat, Nat, value => Nat.add(low_count, value), 0n, high_count,
          Equal.sym(Nat, high_count, 0n, high_zero)),
        split)
      Equal.trans(Nat, C.count(32n, word), Nat.add(low_count, 0n), low_count,
        Equal.sym(Nat, Nat.add(low_count, 0n), C.count(32n, word), zeroed_split),
        A.add_zero(low_count))

def above_zero(+mask: U32,
  shifted: {U32.shrn(mask, 20n) == 0 : U32}) -> {R.above(mask) == False{} : Bool}:
  Equal.trans(Bool, R.above(mask), U32.is_ne(0, 0), False{},
    Equal.cong(U32, Bool, value => U32.is_ne(value, 0), U32.shrn(mask, 20n), 0, shifted), {==})

def complete_row_source(+original: G.Board, +source: Nat, cleared: G.Board & Nat,
  complete: FullClear.Complete(original, G.full_rows(original), 0n, cleared),
  filter_source: {C.row_observation(C.filter_board(original, G.full_rows(original)), 19n) == C.row_observation(original, source) : +List<Bool>}) ->
  {C.row_observation(Occupancy.result(cleared), 19n) == C.row_observation(original, source) : +List<Bool>}:
  match cleared:
    case (+board, +count):
      match complete:
        case (no_full, board_eq, count_eq, cells_eq):
          +board_source = Equal.cong(G.Board, +List<Bool>, value => C.row_observation(value, 19n),
            board, C.filter_board(original, G.full_rows(original)), board_eq)
          Equal.trans(+List<Bool>, C.row_observation(board, 19n),
            C.row_observation(C.filter_board(original, G.full_rows(original)), 19n), C.row_observation(original, source),
            board_source, filter_source)

def placement_row_source(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  live: {G.is_lost(board) == False{} : Bool},
  +normalized: {G.full_rows(board) == 0 : U32},
  positive: {Nat.is_le(1n, C.column_count(G.full_rows(G.merge(board, G.shape(piece, rotation), column)))) == True{} : Bool}) ->
  {C.row_observation(Occupancy.result(G.clear(4n,
      G.full_rows(G.merge(board, G.shape(piece, rotation), column)),
      G.merge(board, G.shape(piece, rotation), column), 0n,
      U32.is_zero(G.full_rows(G.merge(board, G.shape(piece, rotation), column))))), 19n) ==
    C.row_observation(G.merge(board, G.shape(piece, rotation), column),
      Nat.add(19n, C.column_count(G.full_rows(G.merge(board, G.shape(piece, rotation), column))))) : +List<Bool>}:
  +shape = G.shape(piece, rotation)
  +merged = G.merge(board, shape, column)
  +mask = G.full_rows(merged)
  +k = C.column_count(mask)
  +source = Nat.add(19n, k)
  +bound = Budget.bound(board, shape, column, normalized)
  +source_low = PotentialCount.add_left(19n, 1n, k, positive)
  +source_within = Predecessor.le_lt(k, 12n,
    A.le_trans(k, 4n, 12n, bound, {==}))
  +source_index = A.subtract_added(19n, k)
  +shifted = GeometryBridge.merge_high_rows_zero(board, shape, column, live)
  +height_at_source = A.le_trans(G.height(mask), 20n, source,
    Limits.from_above(mask, above_zero(mask, shifted)), source_low)
  +retained = Support.column_bit_false(mask, source, height_at_source)
  +below = mask_prefix_count(mask, source, height_at_source)
  +filter_source = filter_board_row(merged, mask, source,
    source_within, retained, below, source_index)
  complete_row_source(merged, source,
    G.clear(4n, mask, merged, 0n, U32.is_zero(mask)),
    Budget.clear_exact(board, shape, column, normalized), filter_source)
