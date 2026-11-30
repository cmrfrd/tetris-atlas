import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as R
import ./Algebra.bend as Algebra
import ./Bits.bend as Bits
import ./FullClear.bend as FullClear
import ./Limits.bend as Limits
import ./Parity.bend as Parity
import ./WordEquality.bend as WordEquality

def left(board: G.Board) -> U32:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  a

def right(board: G.Board) -> U32:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  j

def not_false(+flag: Bool, proof: {Bool.not(flag) == False{} : Bool}) ->
  {flag == True{} : Bool}:
  Equal.trans(Bool, flag, Bool.not(Bool.not(flag)), True{},
    Equal.sym(Bool, Bool.not(Bool.not(flag)), flag, Parity.not_not(flag)),
    Equal.cong(Bool, Bool, Bool.not, Bool.not(flag), False{}, proof))

def high_zero(+column: U32, below: {R.above(column) == False{} : Bool}) ->
  {U32.shrn(column, 20n) == 0 : U32}:
  FullClear.zero_true(U32.shrn(column, 20n),
    not_false(U32.is_zero(U32.shrn(column, 20n)), below))

def flags_left_high_zero(+board: G.Board, flags: Limits.Flags(board)) ->
  {U32.shrn(left(board), 20n) == 0 : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      match flags:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj): high_zero(a, pa)

def flags_right_high_zero(+board: G.Board, flags: Limits.Flags(board)) ->
  {U32.shrn(right(board), 20n) == 0 : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      match flags:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj): high_zero(j, pj)

def live_left_high_zero(+board: G.Board,
  live: {G.is_lost(board) == False{} : Bool}) ->
  {U32.shrn(left(board), 20n) == 0 : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      flags_left_high_zero(G.Board{a, b, c, d, e, f, g, h, i, j},
        Limits.live_flags(G.Board{a, b, c, d, e, f, g, h, i, j}, live))

def live_right_high_zero(+board: G.Board,
  live: {G.is_lost(board) == False{} : Bool}) ->
  {U32.shrn(right(board), 20n) == 0 : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      flags_right_high_zero(G.Board{a, b, c, d, e, f, g, h, i, j},
        Limits.live_flags(G.Board{a, b, c, d, e, f, g, h, i, j}, live))

def and_zero_left(+a: U32, +b: U32,
  a_zero: {U32.shrn(a, 20n) == 0 : U32}) ->
  {U32.shrn(U32.and(a, b), 20n) == 0 : U32}:
  Equal.trans(U32, U32.shrn(U32.and(a, b), 20n),
    U32.and(U32.shrn(a, 20n), U32.shrn(b, 20n)), 0,
    Algebra.u32_shrn_and(20n, a, b),
    Equal.trans(U32, U32.and(U32.shrn(a, 20n), U32.shrn(b, 20n)),
      U32.and(0, U32.shrn(b, 20n)), 0,
      Equal.cong(U32, U32, value => U32.and(value, U32.shrn(b, 20n)),
        U32.shrn(a, 20n), 0, a_zero),
      Algebra.u32_and_zero(U32.shrn(b, 20n))))

def and_zero_right_word(+column: U32) -> {U32.and(column, 0) == 0 : U32}:
  match column:
    case U32{word}:
      WordEquality.u32(Word.and(32n, word, Word.zero(32n)), Word.zero(32n),
        Bits.and_zero_right(32n, word))

def and_zero_right(+a: U32, +b: U32,
  b_zero: {U32.shrn(b, 20n) == 0 : U32}) ->
  {U32.shrn(U32.and(a, b), 20n) == 0 : U32}:
  Equal.trans(U32, U32.shrn(U32.and(a, b), 20n),
    U32.and(U32.shrn(a, 20n), U32.shrn(b, 20n)), 0,
    Algebra.u32_shrn_and(20n, a, b),
    Equal.trans(U32, U32.and(U32.shrn(a, 20n), U32.shrn(b, 20n)),
      U32.and(U32.shrn(a, 20n), 0), 0,
      Equal.cong(U32, U32, value => U32.and(U32.shrn(a, 20n), value),
        U32.shrn(b, 20n), 0, b_zero),
      and_zero_right_word(U32.shrn(a, 20n))))

def prefix_high_zero(+columns: +List<U32>, +acc: U32,
  acc_zero: {U32.shrn(acc, 20n) == 0 : U32}) ->
  {U32.shrn(C.and_fold(columns, acc), 20n) == 0 : U32}:
  match columns:
    case Nil{}: acc_zero
    case Con{head, tail}:
      prefix_high_zero(tail, U32.and(acc, head), and_zero_left(acc, head, acc_zero))

def final_high_zero(+columns: +List<U32>, +acc: U32, +last: U32,
  last_zero: {U32.shrn(last, 20n) == 0 : U32}) ->
  {U32.shrn(U32.and(C.and_fold(columns, acc), last), 20n) == 0 : U32}:
  and_zero_right(C.and_fold(columns, acc), last, last_zero)

def full_rows_from_left(+board: G.Board,
  left_zero: {U32.shrn(left(board), 20n) == 0 : U32}) ->
  {U32.shrn(G.full_rows(board), 20n) == 0 : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      prefix_high_zero([b, c, d, e, f, g, h, i, j], a, left_zero)

def full_rows_from_right(+board: G.Board,
  right_zero: {U32.shrn(right(board), 20n) == 0 : U32}) ->
  {U32.shrn(G.full_rows(board), 20n) == 0 : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      final_high_zero([b, c, d, e, f, g, h, i], a, j, right_zero)

def EdgeSame(column: Nat, board: G.Board, window: G.Window4) -> Type:
  match column:
    case 0n: {right(G.put_window(0n, board, window)) == right(board) : U32}
    case 1n+p: {left(G.put_window(1n+p, board, window)) == left(board) : U32}

def put_edge_same(+board: G.Board, +column: Nat, +window: G.Window4) -> EdgeSame(column, board, window):
  match board column window:
    case G.Board{a, b, c, d, e, f, g, h, i, j} 0n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 1n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 2n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 3n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 4n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 5n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 6n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 7n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 8n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 9n G.Window4{p, q, r, s}: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 10n+p G.Window4{p, q, r, s}: {==}

def merge_high_rows_zero(+board: G.Board, +shape: G.Shape, +column: Nat,
  +live: {G.is_lost(board) == False{} : Bool}) ->
  {U32.shrn(G.full_rows(G.merge(board, shape, column)), 20n) == 0 : U32}:
  match board column:
    case G.Board{a, b, c, d, e, f, g, h, i, j} 0n:
      right_zero = live_right_high_zero(G.Board{a, b, c, d, e, f, g, h, i, j}, live)
      window = G.place_window(G.read_window(0n, G.Board{a, b, c, d, e, f, g, h, i, j}), shape)
      edge = put_edge_same(G.Board{a, b, c, d, e, f, g, h, i, j}, 0n, window)
      merged_zero = Equal.trans(U32,
        U32.shrn(right(G.merge(G.Board{a, b, c, d, e, f, g, h, i, j}, shape, 0n)), 20n),
        U32.shrn(right(G.Board{a, b, c, d, e, f, g, h, i, j}), 20n), 0,
        Equal.cong(U32, U32, value => U32.shrn(value, 20n),
          right(G.merge(G.Board{a, b, c, d, e, f, g, h, i, j}, shape, 0n)),
          right(G.Board{a, b, c, d, e, f, g, h, i, j}), edge),
        right_zero)
      full_rows_from_right(G.merge(G.Board{a, b, c, d, e, f, g, h, i, j}, shape, 0n), merged_zero)
    case G.Board{a, b, c, d, e, f, g, h, i, j} 1n+p:
      left_zero = live_left_high_zero(G.Board{a, b, c, d, e, f, g, h, i, j}, live)
      window = G.place_window(G.read_window(1n+p, G.Board{a, b, c, d, e, f, g, h, i, j}), shape)
      edge = put_edge_same(G.Board{a, b, c, d, e, f, g, h, i, j}, 1n+p, window)
      merged_zero = Equal.trans(U32,
        U32.shrn(left(G.merge(G.Board{a, b, c, d, e, f, g, h, i, j}, shape, 1n+p)), 20n),
        U32.shrn(left(G.Board{a, b, c, d, e, f, g, h, i, j}), 20n), 0,
        Equal.cong(U32, U32, value => U32.shrn(value, 20n),
          left(G.merge(G.Board{a, b, c, d, e, f, g, h, i, j}, shape, 1n+p)),
          left(G.Board{a, b, c, d, e, f, g, h, i, j}), edge),
        left_zero)
      full_rows_from_left(G.merge(G.Board{a, b, c, d, e, f, g, h, i, j}, shape, 1n+p), merged_zero)
