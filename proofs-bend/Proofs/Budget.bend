import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Placement.bend as P
import ../Rules/Clearing.bend as R
import ./Arithmetic.bend as A
import ./Algebra.bend as Algebra
import ./Subset.bend as Subset
import ./Band.bend as Band
import ./FullClear.bend as FullClear

def mask_columns(columns: +List<U32>, +mask: U32) -> +List<U32>:
  match columns:
    case Nil{}: Nil{}
    case Con{head, tail}: Con{U32.and(head, mask), mask_columns(tail, mask)}

def masked_fold(+columns: +List<U32>, +acc: U32, +mask: U32) ->
  {C.and_fold(mask_columns(columns, mask), U32.and(acc, mask)) == U32.and(C.and_fold(columns, acc), mask) : U32}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(U32,
        C.and_fold(mask_columns(tail, mask), U32.and(U32.and(acc, mask), U32.and(head, mask))),
        C.and_fold(mask_columns(tail, mask), U32.and(U32.and(acc, head), mask)),
        U32.and(C.and_fold(tail, U32.and(acc, head)), mask),
        Equal.cong(U32, U32, value => C.and_fold(mask_columns(tail, mask), value),
          U32.and(U32.and(acc, mask), U32.and(head, mask)), U32.and(U32.and(acc, head), mask), Algebra.u32_masked_and(acc, head, mask)),
        masked_fold(tail, U32.and(acc, head), mask))

def masked_full_rows(+board: G.Board, +mask: U32) ->
  {G.full_rows(P.mask_board(board, mask)) == U32.and(G.full_rows(board), mask) : U32}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      masked_fold([b, c, d, e, f, g, h, i, j], a, mask)

def full_rows_frame(+board: G.Board, +shape: G.Shape, +column: Nat) ->
  {U32.and(G.full_rows(G.merge(board, shape, column)), U32.not(P.merge_band(board, shape, column))) ==
    U32.and(G.full_rows(board), U32.not(P.merge_band(board, shape, column))) : U32}:
  +placed = G.merge(board, shape, column)
  +mask = U32.not(P.merge_band(board, shape, column))
  Equal.trans(U32, U32.and(G.full_rows(placed), mask), G.full_rows(P.mask_board(placed, mask)), U32.and(G.full_rows(board), mask),
    Equal.sym(U32, G.full_rows(P.mask_board(placed, mask)), U32.and(G.full_rows(placed), mask), masked_full_rows(placed, mask)),
    Equal.trans(U32, G.full_rows(P.mask_board(placed, mask)), G.full_rows(P.mask_board(board, mask)), U32.and(G.full_rows(board), mask),
      Equal.cong(G.Board, U32, value => G.full_rows(value), P.mask_board(placed, mask), P.mask_board(board, mask), Band.merge_frame(board, shape, column)),
      masked_full_rows(board, mask)))

def new_rows_supported(+board: G.Board, +shape: G.Shape, +column: Nat,
  normalized: {G.full_rows(board) == 0 : U32}) ->
  {U32.and(G.full_rows(G.merge(board, shape, column)), U32.not(P.merge_band(board, shape, column))) == 0 : U32}:
  +mask = U32.not(P.merge_band(board, shape, column))
  Equal.trans(U32, U32.and(G.full_rows(G.merge(board, shape, column)), mask), U32.and(G.full_rows(board), mask), 0,
    full_rows_frame(board, shape, column),
    Equal.trans(U32, U32.and(G.full_rows(board), mask), U32.and(0, mask), 0,
      Equal.cong(U32, U32, value => U32.and(value, mask), G.full_rows(board), 0, normalized), Algebra.u32_and_zero(mask)))

def band_overflow(n: Nat) -> {U32.shrn(4026531840, 32n+n) == 0 : U32}:
  match n:
    case 0n: {==}
    case 1n+p:
      %band_overflow(p) : {U32.shr(U32.shrn(4026531840, 32n+p)) == U32.shr(_) : U32}
      {==}

def band_count(+shift: Nat) -> {Nat.is_le(C.column_count(U32.shrn(4026531840, shift)), 4n) == True{} : Bool}:
  match shift:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n: {==}
    case 32n+p:
      %Equal.sym(U32, U32.shrn(4026531840, 32n+p), 0, band_overflow(p)) :
        {Nat.is_le(C.column_count(_), 4n) == True{} : Bool}
      {==}

def bound(+board: G.Board, +shape: G.Shape, +column: Nat, normalized: {G.full_rows(board) == 0 : U32}) ->
  {Nat.is_le(C.column_count(G.full_rows(G.merge(board, shape, column))), 4n) == True{} : Bool}:
  +placed = G.merge(board, shape, column)
  +band = P.merge_band(board, shape, column)
  A.le_trans(C.column_count(G.full_rows(placed)), C.column_count(band), 4n,
    Subset.u32_count(G.full_rows(placed), band, new_rows_supported(board, shape, column, normalized)),
    band_count(P.landing_shift(G.read_window(column, board), shape)))

def clear_exact(+board: G.Board, +shape: G.Shape, +column: Nat, normalized: {G.full_rows(board) == 0 : U32}) ->
  R.Complete(G.merge(board, shape, column), G.full_rows(G.merge(board, shape, column)), 0n,
    G.clear(4n, G.full_rows(G.merge(board, shape, column)), G.merge(board, shape, column), 0n, U32.is_zero(G.full_rows(G.merge(board, shape, column))))):
  FullClear.exact(4n, G.merge(board, shape, column), bound(board, shape, column, normalized))
