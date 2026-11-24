import Base
import ./WordEquality.bend as WordEq
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Bits.bend as B
import ./Count.bend as Count
import ./Scan.bend as Scan
import ./Rows.bend as Rows
import ./Mask.bend as Mask
import ./Filter.bend as Filter

def Complete(+original: G.Board, +mask: U32, +offset: Nat, cleared: G.Board & Nat) -> Type:
  (board, count) = cleared
  {G.full_rows(board) == 0 : U32} &
  {board == C.filter_board(original, mask) : G.Board} &
  {count == Nat.add(offset, C.column_count(mask)) : Nat} &
  {Nat.add(C.total(board), Nat.mul(C.column_count(mask), 10n)) == C.total(original) : Nat}

def succ_zero(+n: Nat, eq: {1n+n == 0n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat, Bool, value => Nat.is_eq(value, 0n), 1n+n, 0n, eq))

def le_zero(+n: Nat, proof: {Nat.is_le(n, 0n) == True{} : Bool}) -> {n == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p: Empty.absurd({1n+p == 0n : Nat}, A.false_true(proof))

def count_zero_word(+n: Nat, +word: Word(n), proof: {C.count(n, word) == 0n : Nat}) ->
  {word == Word.zero(n) : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          WordEq.cons(p,False{}, tail, Word.zero(p), count_zero_word(p, tail, proof))
        case WCon{True{}, tail}:
          Empty.absurd({WCon{True{}, tail} == Word.zero(1n+p) : Word(1n+p)}, succ_zero(C.count(p, tail), proof))

def count_zero(+mask: U32, proof: {C.column_count(mask) == 0n : Nat}) -> {mask == 0 : U32}:
  match mask:
    case U32{word}:
      WordEq.u32( word, Word.zero(32n), count_zero_word(32n, word, proof))

def nonzero_false(+n: Nat, +word: Word(n), proof: {B.nonzero(n, word) == False{} : Bool}) ->
  {word == Word.zero(n) : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          WordEq.cons(p,False{}, tail, Word.zero(p), nonzero_false(p, tail, proof))
        case WCon{True{}, tail}:
          Empty.absurd({WCon{True{}, tail} == Word.zero(1n+p) : Word(1n+p)}, A.false_true(Equal.sym(Bool, True{}, False{}, proof)))

def zero_bool(+word: Word(32n), proof: {U32.is_zero(U32{word}) == True{} : Bool}) ->
  {B.nonzero(32n, word) == False{} : Bool}:
  %B.u32_nonzero(word) : {_ == False{} : Bool}
  %Equal.sym(Bool, U32.is_zero(U32{word}), True{}, proof) : {Bool.not(_) == False{} : Bool}
  {==}

def zero_true(+mask: U32, proof: {U32.is_zero(mask) == True{} : Bool}) -> {mask == 0 : U32}:
  match mask:
    case U32{+word}:
      WordEq.u32( word, Word.zero(32n), nonzero_false(32n, word, zero_bool(word, proof)))

def budget_next(+next_count: Nat, +old_count: Nat, +fuel: Nat,
  count_step: {1n+next_count == old_count : Nat},
  budget: {Nat.is_le(old_count, 1n+fuel) == True{} : Bool}) -> {Nat.is_le(next_count, fuel) == True{} : Bool}:
  %Equal.sym(Nat, 1n+next_count, old_count, count_step) : {Nat.is_le(_, 1n+fuel) == True{} : Bool}
  budget

def next_sync(+board: G.Board, +mask: U32, sync: {G.full_rows(board) == mask : U32}) ->
  {G.full_rows(G.collapse(board, U32.sub(U32.shln(1, U32.ctz(mask)), 1))) ==
    G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)) : U32}:
  +keep = U32.sub(U32.shln(1, U32.ctz(mask)), 1)
  Equal.trans(U32, G.full_rows(G.collapse(board, keep)), G.collapse_col(G.full_rows(board), keep), G.collapse_col(mask, keep),
    Mask.synchronized(board, U32.ctz(mask)), Equal.cong(U32, U32, result => G.collapse_col(result, keep), G.full_rows(board), mask, sync))

def chosen_full(+board: G.Board, +mask: U32,
  zero: {U32.is_zero(mask) == False{} : Bool}, sync: {G.full_rows(board) == mask : U32}) ->
  {C.full_at(board, U32.ctz(mask)) == True{} : Bool}:
  %Rows.exact(board, U32.ctz(mask)) : {_ == True{} : Bool}
  %Equal.sym(U32, G.full_rows(board), mask, sync) : {C.cell(_, U32.ctz(mask)) == True{} : Bool}
  Scan.selected(mask, zero)

def base(+board: G.Board, +mask: U32, +offset: Nat,
  +mask_zero: {mask == 0 : U32}, sync: {G.full_rows(board) == mask : U32}) -> Complete(board, mask, offset, (board, offset)):
  %Equal.sym(U32, mask, 0, mask_zero) : Complete(board, _, offset, (board, offset))
  (Equal.trans(U32, G.full_rows(board), mask, 0, sync, mask_zero),
   Equal.sym(G.Board, C.filter_board(board, 0), board, Filter.board_zero(board)),
   Equal.sym(Nat, Nat.add(offset, 0n), offset, A.add_zero(offset)), A.add_zero(C.total(board)))

def cells_lift(+remaining: Nat, +rows: Nat, +next: Nat, +original: Nat,
  child: {Nat.add(remaining, Nat.mul(rows, 10n)) == next : Nat},
  step: {Nat.add(next, 10n) == original : Nat}) ->
  {Nat.add(remaining, Nat.mul(1n+rows, 10n)) == original : Nat}:
  Equal.trans(Nat, Nat.add(remaining, Nat.add(10n, Nat.mul(rows, 10n))),
    Nat.add(10n, Nat.add(remaining, Nat.mul(rows, 10n))), original,
    A.add_swap(remaining, 10n, Nat.mul(rows, 10n)),
    Equal.trans(Nat, Nat.add(10n, Nat.add(remaining, Nat.mul(rows, 10n))), Nat.add(10n, next), original,
      Equal.cong(Nat, Nat, value => Nat.add(10n, value), Nat.add(remaining, Nat.mul(rows, 10n)), next, child),
      Equal.trans(Nat, Nat.add(10n, next), Nat.add(next, 10n), original, A.add_comm(10n, next), step)))

def lift(+original: G.Board, +mask: U32, +offset: Nat, cleared: G.Board & Nat,
  child: Complete(G.collapse(original, U32.sub(U32.shln(1, U32.ctz(mask)), 1)),
    G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), 1n+offset, cleared),
  count_step: {1n+C.column_count(G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1))) == C.column_count(mask) : Nat},
  cells_step: {Nat.add(C.total(G.collapse(original, U32.sub(U32.shln(1, U32.ctz(mask)), 1))), 10n) == C.total(original) : Nat}) ->
  Complete(original, mask, offset, cleared):
  match cleared:
    case (+board, +count):
      match child:
        case (clean, same, counted, cells):
          +keep = U32.sub(U32.shln(1, U32.ctz(mask)), 1)
          +next = G.collapse_col(mask, keep)
          +next_board = G.collapse(original, keep)
          +rows = C.column_count(next)
          %count_step :
            {G.full_rows(board) == 0 : U32} &
            {board == C.filter_board(original, mask) : G.Board} &
            {count == Nat.add(offset, _) : Nat} &
            {Nat.add(C.total(board), Nat.mul(_, 10n)) == C.total(original) : Nat}
          (clean,
           Equal.trans(G.Board, board, C.filter_board(next_board, next), C.filter_board(original, mask), same,
             Equal.sym(G.Board, C.filter_board(original, mask), C.filter_board(next_board, next), Filter.board_step(original, mask))),
           Equal.trans(Nat, count, 1n+Nat.add(offset, rows), Nat.add(offset, 1n+rows), counted,
             Equal.sym(Nat, Nat.add(offset, 1n+rows), 1n+Nat.add(offset, rows), A.add_succ(offset, rows))),
           cells_lift(C.total(board), rows, C.total(next_board), C.total(original), cells, cells_step))

def complete(+fuel: Nat, +mask: U32, +board: G.Board, +offset: Nat, done: Bool,
  +zero: {U32.is_zero(mask) == done : Bool}, +sync: {G.full_rows(board) == mask : U32},
  enough: {Nat.is_le(C.column_count(mask), fuel) == True{} : Bool}) ->
  Complete(board, mask, offset, G.clear(fuel, mask, board, offset, done)):
  match fuel done:
    case 0n _:
      base(board, mask, offset, count_zero(mask, le_zero(C.column_count(mask), enough)), sync)
    case 1n+p True{}:
      base(board, mask, offset, zero_true(mask, zero), sync)
    case 1n+p False{}:
      +row = U32.ctz(mask)
      +keep = U32.sub(U32.shln(1, row), 1)
      +next = G.collapse_col(mask, keep)
      +next_board = G.collapse(board, keep)
      +count_step = Count.column_full_succ(mask, row, Scan.selected(mask, zero))
      lift(board, mask, offset, G.clear(p, next, next_board, 1n+offset, U32.is_zero(next)),
        complete(p, next, next_board, 1n+offset, U32.is_zero(next), {==}, next_sync(board, mask, sync),
          budget_next(C.column_count(next), C.column_count(mask), p, count_step, enough)),
        count_step, Count.board_full(board, row, chosen_full(board, mask, zero, sync)))

def exact(+fuel: Nat, +board: G.Board,
  enough: {Nat.is_le(C.column_count(G.full_rows(board)), fuel) == True{} : Bool}) ->
  Complete(board, G.full_rows(board), 0n, G.clear(fuel, G.full_rows(board), board, 0n, U32.is_zero(G.full_rows(board)))):
  complete(fuel, G.full_rows(board), board, 0n, U32.is_zero(G.full_rows(board)), {==}, {==}, enough)
