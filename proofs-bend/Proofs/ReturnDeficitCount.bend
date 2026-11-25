import Base
import ../Tetris/BoundaryKey.bend as Key
import ../Tetris/Cells.bend as C
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDeficit.bend as D
import ./Arithmetic.bend as A
import ./BoundaryKey.bend as KeyProof
import ./Capacity.bend as Capacity

# Exhaust all 64 low-band columns and check the Base popcount against the
# structural cell count. The width guard below discharges the high bits.
def pop_bits(+b0: Bool, +b1: Bool, +b2: Bool, +b3: Bool, +b4: Bool, +b5: Bool) ->
  {U32.popcount(U32{Key.pad(6n, 26n, WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WNil{}}}}}}})}) ==
    C.count(6n, WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WNil{}}}}}}}) : Nat}:
  match b0 b1 b2 b3 b4 b5:
    case False{} False{} False{} False{} False{} False{}: {==}
    case True{} False{} False{} False{} False{} False{}: {==}
    case False{} True{} False{} False{} False{} False{}: {==}
    case True{} True{} False{} False{} False{} False{}: {==}
    case False{} False{} True{} False{} False{} False{}: {==}
    case True{} False{} True{} False{} False{} False{}: {==}
    case False{} True{} True{} False{} False{} False{}: {==}
    case True{} True{} True{} False{} False{} False{}: {==}
    case False{} False{} False{} True{} False{} False{}: {==}
    case True{} False{} False{} True{} False{} False{}: {==}
    case False{} True{} False{} True{} False{} False{}: {==}
    case True{} True{} False{} True{} False{} False{}: {==}
    case False{} False{} True{} True{} False{} False{}: {==}
    case True{} False{} True{} True{} False{} False{}: {==}
    case False{} True{} True{} True{} False{} False{}: {==}
    case True{} True{} True{} True{} False{} False{}: {==}
    case False{} False{} False{} False{} True{} False{}: {==}
    case True{} False{} False{} False{} True{} False{}: {==}
    case False{} True{} False{} False{} True{} False{}: {==}
    case True{} True{} False{} False{} True{} False{}: {==}
    case False{} False{} True{} False{} True{} False{}: {==}
    case True{} False{} True{} False{} True{} False{}: {==}
    case False{} True{} True{} False{} True{} False{}: {==}
    case True{} True{} True{} False{} True{} False{}: {==}
    case False{} False{} False{} True{} True{} False{}: {==}
    case True{} False{} False{} True{} True{} False{}: {==}
    case False{} True{} False{} True{} True{} False{}: {==}
    case True{} True{} False{} True{} True{} False{}: {==}
    case False{} False{} True{} True{} True{} False{}: {==}
    case True{} False{} True{} True{} True{} False{}: {==}
    case False{} True{} True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{} True{} False{}: {==}
    case False{} False{} False{} False{} False{} True{}: {==}
    case True{} False{} False{} False{} False{} True{}: {==}
    case False{} True{} False{} False{} False{} True{}: {==}
    case True{} True{} False{} False{} False{} True{}: {==}
    case False{} False{} True{} False{} False{} True{}: {==}
    case True{} False{} True{} False{} False{} True{}: {==}
    case False{} True{} True{} False{} False{} True{}: {==}
    case True{} True{} True{} False{} False{} True{}: {==}
    case False{} False{} False{} True{} False{} True{}: {==}
    case True{} False{} False{} True{} False{} True{}: {==}
    case False{} True{} False{} True{} False{} True{}: {==}
    case True{} True{} False{} True{} False{} True{}: {==}
    case False{} False{} True{} True{} False{} True{}: {==}
    case True{} False{} True{} True{} False{} True{}: {==}
    case False{} True{} True{} True{} False{} True{}: {==}
    case True{} True{} True{} True{} False{} True{}: {==}
    case False{} False{} False{} False{} True{} True{}: {==}
    case True{} False{} False{} False{} True{} True{}: {==}
    case False{} True{} False{} False{} True{} True{}: {==}
    case True{} True{} False{} False{} True{} True{}: {==}
    case False{} False{} True{} False{} True{} True{}: {==}
    case True{} False{} True{} False{} True{} True{}: {==}
    case False{} True{} True{} False{} True{} True{}: {==}
    case True{} True{} True{} False{} True{} True{}: {==}
    case False{} False{} False{} True{} True{} True{}: {==}
    case True{} False{} False{} True{} True{} True{}: {==}
    case False{} True{} False{} True{} True{} True{}: {==}
    case True{} True{} False{} True{} True{} True{}: {==}
    case False{} False{} True{} True{} True{} True{}: {==}
    case True{} False{} True{} True{} True{} True{}: {==}
    case False{} True{} True{} True{} True{} True{}: {==}
    case True{} True{} True{} True{} True{} True{}: {==}

def pop_low(+word: Word(6n)) ->
  {U32.popcount(U32{Key.pad(6n, 26n, word)}) == C.count(6n, word) : Nat}:
  WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WNil{}}}}}}} = word
  pop_bits(b0, b1, b2, b3, b4, b5)

def count_pad(+n: Nat, +m: Nat, +word: Word(n)) ->
  {C.count(Nat.add(n, m), Key.pad(n, m, word)) == C.count(n, word) : Nat}:
  match n:
    case 0n:
      Capacity.count_zero(m, Word.zero(m), A.le_left(0n, C.height(m, Word.zero(m)), 0n,
        Equal.sym(Nat, C.height(m, Word.zero(m)), 0n, KeyProof.height_zero(m)), {==}))
    case 1n+more:
      match word:
        case WCon{False{}, tail}: count_pad(more, m, tail)
        case WCon{True{}, +tail}: Equal.cong(Nat, Nat, count => 1n+count,
          C.count(Nat.add(more, m), Key.pad(more, m, tail)), C.count(more, tail), count_pad(more, m, tail))

def column_count(+word: Word(32n), +bound: {Nat.is_le(C.height(32n, word), 6n) == True{} : Bool}) ->
  {U32.popcount(U32{word}) == C.count(32n, word) : Nat}:
  +low = Key.low(6n, 26n, word)
  %KeyProof.pad_low(6n, 26n, word, bound) : {U32.popcount(U32{_}) == C.count(32n, word) : Nat}
  %KeyProof.pad_low(6n, 26n, word, bound) : {U32.popcount(U32{Key.pad(6n, 26n, low)}) == C.count(32n, _) : Nat}
  Equal.trans(Nat, U32.popcount(U32{Key.pad(6n, 26n, low)}), C.count(6n, low),
    C.count(32n, Key.pad(6n, 26n, low)), pop_low(low),
    Equal.sym(Nat, C.count(32n, Key.pad(6n, 26n, low)), C.count(6n, low), count_pad(6n, 26n, low)))

def columns(words: +List<Word(32n)>) -> +List<U32>:
  match words:
    case Nil{}: []
    case Con{word, tail}: Con{U32{word}, columns(tail)}

def sum_exact(+words: +List<Word(32n)>, bound: Capacity.Bounds(32n, words, 6n)) ->
  {D.cells(columns(words)) == Capacity.total(32n, words) : Nat}:
  match words:
    case Nil{}: {==}
    case Con{+word, +tail}:
      (one, rest) = bound
      %Equal.sym(Nat, U32.popcount(U32{word}), C.count(32n, word), column_count(word, one)) :
        {Nat.add(_, D.cells(columns(tail))) == Nat.add(C.count(32n, word), Capacity.total(32n, tail)) : Nat}
      Equal.cong(Nat, Nat, count => Nat.add(C.count(32n, word), count),
        D.cells(columns(tail)), Capacity.total(32n, tail), sum_exact(tail, rest))

def exact(+board: G.Board, bound: {Nat.is_le(R.board_height(board), 6n) == True{} : Bool}) ->
  {D.cells(C.columns(board)) == C.total(board) : Nat}:
  match board:
    case G.Board{U32{+a},U32{+b},U32{+c},U32{+d},U32{+e},U32{+f},U32{+g},U32{+h},U32{+i},U32{+j}}:
      +value : G.Board = G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}}
      %Capacity.total_exact(value) : {D.cells(C.columns(value)) == _ : Nat}
      sum_exact(Capacity.bits(value), Capacity.bounds_of_max(value, 6n, bound))
