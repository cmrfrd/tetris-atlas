import Base
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A

def tail(-n: Nat, word: Word(1n+n)) -> Word(n):
  WCon{head, rest} = word
  rest

def strip_false(+n: Nat, +a: Word(n), +b: Word(n), eq: {WCon{False{}, a} == WCon{False{}, b} : Word(1n+n)}) ->
  {a == b : Word(n)}:
  Equal.cong(Word(1n+n), Word(n), word => tail(n, word), WCon{False{}, a}, WCon{False{}, b}, eq)

def count(+n: Nat, +word: Word(n), +band: Word(n),
  supported: {Word.and(n, word, Word.not(n, band)) == Word.zero(n) : Word(n)}) ->
  {Nat.is_le(C.count(n, word), C.count(n, band)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word band:
        case WCon{False{}, at} WCon{False{}, bt}:
          count(p, at, bt, strip_false(p, Word.and(p, at, Word.not(p, bt)), Word.zero(p), supported))
        case WCon{False{}, at} WCon{True{}, bt}:
          A.le_step(C.count(p, at), C.count(p, bt),
            count(p, at, bt, strip_false(p, Word.and(p, at, Word.not(p, bt)), Word.zero(p), supported)))
        case WCon{True{}, at} WCon{True{}, bt}:
          count(p, at, bt, strip_false(p, Word.and(p, at, Word.not(p, bt)), Word.zero(p), supported))
        case WCon{True{}, at} WCon{False{}, bt}:
          Empty.absurd({Nat.is_le(1n+C.count(p, at), C.count(p, bt)) == True{} : Bool},
            A.false_true(Equal.sym(Bool, True{}, False{},
              Equal.cong(Word(1n+p), Bool, value => C.bit(1n+p, value, 0n),
                Word.and(1n+p, WCon{True{}, at}, Word.not(1n+p, WCon{False{}, bt})), Word.zero(1n+p), supported))))

def bits(word: U32) -> Word(32n):
  U32{data} = word
  data

def u32_count(+word: U32, +band: U32, supported: {U32.and(word, U32.not(band)) == 0 : U32}) ->
  {Nat.is_le(C.column_count(word), C.column_count(band)) == True{} : Bool}:
  match word band:
    case U32{a} U32{b}:
      count(32n, a, b, Equal.cong(U32, Word(32n), value => bits(value),
        U32.and(U32{a}, U32.not(U32{b})), 0, supported))
