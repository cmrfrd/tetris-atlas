import Base
import ./WordEquality.bend as WordEq
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Height.bend as Height
import ../Tetris/Game.bend as G

def tail_bound(head: Bool, +height: Nat, +limit: Nat,
  bound: {Nat.is_le(C.height_cons(head, height), 1n+limit) == True{} : Bool}) ->
  {Nat.is_le(height, limit) == True{} : Bool}:
  match height:
    case 0n: A.zero_le(limit)
    case 1n+p: bound

def false_zero(+height: Nat, bound: {Nat.is_le(C.height_cons(False{}, height), 0n) == True{} : Bool}) ->
  {Nat.is_le(height, 0n) == True{} : Bool}:
  match height:
    case 0n: {==}
    case 1n+p: Empty.absurd({Nat.is_le(1n+p, 0n) == True{} : Bool}, A.false_true(bound))

def true_zero(height: Nat, bound: {Nat.is_le(C.height_cons(True{}, height), 0n) == True{} : Bool}) -> Empty:
  match height:
    case 0n: A.false_true(bound)
    case 1n+p: A.false_true(bound)

def low_zero(n: Nat) -> {C.low_mask(n, 0n) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p: {==}

def word(+n: Nat, +bits: Word(n), +limit: Nat,
  bound: {Nat.is_le(C.height(n, bits), limit) == True{} : Bool}) ->
  {Word.and(n, bits, Word.not(n, C.low_mask(n, limit))) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match bits limit:
        case WCon{False{}, tail} 0n:
          %low_zero(p) :
            {WCon{False{}, Word.and(p, tail, Word.not(p, _))} == WCon{False{}, Word.zero(p)} : Word(1n+p)}
          WordEq.cons(p,False{},
            Word.and(p, tail, Word.not(p, C.low_mask(p, 0n))), Word.zero(p), word(p, tail, 0n, false_zero(C.height(p, tail), bound)))
        case WCon{True{}, tail} 0n:
          Empty.absurd({Word.and(1n+p, WCon{True{}, tail}, Word.not(1n+p, C.low_mask(1n+p, 0n))) == Word.zero(1n+p) : Word(1n+p)}, true_zero(C.height(p, tail), bound))
        case WCon{False{}, tail} 1n+k:
          WordEq.cons(p,False{},
            Word.and(p, tail, Word.not(p, C.low_mask(p, k))), Word.zero(p), word(p, tail, k, tail_bound(False{}, C.height(p, tail), k, bound)))
        case WCon{True{}, tail} 1n+k:
          WordEq.cons(p,False{},
            Word.and(p, tail, Word.not(p, C.low_mask(p, k))), Word.zero(p), word(p, tail, k, tail_bound(True{}, C.height(p, tail), k, bound)))

def column(+bits: U32, +limit: Nat, bound: {Nat.is_le(G.height(bits), limit) == True{} : Bool}) ->
  {U32.and(bits, U32.not(U32{C.low_mask(32n, limit)})) == 0 : U32}:
  match bits:
    case U32{data}:
      WordEq.u32(
        Word.and(32n, data, Word.not(32n, C.low_mask(32n, limit))), Word.zero(32n),
        word(32n, data, limit, A.le_left(G.height(U32{data}), C.column_height(U32{data}), limit, Height.exact(U32{data}), bound)))

# A height bound excludes occupancy at the first row above the bound.
def bit_false(+n: Nat, +bits: Word(n), +row: Nat,
  bound: {Nat.is_le(C.height(n, bits), row) == True{} : Bool}) ->
  {C.bit(n, bits, row) == False{} : Bool}:
  match n:
    case 0n:
      match bits:
        case WNil{}:
          match row:
            case 0n: {==}
            case 1n+r: {==}
    case 1n+p:
      match bits:
        case WCon{False{}, tail}:
          match row:
            case 0n: {==}
            case 1n+r:
              bit_false(p, tail, r, tail_bound(False{}, C.height(p, tail), r, bound))
        case WCon{True{}, tail}:
          match row:
            case 0n:
              Empty.absurd({True{} == False{} : Bool}, true_zero(C.height(p, tail), bound))
            case 1n+r:
              bit_false(p, tail, r, tail_bound(True{}, C.height(p, tail), r, bound))

def column_bit_false(+bits: U32, +row: Nat,
  bound: {Nat.is_le(G.height(bits), row) == True{} : Bool}) ->
  {C.cell(bits, row) == False{} : Bool}:
  match bits:
    case U32{data}:
      bit_false(32n, data, row,
        A.le_left(G.height(U32{data}), C.column_height(U32{data}), row, Height.exact(U32{data}), bound))

def add_bound(+height: Nat, +top: Nat, +shift: Nat,
  height_bound: {Nat.is_le(height, top) == True{} : Bool}, distance_bound: {Nat.is_le(shift, Nat.sub(top, height)) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(height, shift), top) == True{} : Bool}:
  match height top:
    case 0n 0n: distance_bound
    case 0n 1n+p: distance_bound
    case 1n+p 0n: Empty.absurd({Nat.is_le(Nat.add(1n+p, shift), 0n) == True{} : Bool}, A.false_true(height_bound))
    case 1n+p 1n+q: add_bound(p, q, shift, height_bound, distance_bound)

def inverted(+height: Nat, +top: Nat, +shift: Nat,
  height_bound: {Nat.is_le(height, top) == True{} : Bool}, distance_bound: {Nat.is_le(shift, Nat.sub(top, height)) == True{} : Bool}) ->
  {Nat.is_le(height, Nat.sub(top, shift)) == True{} : Bool}:
  A.le_sub(shift, top, height, add_bound(height, top, shift, height_bound, distance_bound))
