import Base
import ../Rules/Cells.bend as C
import ./Arithmetic.bend as A
import ./Subset.bend as Subset

def tail(-n: Nat, bits: Word(1n+n)) -> Word(n):
  WCon{head, rest} = bits
  rest

def word(+n: Nat, +old: Word(n), +sprite: Word(n), +mask: Word(n),
  below: {Word.and(n, old, Word.not(n, mask)) == Word.zero(n) : Word(n)},
  above: {Word.and(n, sprite, mask) == Word.zero(n) : Word(n)}) ->
  {Word.and(n, old, sprite) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match old sprite mask:
        case WCon{False{}, at} WCon{False{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.and(p, at, bt), Word.zero(p), word(p, at, bt, mt,
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, at}, Word.not(1n+p, WCon{False{}, mt})), Word.zero(1n+p), below),
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, bt}, WCon{False{}, mt}), Word.zero(1n+p), above)))
        case WCon{False{}, at} WCon{False{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.and(p, at, bt), Word.zero(p), word(p, at, bt, mt,
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, at}, Word.not(1n+p, WCon{True{}, mt})), Word.zero(1n+p), below),
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, bt}, WCon{True{}, mt}), Word.zero(1n+p), above)))
        case WCon{False{}, at} WCon{True{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.and(p, at, bt), Word.zero(p), word(p, at, bt, mt,
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, at}, Word.not(1n+p, WCon{False{}, mt})), Word.zero(1n+p), below),
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{True{}, bt}, WCon{False{}, mt}), Word.zero(1n+p), above)))
        case WCon{False{}, at} WCon{True{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.and(p, at, bt), Word.zero(p), word(p, at, bt, mt,
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, at}, Word.not(1n+p, WCon{True{}, mt})), Word.zero(1n+p), below),
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{True{}, bt}, WCon{True{}, mt}), Word.zero(1n+p), above)))
        case WCon{True{}, at} WCon{False{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.and(p, at, bt), Word.zero(p), word(p, at, bt, mt,
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{True{}, at}, Word.not(1n+p, WCon{False{}, mt})), Word.zero(1n+p), below),
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, bt}, WCon{False{}, mt}), Word.zero(1n+p), above)))
        case WCon{True{}, at} WCon{False{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.and(p, at, bt), Word.zero(p), word(p, at, bt, mt,
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{True{}, at}, Word.not(1n+p, WCon{True{}, mt})), Word.zero(1n+p), below),
            Equal.cong(Word(1n+p), Word(p), value => tail(p, value), Word.and(1n+p, WCon{False{}, bt}, WCon{True{}, mt}), Word.zero(1n+p), above)))
        case WCon{True{}, at} WCon{True{}, bt} WCon{False{}, mt}:
          Empty.absurd({Word.and(1n+p, WCon{True{}, at}, WCon{True{}, bt}) == Word.zero(1n+p) : Word(1n+p)},
            A.false_true(Equal.sym(Bool, True{}, False{}, Equal.cong(Word(1n+p), Bool, value => C.bit(1n+p, value, 0n), Word.and(1n+p, WCon{True{}, at}, Word.not(1n+p, WCon{False{}, mt})), Word.zero(1n+p), below))))
        case WCon{True{}, at} WCon{True{}, bt} WCon{True{}, mt}:
          Empty.absurd({Word.and(1n+p, WCon{True{}, at}, WCon{True{}, bt}) == Word.zero(1n+p) : Word(1n+p)},
            A.false_true(Equal.sym(Bool, True{}, False{}, Equal.cong(Word(1n+p), Bool, value => C.bit(1n+p, value, 0n), Word.and(1n+p, WCon{True{}, bt}, WCon{True{}, mt}), Word.zero(1n+p), above))))

def column(+old: U32, +sprite: U32, +mask: U32,
  below: {U32.and(old, U32.not(mask)) == 0 : U32}, above: {U32.and(sprite, mask) == 0 : U32}) ->
  {U32.and(old, sprite) == 0 : U32}:
  match old sprite mask:
    case U32{a} U32{b} U32{m}:
      Equal.cong(Word(32n), U32, result => U32{result}, Word.and(32n, a, b), Word.zero(32n),
        word(32n, a, b, m,
          Equal.cong(U32, Word(32n), value => Subset.bits(value), U32.and(U32{a}, U32.not(U32{m})), 0, below),
          Equal.cong(U32, Word(32n), value => Subset.bits(value), U32.and(U32{b}, U32{m}), 0, above)))
