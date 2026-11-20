import Base
import ../Tetris/Game.bend as G
import ./Mask.bend as M

def and_zero(+n: Nat, +word: Word(n)) -> {Word.and(n, Word.zero(n), word) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{head, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.zero(p), tail), Word.zero(p), and_zero(p, tail))

def u32_and_zero(+word: U32) -> {U32.and(0, word) == 0 : U32}:
  match word:
    case U32{bits}:
      Equal.cong(Word(32n), U32, result => U32{result}, Word.and(32n, Word.zero(32n), bits), Word.zero(32n), and_zero(32n, bits))

def frame(+n: Nat, +old: Word(n), +sprite: Word(n), +band: Word(n)) ->
  {Word.and(n, Word.or(n, old, Word.and(n, sprite, band)), Word.not(n, band)) == Word.and(n, old, Word.not(n, band)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match old sprite band:
        case WCon{False{}, at} WCon{False{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{False{}, at} WCon{False{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{False{}, at} WCon{True{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{False{}, at} WCon{True{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{True{}, at} WCon{False{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{True{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{True{}, at} WCon{False{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{True{}, at} WCon{True{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{True{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))
        case WCon{True{}, at} WCon{True{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.or(p, at, Word.and(p, bt, mt)), Word.not(p, mt)), Word.and(p, at, Word.not(p, mt)), frame(p, at, bt, mt))

def u32_frame(+old: U32, +sprite: U32, +band: U32) ->
  {U32.and(U32.or(old, U32.and(sprite, band)), U32.not(band)) == U32.and(old, U32.not(band)) : U32}:
  match old sprite band:
    case U32{a} U32{b} U32{m}:
      Equal.cong(Word(32n), U32, result => U32{result},
        Word.and(32n, Word.or(32n, a, Word.and(32n, b, m)), Word.not(32n, m)), Word.and(32n, a, Word.not(32n, m)), frame(32n, a, b, m))

def shr_and(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {Word.shr(n, Word.and(n, a, b)) == Word.and(n, Word.shr(n, a), Word.shr(n, b)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{ah, at} WCon{bh, bt}: M.pad_and(p, at, bt)

def u32_shr_and(+a: U32, +b: U32) -> {U32.shr(U32.and(a, b)) == U32.and(U32.shr(a), U32.shr(b)) : U32}:
  match a b:
    case U32{aw} U32{bw}:
      Equal.cong(Word(32n), U32, result => U32{result},
        Word.shr(32n, Word.and(32n, aw, bw)), Word.and(32n, Word.shr(32n, aw), Word.shr(32n, bw)), shr_and(32n, aw, bw))

def u32_shrn_and(+count: Nat, +a: U32, +b: U32) ->
  {U32.shrn(U32.and(a, b), count) == U32.and(U32.shrn(a, count), U32.shrn(b, count)) : U32}:
  match count:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(U32, U32.shrn(U32.and(a, b), p), U32.and(U32.shrn(a, p), U32.shrn(b, p)), u32_shrn_and(p, a, b)) :
        {U32.shr(_) == U32.and(U32.shr(U32.shrn(a, p)), U32.shr(U32.shrn(b, p))) : U32}
      u32_shr_and(U32.shrn(a, p), U32.shrn(b, p))

def placed_frame(+old: U32, +shape: U32, +shift: Nat) ->
  {U32.and(U32.or(old, U32.shrn(G.packed_cells(shape), shift)), U32.not(U32.shrn(4026531840, shift))) ==
    U32.and(old, U32.not(U32.shrn(4026531840, shift))) : U32}:
  %Equal.sym(U32, U32.shrn(G.packed_cells(shape), shift),
    U32.and(U32.shrn(shape, shift), U32.shrn(4026531840, shift)), u32_shrn_and(shift, shape, 4026531840)) :
    {U32.and(U32.or(old, _), U32.not(U32.shrn(4026531840, shift))) == U32.and(old, U32.not(U32.shrn(4026531840, shift))) : U32}
  u32_frame(old, U32.shrn(shape, shift), U32.shrn(4026531840, shift))

def masked_and(+n: Nat, +a: Word(n), +b: Word(n), +mask: Word(n)) ->
  {Word.and(n, Word.and(n, a, mask), Word.and(n, b, mask)) == Word.and(n, Word.and(n, a, b), mask) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b mask:
        case WCon{False{}, at} WCon{False{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{False{}, at} WCon{False{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{False{}, at} WCon{True{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{False{}, at} WCon{True{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{True{}, at} WCon{False{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{True{}, at} WCon{False{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{True{}, at} WCon{True{}, bt} WCon{False{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))
        case WCon{True{}, at} WCon{True{}, bt} WCon{True{}, mt}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{True{}, result},
            Word.and(p, Word.and(p, at, mt), Word.and(p, bt, mt)), Word.and(p, Word.and(p, at, bt), mt), masked_and(p, at, bt, mt))

def u32_masked_and(+a: U32, +b: U32, +mask: U32) ->
  {U32.and(U32.and(a, mask), U32.and(b, mask)) == U32.and(U32.and(a, b), mask) : U32}:
  match a b mask:
    case U32{aw} U32{bw} U32{mw}:
      Equal.cong(Word(32n), U32, result => U32{result},
        Word.and(32n, Word.and(32n, aw, mw), Word.and(32n, bw, mw)), Word.and(32n, Word.and(32n, aw, bw), mw), masked_and(32n, aw, bw, mw))
