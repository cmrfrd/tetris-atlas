import Base
import ../Rules/Cells.bend as C
import ./Bits.bend as B
import ./Arithmetic.bend as A

def one(n: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p: WCon{True{}, Word.zero(p)}

def dec(+n: Nat, word: Word(n)) -> Word(n):
  Word.adc(n, word, Word.zero(n), True{}, False{})

def sub_one(+n: Nat, +word: Word(n)) -> {Word.sub(n, word, one(n)) == dec(n, word) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}: {==}
        case WCon{True{}, tail}: {==}

def sub_zero(+n: Nat, +word: Word(n)) ->
  {Word.adc(n, word, Word.zero(n), True{}, True{}) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.adc(p, tail, Word.zero(p), True{}, True{}), tail, sub_zero(p, tail))
        case WCon{True{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{True{}, result},
            Word.adc(p, tail, Word.zero(p), True{}, True{}), tail, sub_zero(p, tail))

def not_self(+n: Nat, +word: Word(n)) -> {Word.and(n, Word.not(n, word), word) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.not(p, tail), tail), Word.zero(p), not_self(p, tail))
        case WCon{True{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.not(p, tail), tail), Word.zero(p), not_self(p, tail))

def dec_prefix(+n: Nat, +word: Word(n)) ->
  {Word.and(n, Word.not(n, word), dec(n, word)) == C.low_mask(n, C.trail(n, word)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{True{}, result},
            Word.and(p, Word.not(p, tail), dec(p, tail)), C.low_mask(p, C.trail(p, tail)), dec_prefix(p, tail))
        case WCon{True{}, tail}:
          %Equal.sym(Word(p), Word.adc(p, tail, Word.zero(p), True{}, True{}), tail, sub_zero(p, tail)) :
            {WCon{False{}, Word.and(p, Word.not(p, tail), _)} == Word.zero(1n+p) : Word(1n+p)}
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result},
            Word.and(p, Word.not(p, tail), tail), Word.zero(p), not_self(p, tail))

def word_prefix(+n: Nat, +word: Word(n)) ->
  {Word.and(n, Word.not(n, word), Word.sub(n, word, one(n))) == C.low_mask(n, C.trail(n, word)) : Word(n)}:
  %Equal.sym(Word(n), Word.sub(n, word, one(n)), dec(n, word), sub_one(n, word)) :
    {Word.and(n, Word.not(n, word), _) == C.low_mask(n, C.trail(n, word)) : Word(n)}
  dec_prefix(n, word)

def mask_prefix(+mask: U32) ->
  {U32.and(U32.not(mask), U32.sub(mask, 1)) == U32{C.low_mask(32n, C.first_row(mask))} : U32}:
  match mask:
    case U32{word}:
      Equal.cong(Word(32n), U32, result => U32{result},
        Word.and(32n, Word.not(32n, word), Word.sub(32n, word, one(32n))),
        C.low_mask(32n, C.trail(32n, word)), word_prefix(32n, word))

def clip_trail(+n: Nat, +word: Word(n)) -> {C.clip(n, C.trail(n, word)) == C.trail(n, word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{True{}, tail}: {==}
        case WCon{False{}, tail}:
          Equal.cong(Nat, Nat, result => 1n+result,
            C.clip(p, C.trail(p, tail)), C.trail(p, tail), clip_trail(p, tail))

def prefix_popcount(+row: Nat) -> {U32.popcount(U32{C.low_mask(32n, row)}) == C.clip(32n, row) : Nat}:
  match row:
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
    case 32n+p: {==}

def exact(+mask: U32) -> {U32.ctz(mask) == C.first_row(mask) : Nat}:
  match mask:
    case U32{+word}:
      %Equal.sym(U32, U32.and(U32.not(U32{word}), U32.sub(U32{word}, 1)),
        U32{C.low_mask(32n, C.trail(32n, word))}, mask_prefix(U32{word})) :
        {U32.popcount(_) == C.trail(32n, word) : Nat}
      Equal.trans(Nat, U32.popcount(U32{C.low_mask(32n, C.trail(32n, word))}),
        C.clip(32n, C.trail(32n, word)), C.trail(32n, word),
        prefix_popcount(C.trail(32n, word)), clip_trail(32n, word))

def trail_set(+n: Nat, +word: Word(n), nz: {B.nonzero(n, word) == True{} : Bool}) ->
  {C.bit(n, word, C.trail(n, word)) == True{} : Bool}:
  match n:
    case 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(nz))
    case 1n+p:
      match word:
        case WCon{True{}, tail}: {==}
        case WCon{False{}, tail}: trail_set(p, tail, nz)

def nonzero_bool(+word: Word(32n), nz: {U32.is_zero(U32{word}) == False{} : Bool}) ->
  {B.nonzero(32n, word) == True{} : Bool}:
  %B.u32_nonzero(word) : {_ == True{} : Bool}
  %Equal.sym(Bool, U32.is_zero(U32{word}), False{}, nz) : {Bool.not(_) == True{} : Bool}
  {==}

def selected(+mask: U32, nz: {U32.is_zero(mask) == False{} : Bool}) ->
  {C.cell(mask, U32.ctz(mask)) == True{} : Bool}:
  match mask:
    case U32{+word}:
      %Equal.sym(Nat, U32.ctz(U32{word}), C.trail(32n, word), exact(U32{word})) :
        {C.cell(U32{word}, _) == True{} : Bool}
      trail_set(32n, word, nonzero_bool(word, nz))

def lt_zero(row: Nat, below: {Nat.is_lt(row, 0n) == True{} : Bool}) -> Empty:
  match row:
    case 0n: A.false_true(below)
    case 1n+p: A.false_true(below)

def trail_below(+n: Nat, +word: Word(n), +row: Nat,
  below: {Nat.is_lt(row, C.trail(n, word)) == True{} : Bool}) -> {C.bit(n, word, row) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{True{}, tail}:
          Empty.absurd({C.bit(1n+p, WCon{True{}, tail}, row) == False{} : Bool}, lt_zero(row, below))
        case WCon{False{}, tail}:
          match row:
            case 0n: {==}
            case 1n+r: trail_below(p, tail, r, below)

def transport_lt(+row: Nat, left: Nat, right: Nat, eq: {left == right : Nat},
  proof: {Nat.is_lt(row, left) == True{} : Bool}) -> {Nat.is_lt(row, right) == True{} : Bool}:
  %eq : {Nat.is_lt(row, _) == True{} : Bool}
  proof

def below(+mask: U32, +row: Nat,
  proof: {Nat.is_lt(row, U32.ctz(mask)) == True{} : Bool}) -> {C.cell(mask, row) == False{} : Bool}:
  match mask:
    case U32{+word}:
      trail_below(32n, word, row, transport_lt(row, U32.ctz(U32{word}), C.trail(32n, word), exact(U32{word}), proof))
