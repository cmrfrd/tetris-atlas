import Base
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Bits.bend as Bits

# The retained index of the input row in stable compaction.
def rank(n: Nat, mask: Word(n), row: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      match mask:
        case WCon{False{}, tail}:
          match row:
            case 0n: 0n
            case 1n+r: 1n+rank(p, tail, r)
        case WCon{True{}, tail}:
          match row:
            case 0n: 0n
            case 1n+r: rank(p, tail, r)

# Padding a word at the high end leaves every low-index bit unchanged.
def pad_bit(+n: Nat, +word: Word(n), +row: Nat) ->
  {C.bit(1n+n, Word.shr.pad(n, word), row) == C.bit(n, word, row) : Bool}:
  match n:
    case 0n:
      match word:
        case WNil{}:
          match row:
            case 0n: {==}
            case 1n+r: {==}
    case 1n+p:
      match word:
        case WCon{head, tail}:
          match row:
            case 0n: {==}
            case 1n+r: pad_bit(p, tail, r)

def drop_head_bit(+n: Nat, +head: Bool, +tail: Word(n), +row: Nat) ->
  {C.bit(1n+n, WCon{head, tail}, 1n+row) == C.bit(n, tail, row) : Bool}:
  match n tail row:
    case 0n WNil{} 0n: {==}
    case 0n WNil{} 1n+r: {==}
    case 1n+p WCon{tail_head, tail_tail} 0n: {==}
    case 1n+p WCon{tail_head, tail_tail} 1n+r: {==}

def shift_one_cell(+column: U32, +row: Nat) ->
  {C.cell(U32.shr(column), row) == C.cell(column, 1n+row) : Bool}:
  match column:
    case U32{+bits}:
      match bits:
        case WCon{head, tail}:
          +shifted = pad_bit(31n, tail, row)
          +source = drop_head_bit(31n, head, tail, row)
          Equal.trans(Bool,
            C.cell(U32.shr(U32{WCon{head, tail}}), row),
            C.bit(31n, tail, row),
            C.cell(U32{WCon{head, tail}}, 1n+row),
            shifted,
            Equal.sym(Bool, C.cell(U32{WCon{head, tail}}, 1n+row),
              C.bit(31n, tail, row), source))

def shrn_cell_index(+column: U32, +shift: Nat, +row: Nat) ->
  {C.cell(U32.shrn(column, shift), row) == C.cell(column, Nat.add(row, shift)) : Bool}:
  match shift:
    case 0n:
      Equal.cong(Nat, Bool, index => C.cell(column, index), row, Nat.add(row, 0n),
        Equal.sym(Nat, Nat.add(row, 0n), row, A.add_zero(row)))
    case 1n+p:
      +first = shift_one_cell(U32.shrn(column, p), row)
      +rest = shrn_cell_index(column, p, 1n+row)
      +indices = A.add_succ(row, p)
      +transport = Equal.cong(Nat, Bool, index => C.cell(column, index),
        Nat.add(1n+row, p), Nat.add(row, 1n+p),
        Equal.sym(Nat, Nat.add(row, 1n+p), Nat.add(1n+row, p), indices))
      Equal.trans(Bool,
        C.cell(U32.shrn(column, 1n+p), row),
        C.cell(U32.shrn(column, p), 1n+row),
        C.cell(column, Nat.add(row, 1n+p)),
        first, Equal.trans(Bool,
          C.cell(U32.shrn(column, p), 1n+row),
          C.cell(column, Nat.add(1n+row, p)),
          C.cell(column, Nat.add(row, 1n+p)),
          rest, transport))

# The retained index and the number of removed rows below it partition its
# original index.
def count_zero(+n: Nat) ->
  {C.count(n, Word.zero(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p: count_zero(p)

def rank_count(+n: Nat, +mask: Word(n), +row: Nat,
  within: {Nat.is_lt(row, n) == True{} : Bool}) ->
  {Nat.add(rank(n, mask, row),
    C.count(n, Word.and(n, mask, C.low_mask(n, row)))) == row : Nat}:
  match n:
    case 0n:
      match mask:
        case WNil{}:
          match row:
            case 0n: {==}
            case 1n+r:
              Empty.absurd({0n == 1n+r : Nat}, A.false_true(within))
    case 1n+p:
      match mask:
        case WCon{False{}, tail}:
          match row:
            case 0n:
              Equal.trans(Nat,
                C.count(p, Word.and(p, tail, Word.zero(p))),
                C.count(p, Word.zero(p)), 0n,
                Equal.cong(Word(p), Nat, value => C.count(p, value),
                  Word.and(p, tail, Word.zero(p)), Word.zero(p),
                  Bits.and_zero_right(p, tail)),
                count_zero(p))
            case 1n+r:
              Equal.cong(Nat, Nat, value => 1n+value,
                Nat.add(rank(p, tail, r),
                  C.count(p, Word.and(p, tail, C.low_mask(p, r)))),
                r, rank_count(p, tail, r, within))
        case WCon{True{}, tail}:
          match row:
            case 0n:
              Equal.trans(Nat,
                C.count(p, Word.and(p, tail, Word.zero(p))),
                C.count(p, Word.zero(p)), 0n,
                Equal.cong(Word(p), Nat, value => C.count(p, value),
                  Word.and(p, tail, Word.zero(p)), Word.zero(p),
                  Bits.and_zero_right(p, tail)),
                count_zero(p))
            case 1n+r:
              Equal.trans(Nat,
                Nat.add(rank(p, tail, r),
                  1n+C.count(p, Word.and(p, tail, C.low_mask(p, r)))),
                1n+Nat.add(rank(p, tail, r),
                  C.count(p, Word.and(p, tail, C.low_mask(p, r)))),
                1n+r,
                A.add_succ(rank(p, tail, r),
                  C.count(p, Word.and(p, tail, C.low_mask(p, r)))),
                Equal.cong(Nat, Nat, value => 1n+value,
                  Nat.add(rank(p, tail, r),
                    C.count(p, Word.and(p, tail, C.low_mask(p, r)))),
                  r, rank_count(p, tail, r, within)))

# A retained row's source bit appears at its stable-compaction rank.
def rank_bit(+n: Nat, +word: Word(n), +mask: Word(n), +row: Nat,
  within: {Nat.is_lt(row, n) == True{} : Bool},
  retained: {C.bit(n, mask, row) == False{} : Bool}) ->
  {C.bit(n, C.filter(n, word, mask), rank(n, mask, row)) ==
    C.bit(n, word, row) : Bool}:
  match n:
    case 0n:
      match word mask:
        case WNil{} WNil{}:
          match row:
            case 0n: {==}
            case 1n+r: {==}
    case 1n+p:
      match word:
        case WCon{head, tail}:
          match mask:
            case WCon{False{}, rest}:
              match row:
                case 0n: {==}
                case 1n+r: rank_bit(p, tail, rest, r, within, retained)
            case WCon{True{}, rest}:
              match row:
                case 0n:
                  Empty.absurd(
                    {C.bit(1n+p, Word.shr.pad(p, C.filter(p, tail, rest)), 0n) == head : Bool},
                    A.false_true(Equal.sym(Bool, True{}, False{}, retained)))
                case 1n+r:
                  Equal.trans(Bool,
                    C.bit(1n+p,
                      C.filter(1n+p, WCon{head, tail}, WCon{True{}, rest}),
                      rank(p, rest, r)),
                    C.bit(p, C.filter(p, tail, rest), rank(p, rest, r)),
                    C.bit(p, tail, r),
                    pad_bit(p, C.filter(p, tail, rest), rank(p, rest, r)),
                    rank_bit(p, tail, rest, r, within, retained))

# If every selected bit is strictly below row, compaction places row at
# row minus the total number of selected bits.
def exact(+n: Nat, +word: Word(n), +mask: Word(n), +row: Nat,
  +within: {Nat.is_lt(row, n) == True{} : Bool},
  +retained: {C.bit(n, mask, row) == False{} : Bool},
  +below: {C.count(n, mask) ==
    C.count(n, Word.and(n, mask, C.low_mask(n, row))) : Nat}) ->
  {C.bit(n, C.filter(n, word, mask),
    Nat.sub(row, C.count(n, mask))) == C.bit(n, word, row) : Bool}:
  +index = rank(n, mask, row)
  +removed = C.count(n, Word.and(n, mask, C.low_mask(n, row)))
  +row_equation = Equal.sym(Nat, Nat.add(index, removed), row,
    rank_count(n, mask, row, within))
  +index_equation = Equal.trans(Nat,
    Nat.sub(row, C.count(n, mask)),
    Nat.sub(Nat.add(index, removed), C.count(n, mask)),
    Nat.sub(Nat.add(index, removed), removed),
    Equal.cong(Nat, Nat, value => Nat.sub(value, C.count(n, mask)),
      row, Nat.add(index, removed), row_equation),
    Equal.cong(Nat, Nat, value => Nat.sub(Nat.add(index, removed), value),
      C.count(n, mask), removed, below))
  +index_exact = Equal.trans(Nat,
    Nat.sub(row, C.count(n, mask)),
    Nat.sub(Nat.add(index, removed), removed), index,
    index_equation, A.subtract_added(index, removed))
  +bit_index = Equal.cong(Nat, Bool,
    value => C.bit(n, C.filter(n, word, mask), value),
    Nat.sub(row, C.count(n, mask)),
    index, index_exact)
  Equal.trans(Bool,
    C.bit(n, C.filter(n, word, mask), Nat.sub(row, C.count(n, mask))),
    C.bit(n, C.filter(n, word, mask), index),
    C.bit(n, word, row),
    bit_index,
    rank_bit(n, word, mask, row, within, retained))
