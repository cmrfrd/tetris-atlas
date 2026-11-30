# Cell observations use a structural bit-vector read, independent of Game.full_rows.
import Base
import ./Game.bend as G

# Proof-facing list view; the runtime board remains a fixed ten-column record.
def columns(board: G.Board) -> +List<U32>:
  G.Board{a,b,c,d,e,f,g,h,i,j} = board
  [a,b,c,d,e,f,g,h,i,j]

def bit(n: Nat, word: Word(n), row: Nat) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p:
      match word row:
        case WCon{head, tail} 0n: head
        case WCon{head, tail} 1n+r: bit(p, tail, r)

def cell(column: U32, row: Nat) -> Bool:
  U32{word} = column
  bit(32n, word, row)

# One contiguity result for each of the four packed physical sprite rows.
type SpriteRowRuns is Data:
  SpriteRowRuns{row28: Bool, row29: Bool, row30: Bool, row31: Bool}

# A four-lane row is contiguous exactly when no occupied lane has a later
# occupied lane with an empty lane between them.
def contiguous_row4(+a: Bool, +b: Bool, +c: Bool, +d: Bool) -> Bool:
  Bool.and(
    Bool.not(Bool.and(Bool.and(a, Bool.not(b)), Bool.or(c, d))),
    Bool.not(Bool.and(Bool.and(b, Bool.not(c)), d)))

def sprite_row_run(window: G.Window4, +row: Nat) -> Bool:
  G.Window4{a, b, c, d} = window
  contiguous_row4(cell(a, row), cell(b, row), cell(c, row), cell(d, row))

def window_row_bits(window: G.Window4, +row: Nat) -> +List<Bool>:
  G.Window4{a, b, c, d} = window
  [cell(a, row), cell(b, row), cell(c, row), cell(d, row)]

# Rows 28 through 31 are the high four physical bits of the packed sprite.
def sprite_row_runs(+window: G.Window4) -> SpriteRowRuns:
  SpriteRowRuns{sprite_row_run(window, 28n), sprite_row_run(window, 29n),
                sprite_row_run(window, 30n), sprite_row_run(window, 31n)}

def row_bits(columns: +List<U32>, +row: Nat) -> +List<Bool>:
  match columns:
    case Nil{}: Nil{}
    case Con{head, tail}: Con{cell(head, row), row_bits(tail, row)}

def row_observation(board: G.Board, +row: Nat) -> +List<Bool>:
  row_bits(columns(board), row)

# Generic list-row recognizer: skip leading false cells, consume one true run,
# then require that every remaining cell is false.
def row_all_false(+bits: +List<Bool>) -> Bool:
  match bits:
    case Nil{}: True{}
    case Con{head, tail}:
      match head:
        case False{}: row_all_false(tail)
        case True{}: False{}

def row_run_suffix(+bits: +List<Bool>) -> Bool:
  match bits:
    case Nil{}: True{}
    case Con{head, tail}:
      match head:
        case False{}: row_all_false(tail)
        case True{}: row_run_suffix(tail)

def row_at_most_one_run(+bits: +List<Bool>) -> Bool:
  match bits:
    case Nil{}: True{}
    case Con{head, tail}:
      match head:
        case False{}: row_at_most_one_run(tail)
        case True{}: row_run_suffix(tail)

def bool_append(+left: +List<Bool>, +right: +List<Bool>) -> +List<Bool>:
  List.append(&2, Bool, left, right)

def bool_zeros(+count: Nat) -> +List<Bool>:
  match count:
    case 0n: []
    case 1n+p: Con{False{}, bool_zeros(p)}

def row_zero_prefix(+count: Nat, +bits: +List<Bool>) -> +List<Bool>:
  bool_append(bool_zeros(count), bits)

def row_zero_suffix(+count: Nat, +bits: +List<Bool>) -> +List<Bool>:
  List.append(&2, Bool, bits, bool_zeros(count))

def row_take(+count: Nat, +bits: +List<Bool>) -> +List<Bool>:
  match count bits:
    case 0n _: []
    case 1n+p Nil{}: []
    case 1n+p Con{head, tail}: Con{head, row_take(p, tail)}

def full_at(board: G.Board, +row: Nat) -> Bool:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(
    cell(a, row), cell(b, row)), cell(c, row)), cell(d, row)), cell(e, row)),
    cell(f, row)), cell(g, row)), cell(h, row)), cell(i, row)), cell(j, row))

def and_fold(columns: +List<U32>, acc: U32) -> U32:
  match columns:
    case Nil{}: acc
    case Con{head, tail}: and_fold(tail, U32.and(acc, head))

def full_fold(columns: +List<U32>, +row: Nat, acc: Bool) -> Bool:
  match columns:
    case Nil{}: acc
    case Con{head, tail}: full_fold(tail, row, Bool.and(acc, cell(head, row)))

# Low row bits are kept; the selected row is deleted; higher cells shift down.
def low_mask(n: Nat, row: Nat) -> Word(n):
  match n row:
    case 0n _: WNil{}
    case 1n+p 0n: Word.zero(1n+p)
    case 1n+p 1n+r: WCon{True{}, low_mask(p, r)}

def erase(n: Nat, word: Word(n), row: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match word row:
        case WCon{head, tail} 0n: Word.shr.pad(p, tail)
        case WCon{head, tail} 1n+r: WCon{head, erase(p, tail, r)}

def erase_column(column: U32, row: Nat) -> U32:
  U32{word} = column
  U32{erase(32n, word, row)}

def erase_row(board: G.Board, +row: Nat) -> G.Board:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  G.Board{erase_column(a, row), erase_column(b, row), erase_column(c, row),
    erase_column(d, row), erase_column(e, row), erase_column(f, row),
    erase_column(g, row), erase_column(h, row), erase_column(i, row), erase_column(j, row)}

def weight(bit: Bool) -> Nat:
  match bit:
    case False{}: 0n
    case True{}: 1n

# Physical cell count. This deliberately does not assume correctness of Base's
# optimized SWAR U32.popcount in order to reason about arbitrary columns.
def count(n: Nat, word: Word(n)) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      match word:
        case WCon{False{}, tail}: count(p, tail)
        case WCon{True{}, tail}: 1n+count(p, tail)

def column_count(column: U32) -> Nat:
  U32{word} = column
  count(32n, word)

def total(board: G.Board) -> Nat:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  Nat.add(column_count(a), Nat.add(column_count(b), Nat.add(column_count(c), Nat.add(column_count(d), Nat.add(column_count(e), Nat.add(column_count(f), Nat.add(column_count(g), Nat.add(column_count(h), Nat.add(column_count(i), Nat.add(column_count(j), 0n))))))))))

def clip(n: Nat, row: Nat) -> Nat:
  match n row:
    case 0n _: 0n
    case 1n+p 0n: 0n
    case 1n+p 1n+r: 1n+clip(p, r)

# Index of the lowest occupied cell, or the word width if it is empty.
def trail(n: Nat, word: Word(n)) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      match word:
        case WCon{False{}, tail}: 1n+trail(p, tail)
        case WCon{True{}, tail}: 0n

def first_row(mask: U32) -> Nat:
  U32{word} = mask
  trail(32n, word)

# Stable compaction: inspect every original row once, retaining unmasked cells.
# No Game.clear, ctz or bitwise splice is used in this specification.
def filter(+n: Nat, word: Word(n), mask: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match word mask:
        case WCon{head, tail} WCon{False{}, rest}: WCon{head, filter(p, tail, rest)}
        case WCon{head, tail} WCon{True{}, rest}: Word.shr.pad(p, filter(p, tail, rest))

def filter_column(column: U32, mask: U32) -> U32:
  U32{word} = column
  U32{rows} = mask
  U32{filter(32n, word, rows)}

def filter_board(board: G.Board, +mask: U32) -> G.Board:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  G.Board{filter_column(a, mask), filter_column(b, mask), filter_column(c, mask),
    filter_column(d, mask), filter_column(e, mask), filter_column(f, mask),
    filter_column(g, mask), filter_column(h, mask), filter_column(i, mask), filter_column(j, mask)}

def height_cons(head: Bool, tail_height: Nat) -> Nat:
  match tail_height:
    case 0n: weight(head)
    case 1n+p: 2n+p

# One plus the highest occupied row, or zero when all bits are empty.
def height(n: Nat, word: Word(n)) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      match word:
        case WCon{head, tail}: height_cons(head, height(p, tail))

def column_height(column: U32) -> Nat:
  U32{word} = column
  height(32n, word)

def window_total(window: G.Window4) -> Nat:
  G.Window4{a, b, c, d} = window
  Nat.add(column_count(a), Nat.add(column_count(b), Nat.add(column_count(c), Nat.add(column_count(d), 0n))))

type ColumnPair is Data:
  ColumnPair{left: U32, right: U32}

def lefts(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{left,lefts(tail)}

def rights(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{right,rights(tail)}

def unions(pairs: +List<ColumnPair>) -> +List<U32>:
  match pairs:
    case Nil{}: []
    case Con{ColumnPair{left,right},tail}: Con{U32.or(left,right),unions(tail)}

def boards(before: G.Board, added: G.Board) -> +List<ColumnPair>:
  G.Board{a,b,c,d,e,f,g,h,i,j} = before
  G.Board{p,q,r,s,t,u,v,w,x,y} = added
  [ColumnPair{a,p},ColumnPair{b,q},ColumnPair{c,r},ColumnPair{d,s},ColumnPair{e,t},
   ColumnPair{f,u},ColumnPair{g,v},ColumnPair{h,w},ColumnPair{i,x},ColumnPair{j,y}]
