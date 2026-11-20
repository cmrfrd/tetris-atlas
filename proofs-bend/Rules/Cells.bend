# Cell observations use a structural bit-vector read, independent of Game.full_rows.
import Base
import ../Tetris/Game.bend as G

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
