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
