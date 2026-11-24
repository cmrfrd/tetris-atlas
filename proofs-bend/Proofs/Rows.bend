import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C

def bit_and(+n: Nat, +a: Word(n), +b: Word(n), +row: Nat) ->
  {C.bit(n, Word.and(n, a, b), row) == Bool.and(C.bit(n, a, row), C.bit(n, b, row)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b row:
        case WCon{ah, at} WCon{bh, bt} 0n: {==}
        case WCon{ah, at} WCon{bh, bt} 1n+r: bit_and(p, at, bt, r)

def cell_and(+a: U32, +b: U32, +row: Nat) ->
  {C.cell(U32.and(a, b), row) == Bool.and(C.cell(a, row), C.cell(b, row)) : Bool}:
  match a b:
    case U32{aw} U32{bw}: bit_and(32n, aw, bw, row)

def chain(+columns: +List<U32>, +acc: U32, +row: Nat) ->
  {C.cell(C.and_fold(columns, acc), row) == C.full_fold(columns, row, C.cell(acc, row)) : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(Bool,
        C.cell(C.and_fold(tail, U32.and(acc, head)), row),
        C.full_fold(tail, row, C.cell(U32.and(acc, head), row)),
        C.full_fold(tail, row, Bool.and(C.cell(acc, row), C.cell(head, row))),
        chain(tail, U32.and(acc, head), row),
        Equal.cong(Bool, Bool, flag => C.full_fold(tail, row, flag),
          C.cell(U32.and(acc, head), row), Bool.and(C.cell(acc, row), C.cell(head, row)), cell_and(acc, head, row)))

def exact(board: G.Board, row: Nat) ->
  {C.cell(G.full_rows(board), row) == C.full_at(board, row) : Bool}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      chain([b, c, d, e, f, g, h, i, j], a, row)
