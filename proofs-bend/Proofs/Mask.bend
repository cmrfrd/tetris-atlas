import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ./Collapse.bend as Collapse

def pad_and(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {Word.shr.pad(n, Word.and(n, a, b)) == Word.and(1n+n, Word.shr.pad(n, a), Word.shr.pad(n, b)) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{ah, at} WCon{bh, bt}:
          Equal.cong(Word(1n+p), Word(2n+p), result => WCon{Bool.and(ah, bh), result},
            Word.shr.pad(p, Word.and(p, at, bt)), Word.and(1n+p, Word.shr.pad(p, at), Word.shr.pad(p, bt)), pad_and(p, at, bt))

def erase_and(+n: Nat, +a: Word(n), +b: Word(n), +row: Nat) ->
  {C.erase(n, Word.and(n, a, b), row) == Word.and(n, C.erase(n, a, row), C.erase(n, b, row)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b row:
        case WCon{ah, at} WCon{bh, bt} 0n: pad_and(p, at, bt)
        case WCon{ah, at} WCon{bh, bt} 1n+r:
          Equal.cong(Word(p), Word(1n+p), result => WCon{Bool.and(ah, bh), result},
            C.erase(p, Word.and(p, at, bt), r), Word.and(p, C.erase(p, at, r), C.erase(p, bt, r)), erase_and(p, at, bt, r))

def erase_column_and(+a: U32, +b: U32, +row: Nat) ->
  {C.erase_column(U32.and(a, b), row) == U32.and(C.erase_column(a, row), C.erase_column(b, row)) : U32}:
  match a b:
    case U32{aw} U32{bw}:
      Equal.cong(Word(32n), U32, result => U32{result},
        C.erase(32n, Word.and(32n, aw, bw), row), Word.and(32n, C.erase(32n, aw, row), C.erase(32n, bw, row)), erase_and(32n, aw, bw, row))

def collapse_and(+a: U32, +b: U32, +row: Nat) ->
  {G.collapse_col(U32.and(a, b), U32.sub(U32.shln(1, row), 1)) ==
    U32.and(G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1))) : U32}:
  %Equal.sym(U32, G.collapse_col(U32.and(a, b), U32.sub(U32.shln(1, row), 1)),
    C.erase_column(U32.and(a, b), row), Collapse.column_exact(U32.and(a, b), row)) :
    {_ == U32.and(G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1))) : U32}
  %Equal.sym(U32, G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), C.erase_column(a, row), Collapse.column_exact(a, row)) :
    {C.erase_column(U32.and(a, b), row) == U32.and(_, G.collapse_col(b, U32.sub(U32.shln(1, row), 1))) : U32}
  %Equal.sym(U32, G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), C.erase_column(b, row), Collapse.column_exact(b, row)) :
    {C.erase_column(U32.and(a, b), row) == U32.and(C.erase_column(a, row), _) : U32}
  erase_column_and(a, b, row)

def collapse_columns(columns: +List<U32>, +row: Nat) -> +List<U32>:
  match columns:
    case Nil{}: Nil{}
    case Con{head, tail}:
      Con{G.collapse_col(head, U32.sub(U32.shln(1, row), 1)), collapse_columns(tail, row)}

def fold_collapse(+columns: +List<U32>, +acc: U32, +row: Nat) ->
  {G.collapse_col(C.and_fold(columns, acc), U32.sub(U32.shln(1, row), 1)) ==
    C.and_fold(collapse_columns(columns, row), G.collapse_col(acc, U32.sub(U32.shln(1, row), 1))) : U32}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(U32,
        G.collapse_col(C.and_fold(tail, U32.and(acc, head)), U32.sub(U32.shln(1, row), 1)),
        C.and_fold(collapse_columns(tail, row), G.collapse_col(U32.and(acc, head), U32.sub(U32.shln(1, row), 1))),
        C.and_fold(collapse_columns(tail, row), U32.and(G.collapse_col(acc, U32.sub(U32.shln(1, row), 1)), G.collapse_col(head, U32.sub(U32.shln(1, row), 1)))),
        fold_collapse(tail, U32.and(acc, head), row),
        Equal.cong(U32, U32, result => C.and_fold(collapse_columns(tail, row), result),
          G.collapse_col(U32.and(acc, head), U32.sub(U32.shln(1, row), 1)),
          U32.and(G.collapse_col(acc, U32.sub(U32.shln(1, row), 1)), G.collapse_col(head, U32.sub(U32.shln(1, row), 1))), collapse_and(acc, head, row)))

def synchronized(+board: G.Board, +row: Nat) ->
  {G.full_rows(G.collapse(board, U32.sub(U32.shln(1, row), 1))) ==
    G.collapse_col(G.full_rows(board), U32.sub(U32.shln(1, row), 1)) : U32}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      Equal.sym(U32,
        G.collapse_col(C.and_fold([b, c, d, e, f, g, h, i, j], a), U32.sub(U32.shln(1, row), 1)),
        C.and_fold(collapse_columns([b, c, d, e, f, g, h, i, j], row), G.collapse_col(a, U32.sub(U32.shln(1, row), 1))),
        fold_collapse([b, c, d, e, f, g, h, i, j], a, row))
