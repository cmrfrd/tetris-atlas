import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Occupancy.bend as O
import ../Rules/Solid.bend as S
import ./Arithmetic.bend as A
import ./Collapse.bend as Collapse
import ./Potential.bend as Potential
import ./Mask.bend as Mask

# Lists here are induction scaffolding only; the executable board stays fixed-size.
def or_fold(columns: +List<U32>, acc: U32) -> U32:
  match columns:
    case Nil{}: acc
    case Con{head,tail}: or_fold(tail,U32.or(acc,head))

def at_fold(columns: +List<U32>, +row: Nat, acc: Bool) -> Bool:
  match columns:
    case Nil{}: acc
    case Con{head,tail}: at_fold(tail,row,Bool.or(acc,C.cell(head,row)))

def bit_or(+n: Nat, +a: Word(n), +b: Word(n), +row: Nat) ->
  {C.bit(n, Word.or(n, a, b), row) == Bool.or(C.bit(n, a, row), C.bit(n, b, row)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b row:
        case WCon{ah, at} WCon{bh, bt} 0n: {==}
        case WCon{ah, at} WCon{bh, bt} 1n+r: bit_or(p, at, bt, r)

def cell_or(+a: U32, +b: U32, +row: Nat) ->
  {C.cell(U32.or(a, b), row) == Bool.or(C.cell(a, row), C.cell(b, row)) : Bool}:
  match a b:
    case U32{aw} U32{bw}: bit_or(32n, aw, bw, row)

def chain(+columns: +List<U32>, +acc: U32, +row: Nat) ->
  {C.cell(or_fold(columns, acc), row) == at_fold(columns, row, C.cell(acc, row)) : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(Bool,
        C.cell(or_fold(tail, U32.or(acc, head)), row),
        at_fold(tail, row, C.cell(U32.or(acc, head), row)),
        at_fold(tail, row, Bool.or(C.cell(acc, row), C.cell(head, row))),
        chain(tail, U32.or(acc, head), row),
        Equal.cong(Bool, Bool, flag => at_fold(tail, row, flag),
          C.cell(U32.or(acc, head), row), Bool.or(C.cell(acc, row), C.cell(head, row)), cell_or(acc, head, row)))

def exact(board: G.Board, row: Nat) ->
  {C.cell(O.rows(board), row) == O.at(board, row) : Bool}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      chain([b, c, d, e, f, g, h, i, j], a, row)

def fold_collapse(+columns: +List<U32>, +acc: U32, +row: Nat) ->
  {G.collapse_col(or_fold(columns, acc), U32.sub(U32.shln(1, row), 1)) ==
    or_fold(Mask.collapse_columns(columns, row), G.collapse_col(acc, U32.sub(U32.shln(1, row), 1))) : U32}:
  match columns:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(U32,
        G.collapse_col(or_fold(tail, U32.or(acc, head)), U32.sub(U32.shln(1, row), 1)),
        or_fold(Mask.collapse_columns(tail, row), G.collapse_col(U32.or(acc, head), U32.sub(U32.shln(1, row), 1))),
        or_fold(Mask.collapse_columns(tail, row), U32.or(G.collapse_col(acc, U32.sub(U32.shln(1, row), 1)), G.collapse_col(head, U32.sub(U32.shln(1, row), 1)))),
        fold_collapse(tail, U32.or(acc, head), row),
        Equal.cong(U32, U32, result => or_fold(Mask.collapse_columns(tail, row), result),
          G.collapse_col(U32.or(acc, head), U32.sub(U32.shln(1, row), 1)),
          U32.or(G.collapse_col(acc, U32.sub(U32.shln(1, row), 1)), G.collapse_col(head, U32.sub(U32.shln(1, row), 1))), Potential.collapse_or(acc, head, row)))

def collapsed(+board: G.Board, +row: Nat) ->
  {O.rows(G.collapse(board, U32.sub(U32.shln(1, row), 1))) ==
    G.collapse_col(O.rows(board), U32.sub(U32.shln(1, row), 1)) : U32}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      Equal.sym(U32,
        G.collapse_col(or_fold([b, c, d, e, f, g, h, i, j], a), U32.sub(U32.shln(1, row), 1)),
        or_fold(Mask.collapse_columns([b, c, d, e, f, g, h, i, j], row), G.collapse_col(a, U32.sub(U32.shln(1, row), 1))),
        fold_collapse([b, c, d, e, f, g, h, i, j], a, row))


# Zero extension does not create a set bit or a gap above a prefix.
def zero_pad(+n: Nat, +word: Word(n), zero: {S.zero_bits(n,word) == True{} : Bool}) ->
  {S.zero_bits(1n+n,Word.shr.pad(n,word)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: zero_pad(p,tail,zero)
        case WCon{True{},tail}:
          Empty.absurd({S.zero_bits(2n+p,Word.shr.pad(1n+p,WCon{True{},tail})) == True{} : Bool},A.false_true(zero))

def zero_prefix(+n: Nat, +word: Word(n), zero: {S.zero_bits(n,word) == True{} : Bool}) ->
  {S.prefix_bits(n,word) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: zero
        case WCon{True{},tail}:
          Empty.absurd({S.prefix_bits(1n+p,WCon{True{},tail}) == True{} : Bool},A.false_true(zero))

def prefix_pad(+n: Nat, +word: Word(n), prefix: {S.prefix_bits(n,word) == True{} : Bool}) ->
  {S.prefix_bits(1n+n,Word.shr.pad(n,word)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: zero_pad(p,tail,prefix)
        case WCon{True{},tail}: prefix_pad(p,tail,prefix)

def zero_erase(+n: Nat, +word: Word(n), +row: Nat, zero: {S.zero_bits(n,word) == True{} : Bool}) ->
  {S.zero_bits(n,C.erase(n,word,row)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word row:
        case WCon{False{},tail} 0n: zero_pad(p,tail,zero)
        case WCon{False{},tail} 1n+r: zero_erase(p,tail,r,zero)
        case WCon{True{},tail} r:
          Empty.absurd({S.zero_bits(1n+p,C.erase(1n+p,WCon{True{},tail},r)) == True{} : Bool},A.false_true(zero))

def prefix_erase(+n: Nat, +word: Word(n), +row: Nat, prefix: {S.prefix_bits(n,word) == True{} : Bool}) ->
  {S.prefix_bits(n,C.erase(n,word,row)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word row:
        case WCon{False{},tail} 0n:
          prefix_pad(p,tail,zero_prefix(p,tail,prefix))
        case WCon{True{},tail} 0n: prefix_pad(p,tail,prefix)
        case WCon{False{},tail} 1n+r: zero_erase(p,tail,r,prefix)
        case WCon{True{},tail} 1n+r: prefix_erase(p,tail,r,prefix)

def column_prefix(+column: U32, +row: Nat, prefix: {S.column_prefix(column) == True{} : Bool}) ->
  {S.column_prefix(G.collapse_col(column,U32.sub(U32.shln(1,row),1))) == True{} : Bool}:
  match column:
    case U32{+word}:
      %Equal.sym(U32,G.collapse_col(U32{word},U32.sub(U32.shln(1,row),1)),C.erase_column(U32{word},row),Collapse.column_exact(U32{word},row)) :
        {S.column_prefix(_) == True{} : Bool}
      prefix_erase(32n,word,row,prefix)

def packed_collapse(+board: G.Board, +row: Nat, packed: {O.packed(board) == True{} : Bool}) ->
  {O.packed(G.collapse(board,U32.sub(U32.shln(1,row),1))) == True{} : Bool}:
  %Equal.sym(U32,O.rows(G.collapse(board,U32.sub(U32.shln(1,row),1))),
    G.collapse_col(O.rows(board),U32.sub(U32.shln(1,row),1)),collapsed(board,row)) :
    {S.column_prefix(_) == True{} : Bool}
  column_prefix(O.rows(board),row,packed)

def packed_clear(fuel: Nat, +mask: U32, +board: G.Board, +count: Nat, done: Bool,
  packed: {O.packed(board) == True{} : Bool}) ->
  {O.packed(O.result(G.clear(fuel,mask,board,count,done))) == True{} : Bool}:
  match fuel done:
    case 0n _: packed
    case 1n+p True{}: packed
    case 1n+p False{}:
      +keep = U32.sub(U32.shln(1,U32.ctz(mask)),1)
      +next = G.collapse_col(mask,keep)
      packed_clear(p,next,G.collapse(board,keep),1n+count,U32.is_zero(next),packed_collapse(board,U32.ctz(mask),packed))
