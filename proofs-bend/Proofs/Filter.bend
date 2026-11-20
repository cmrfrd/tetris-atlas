import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ./Collapse.bend as Collapse
import ./Scan.bend as Scan

def zero(+n: Nat, +word: Word(n)) -> {C.filter(n, word, Word.zero(n)) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{head, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{head, result}, C.filter(p, tail, Word.zero(p)), tail, zero(p, tail))

def pad(+n: Nat, +word: Word(n), +mask: Word(n)) ->
  {C.filter(1n+n, Word.shr.pad(n, word), Word.shr.pad(n, mask)) == Word.shr.pad(n, C.filter(n, word, mask)) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word mask:
        case WCon{head, tail} WCon{False{}, rest}:
          Equal.cong(Word(1n+p), Word(2n+p), result => WCon{head, result},
            C.filter(1n+p, Word.shr.pad(p, tail), Word.shr.pad(p, rest)), Word.shr.pad(p, C.filter(p, tail, rest)), pad(p, tail, rest))
        case WCon{head, tail} WCon{True{}, rest}:
          Equal.cong(Word(1n+p), Word(2n+p), result => Word.shr.pad(1n+p, result),
            C.filter(1n+p, Word.shr.pad(p, tail), Word.shr.pad(p, rest)), Word.shr.pad(p, C.filter(p, tail, rest)), pad(p, tail, rest))

def step(+n: Nat, +word: Word(n), +mask: Word(n)) ->
  {C.filter(n, word, mask) == C.filter(n, C.erase(n, word, C.trail(n, mask)), C.erase(n, mask, C.trail(n, mask))) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word mask:
        case WCon{head, tail} WCon{True{}, rest}:
          Equal.sym(Word(1n+p), C.filter(1n+p, Word.shr.pad(p, tail), Word.shr.pad(p, rest)),
            Word.shr.pad(p, C.filter(p, tail, rest)), pad(p, tail, rest))
        case WCon{head, tail} WCon{False{}, rest}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{head, result}, C.filter(p, tail, rest),
            C.filter(p, C.erase(p, tail, C.trail(p, rest)), C.erase(p, rest, C.trail(p, rest))), step(p, tail, rest))

def column_zero(+column: U32) -> {C.filter_column(column, 0) == column : U32}:
  match column:
    case U32{word}:
      Equal.cong(Word(32n), U32, result => U32{result}, C.filter(32n, word, Word.zero(32n)), word, zero(32n, word))

def column_step(+column: U32, +mask: U32) ->
  {C.filter_column(column, mask) ==
    C.filter_column(G.collapse_col(column, U32.sub(U32.shln(1, U32.ctz(mask)), 1)),
      G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1))) : U32}:
  match column mask:
    case U32{+word} U32{+rows}:
      %Equal.sym(U32, G.collapse_col(U32{word}, U32.sub(U32.shln(1, U32.ctz(U32{rows})), 1)),
        C.erase_column(U32{word}, U32.ctz(U32{rows})), Collapse.column_exact(U32{word}, U32.ctz(U32{rows}))) :
        {C.filter_column(U32{word}, U32{rows}) == C.filter_column(_, G.collapse_col(U32{rows}, U32.sub(U32.shln(1, U32.ctz(U32{rows})), 1))) : U32}
      %Equal.sym(U32, G.collapse_col(U32{rows}, U32.sub(U32.shln(1, U32.ctz(U32{rows})), 1)),
        C.erase_column(U32{rows}, U32.ctz(U32{rows})), Collapse.column_exact(U32{rows}, U32.ctz(U32{rows}))) :
        {C.filter_column(U32{word}, U32{rows}) == C.filter_column(C.erase_column(U32{word}, U32.ctz(U32{rows})), _) : U32}
      %Equal.sym(Nat, U32.ctz(U32{rows}), C.trail(32n, rows), Scan.exact(U32{rows})) :
        {C.filter_column(U32{word}, U32{rows}) == C.filter_column(C.erase_column(U32{word}, _), C.erase_column(U32{rows}, _)) : U32}
      Equal.cong(Word(32n), U32, result => U32{result}, C.filter(32n, word, rows),
        C.filter(32n, C.erase(32n, word, C.trail(32n, rows)), C.erase(32n, rows, C.trail(32n, rows))), step(32n, word, rows))

def board_zero(+board: G.Board) -> {C.filter_board(board, 0) == board : G.Board}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %column_zero(a) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{_, b, c, d, e, f, g, h, i, j} : G.Board}
      %column_zero(b) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), _, c, d, e, f, g, h, i, j} : G.Board}
      %column_zero(c) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), _, d, e, f, g, h, i, j} : G.Board}
      %column_zero(d) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), _, e, f, g, h, i, j} : G.Board}
      %column_zero(e) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), C.filter_column(d, 0), _, f, g, h, i, j} : G.Board}
      %column_zero(f) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), C.filter_column(d, 0), C.filter_column(e, 0), _, g, h, i, j} : G.Board}
      %column_zero(g) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), C.filter_column(d, 0), C.filter_column(e, 0), C.filter_column(f, 0), _, h, i, j} : G.Board}
      %column_zero(h) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), C.filter_column(d, 0), C.filter_column(e, 0), C.filter_column(f, 0), C.filter_column(g, 0), _, i, j} : G.Board}
      %column_zero(i) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), C.filter_column(d, 0), C.filter_column(e, 0), C.filter_column(f, 0), C.filter_column(g, 0), C.filter_column(h, 0), _, j} : G.Board}
      %column_zero(j) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, 0) == G.Board{C.filter_column(a, 0), C.filter_column(b, 0), C.filter_column(c, 0), C.filter_column(d, 0), C.filter_column(e, 0), C.filter_column(f, 0), C.filter_column(g, 0), C.filter_column(h, 0), C.filter_column(i, 0), _} : G.Board}
      {==}

def board_step(+board: G.Board, +mask: U32) ->
  {C.filter_board(board, mask) == C.filter_board(G.collapse(board, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1))) : G.Board}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      +keep = U32.sub(U32.shln(1, U32.ctz(mask)), 1)
      +next = G.collapse_col(mask, keep)
      %column_step(a, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{_, C.filter_column(G.collapse_col(b, keep), next), C.filter_column(G.collapse_col(c, keep), next), C.filter_column(G.collapse_col(d, keep), next), C.filter_column(G.collapse_col(e, keep), next), C.filter_column(G.collapse_col(f, keep), next), C.filter_column(G.collapse_col(g, keep), next), C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(b, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), _, C.filter_column(G.collapse_col(c, keep), next), C.filter_column(G.collapse_col(d, keep), next), C.filter_column(G.collapse_col(e, keep), next), C.filter_column(G.collapse_col(f, keep), next), C.filter_column(G.collapse_col(g, keep), next), C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(c, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), _, C.filter_column(G.collapse_col(d, keep), next), C.filter_column(G.collapse_col(e, keep), next), C.filter_column(G.collapse_col(f, keep), next), C.filter_column(G.collapse_col(g, keep), next), C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(d, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), _, C.filter_column(G.collapse_col(e, keep), next), C.filter_column(G.collapse_col(f, keep), next), C.filter_column(G.collapse_col(g, keep), next), C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(e, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), C.filter_column(d, mask), _, C.filter_column(G.collapse_col(f, keep), next), C.filter_column(G.collapse_col(g, keep), next), C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(f, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), C.filter_column(d, mask), C.filter_column(e, mask), _, C.filter_column(G.collapse_col(g, keep), next), C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(g, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), C.filter_column(d, mask), C.filter_column(e, mask), C.filter_column(f, mask), _, C.filter_column(G.collapse_col(h, keep), next), C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(h, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), C.filter_column(d, mask), C.filter_column(e, mask), C.filter_column(f, mask), C.filter_column(g, mask), _, C.filter_column(G.collapse_col(i, keep), next), C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(i, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), C.filter_column(d, mask), C.filter_column(e, mask), C.filter_column(f, mask), C.filter_column(g, mask), C.filter_column(h, mask), _, C.filter_column(G.collapse_col(j, keep), next)} : G.Board}
      %column_step(j, mask) :
        {C.filter_board(G.Board{a, b, c, d, e, f, g, h, i, j}, mask) == G.Board{C.filter_column(a, mask), C.filter_column(b, mask), C.filter_column(c, mask), C.filter_column(d, mask), C.filter_column(e, mask), C.filter_column(f, mask), C.filter_column(g, mask), C.filter_column(h, mask), C.filter_column(i, mask), _} : G.Board}
      {==}
