import Base
import ../Tetris/Game.bend as G
import ../Rules/Placement.bend as P
import ./Window.bend as Window
import ./Shift.bend as Shift

def or_zero(+n: Nat, +word: Word(n)) -> {Word.or(n, word, Word.zero(n)) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{False{}, result}, Word.or(p, tail, Word.zero(p)), tail, or_zero(p, tail))
        case WCon{True{}, tail}:
          Equal.cong(Word(p), Word(1n+p), result => WCon{True{}, result}, Word.or(p, tail, Word.zero(p)), tail, or_zero(p, tail))

def column_zero(+column: U32) -> {U32.or(column, 0) == column : U32}:
  match column:
    case U32{word}:
      Equal.cong(Word(32n), U32, result => U32{result}, Word.or(32n, word, Word.zero(32n)), word, or_zero(32n, word))

def board_zero(+board: G.Board) -> {P.or_board(board, G.empty()) == board : G.Board}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %column_zero(a) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{_, b, c, d, e, f, g, h, i, j} : G.Board}
      %column_zero(b) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), _, c, d, e, f, g, h, i, j} : G.Board}
      %column_zero(c) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), _, d, e, f, g, h, i, j} : G.Board}
      %column_zero(d) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), _, e, f, g, h, i, j} : G.Board}
      %column_zero(e) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), U32.or(d, 0), _, f, g, h, i, j} : G.Board}
      %column_zero(f) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), U32.or(d, 0), U32.or(e, 0), _, g, h, i, j} : G.Board}
      %column_zero(g) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), U32.or(d, 0), U32.or(e, 0), U32.or(f, 0), _, h, i, j} : G.Board}
      %column_zero(h) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), U32.or(d, 0), U32.or(e, 0), U32.or(f, 0), U32.or(g, 0), _, i, j} : G.Board}
      %column_zero(i) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), U32.or(d, 0), U32.or(e, 0), U32.or(f, 0), U32.or(g, 0), U32.or(h, 0), _, j} : G.Board}
      %column_zero(j) : {P.or_board(G.Board{a, b, c, d, e, f, g, h, i, j}, G.empty()) == G.Board{U32.or(a, 0), U32.or(b, 0), U32.or(c, 0), U32.or(d, 0), U32.or(e, 0), U32.or(f, 0), U32.or(g, 0), U32.or(h, 0), U32.or(i, 0), _} : G.Board}
      {==}

def put_or(+column: Nat, +left: G.Board, +right: G.Board, +wa: G.Window4, +wb: G.Window4) ->
  {G.put_window(column, P.or_board(left, right), P.or_window(wa, wb)) ==
    P.or_board(G.put_window(column, left, wa), G.put_window(column, right, wb)) : G.Board}:
  match column left right wa wb:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}
    case 10n+k G.Board{a, b, c, d, e, f, g, h, i, j} G.Board{p, q, r, s, t, u, v, w, x, y} G.Window4{aa, bb, cc, dd} G.Window4{pp, qq, rr, ss}: {==}

def insert_union(+column: Nat, +board: G.Board, +sprite: G.Window4) ->
  {G.put_window(column, board, P.or_window(G.read_window(column, board), sprite)) ==
    P.or_board(board, G.put_window(column, G.empty(), sprite)) : G.Board}:
  %board_zero(board) : {G.put_window(column, _, P.or_window(G.read_window(column, board), sprite)) ==
    P.or_board(board, G.put_window(column, G.empty(), sprite)) : G.Board}
  %Equal.sym(G.Board,
    G.put_window(column, P.or_board(board, G.empty()), P.or_window(G.read_window(column, board), sprite)),
    P.or_board(G.put_window(column, board, G.read_window(column, board)), G.put_window(column, G.empty(), sprite)),
    put_or(column, board, G.empty(), G.read_window(column, board), sprite)) :
    {_ == P.or_board(board, G.put_window(column, G.empty(), sprite)) : G.Board}
  %Equal.sym(G.Board, G.put_window(column, board, G.read_window(column, board)), board, Window.round_trip(column, board)) :
    {P.or_board(_, G.put_window(column, G.empty(), sprite)) == P.or_board(board, G.put_window(column, G.empty(), sprite)) : G.Board}
  {==}

def actual(+board: G.Board, +shape: G.Shape, +column: Nat) ->
  {G.merge(board, shape, column) == P.or_board(board,
    P.sprite_board(shape, column, P.landing_shift(G.read_window(column, board), shape))) : G.Board}:
  %Equal.sym(G.Window4, G.place_window(G.read_window(column, board), shape),
    P.or_window(G.read_window(column, board), P.sprite_window(shape, P.landing_shift(G.read_window(column, board), shape))),
    Shift.mapped(G.read_window(column, board), shape)) :
    {G.put_window(column, board, _) == P.or_board(board, P.sprite_board(shape, column, P.landing_shift(G.read_window(column, board), shape))) : G.Board}
  insert_union(column, board, P.sprite_window(shape, P.landing_shift(G.read_window(column, board), shape)))
