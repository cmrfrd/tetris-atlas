import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ./Algebra.bend as A

def round_trip(+column: Nat, +board: G.Board) -> {G.put_window(column, board, G.read_window(column, board)) == board : G.Board}:
  match column board:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 10n+p G.Board{a, b, c, d, e, f, g, h, i, j}: {==}

def mask_put(+column: Nat, +board: G.Board, +window: G.Window4, +mask: U32) ->
  {P.mask_board(G.put_window(column, board, window), mask) == G.put_window(column, P.mask_board(board, mask), P.mask_window(window, mask)) : G.Board}:
  match column board window:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}

def mask_read(+column: Nat, +board: G.Board, +mask: U32) ->
  {P.mask_window(G.read_window(column, board), mask) == G.read_window(column, P.mask_board(board, mask)) : G.Window4}:
  match column board:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 7n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %A.u32_and_zero(mask) :
        {P.mask_window(G.read_window(7n, G.Board{a, b, c, d, e, f, g, h, i, j}), mask) == G.Window4{U32.and(h, mask), U32.and(i, mask), U32.and(j, mask), _} : G.Window4}
      {==}
    case 8n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %A.u32_and_zero(mask) :
        {P.mask_window(G.read_window(8n, G.Board{a, b, c, d, e, f, g, h, i, j}), mask) == G.Window4{U32.and(i, mask), U32.and(j, mask), _, _} : G.Window4}
      {==}
    case 9n G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %A.u32_and_zero(mask) :
        {P.mask_window(G.read_window(9n, G.Board{a, b, c, d, e, f, g, h, i, j}), mask) == G.Window4{U32.and(j, mask), _, _, _} : G.Window4}
      {==}
    case 10n+p G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %A.u32_and_zero(mask) :
        {P.mask_window(G.read_window(10n+p, G.Board{a, b, c, d, e, f, g, h, i, j}), mask) == G.Window4{_, _, _, _} : G.Window4}
      {==}
