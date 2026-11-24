import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ./Algebra.bend as A
import ./Window.bend as W

def window_frame(+window: G.Window4, +shape: G.Shape) ->
  {P.mask_window(G.place_window(window, shape), U32.not(P.band(window, shape))) == P.mask_window(window, U32.not(P.band(window, shape))) : G.Window4}:
  match window shape:
    case G.Window4{+a, +b, +c, +d} G.Shape{+p, +q, +r, +s, +width}:
      +shift = Nat.min(Nat.min(G.distance(p, a), G.distance(q, b)), Nat.min(G.distance(r, c), G.distance(s, d)))
      +mask = U32.not(U32.shrn(4026531840, shift))
      %A.placed_frame(a, p, shift) :
        {P.mask_window(G.place_window(G.Window4{a, b, c, d}, G.Shape{p, q, r, s, width}), mask) == G.Window4{_, U32.and(b, mask), U32.and(c, mask), U32.and(d, mask)} : G.Window4}
      %A.placed_frame(b, q, shift) :
        {P.mask_window(G.place_window(G.Window4{a, b, c, d}, G.Shape{p, q, r, s, width}), mask) == G.Window4{U32.and(U32.or(a, U32.shrn(G.packed_cells(p), shift)), mask), _, U32.and(c, mask), U32.and(d, mask)} : G.Window4}
      %A.placed_frame(c, r, shift) :
        {P.mask_window(G.place_window(G.Window4{a, b, c, d}, G.Shape{p, q, r, s, width}), mask) == G.Window4{U32.and(U32.or(a, U32.shrn(G.packed_cells(p), shift)), mask), U32.and(U32.or(b, U32.shrn(G.packed_cells(q), shift)), mask), _, U32.and(d, mask)} : G.Window4}
      %A.placed_frame(d, s, shift) :
        {P.mask_window(G.place_window(G.Window4{a, b, c, d}, G.Shape{p, q, r, s, width}), mask) == G.Window4{U32.and(U32.or(a, U32.shrn(G.packed_cells(p), shift)), mask), U32.and(U32.or(b, U32.shrn(G.packed_cells(q), shift)), mask), U32.and(U32.or(c, U32.shrn(G.packed_cells(r), shift)), mask), _} : G.Window4}
      {==}

def merge_frame(+board: G.Board, +shape: G.Shape, +column: Nat) ->
  {P.mask_board(G.merge(board, shape, column), U32.not(P.merge_band(board, shape, column))) ==
    P.mask_board(board, U32.not(P.merge_band(board, shape, column))) : G.Board}:
  +window = G.read_window(column, board)
  +mask = U32.not(P.band(window, shape))
  +placed = G.place_window(window, shape)
  +masked_board = P.mask_board(board, mask)
  Equal.trans(G.Board, P.mask_board(G.merge(board, shape, column), mask),
    G.put_window(column, masked_board, P.mask_window(placed, mask)), masked_board,
    W.mask_put(column, board, placed, mask),
    Equal.trans(G.Board, G.put_window(column, masked_board, P.mask_window(placed, mask)),
      G.put_window(column, masked_board, G.read_window(column, masked_board)), masked_board,
      Equal.cong(G.Window4, G.Board, value => G.put_window(column, masked_board, value),
        P.mask_window(placed, mask), G.read_window(column, masked_board),
        Equal.trans(G.Window4, P.mask_window(placed, mask), P.mask_window(window, mask), G.read_window(column, masked_board),
          window_frame(window, shape), W.mask_read(column, board, mask))),
      W.round_trip(column, masked_board)))
