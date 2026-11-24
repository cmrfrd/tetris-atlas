import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as P
import ./Arithmetic.bend as A
import ./Limits.bend as Limits

def mapped(+window: G.Window4, +shape: G.Shape) ->
  {G.place_window(window, shape) == P.or_window(window, P.sprite_window(shape, P.landing_shift(window, shape))) : G.Window4}:
  match window shape:
    case G.Window4{a, b, c, d} G.Shape{p, q, r, s, width}: {==}

def distance_upper_if(+shape: U32, +bits: U32, zero: Bool) ->
  {Nat.is_le(G.distance_if(shape, bits, zero), G.distance_if(shape, 0, zero)) == True{} : Bool}:
  match zero:
    case True{}: {==}
    case False{}: A.sub_le(28n+G.bottom(shape), G.height(bits))

def distance_upper(+shape: U32, +bits: U32) ->
  {Nat.is_le(G.distance(shape, bits), G.distance(shape, 0)) == True{} : Bool}:
  distance_upper_if(shape, bits, U32.is_zero(shape))

def distance_lower_if(+shape: U32, +bits: U32, zero: Bool,
  live: {Nat.is_le(G.height(bits), 20n) == True{} : Bool}) ->
  {Nat.is_le(8n, G.distance_if(shape, bits, zero)) == True{} : Bool}:
  match zero:
    case True{}: {==}
    case False{}:
      A.le_sub(G.height(bits), 28n+G.bottom(shape), 8n,
        A.le_trans(8n+G.height(bits), 28n, 28n+G.bottom(shape), live, A.zero_le(G.bottom(shape))))

def distance_lower(+shape: U32, +bits: U32, live: {Nat.is_le(G.height(bits), 20n) == True{} : Bool}) ->
  {Nat.is_le(8n, G.distance(shape, bits)) == True{} : Bool}:
  distance_lower_if(shape, bits, U32.is_zero(shape), live)

def upper(+window: G.Window4, +shape: G.Shape) ->
  {Nat.is_le(P.landing_shift(window, shape), P.empty_shift(shape)) == True{} : Bool}:
  match window shape:
    case G.Window4{+a, +b, +c, +d} G.Shape{+p, +q, +r, +s, width}:
      +da = G.distance(p, a)
      +db = G.distance(q, b)
      +dc = G.distance(r, c)
      +dd = G.distance(s, d)
      +ea = G.distance(p, 0)
      +eb = G.distance(q, 0)
      +ec = G.distance(r, 0)
      +ed = G.distance(s, 0)
      A.min_mono(Nat.min(da, db), Nat.min(dc, dd), Nat.min(ea, eb), Nat.min(ec, ed),
        A.min_mono(da, db, ea, eb, distance_upper(p, a), distance_upper(q, b)),
        A.min_mono(dc, dd, ec, ed, distance_upper(r, c), distance_upper(s, d)))

def lower_window(+window: G.Window4, +shape: G.Shape, live: P.WindowHeights(window)) ->
  {Nat.is_le(8n, P.landing_shift(window, shape)) == True{} : Bool}:
  match window shape:
    case G.Window4{+a, +b, +c, +d} G.Shape{+p, +q, +r, +s, width}:
      match live:
        case (ha, hb, hc, hd):
          +da = G.distance(p, a)
          +db = G.distance(q, b)
          +dc = G.distance(r, c)
          +dd = G.distance(s, d)
          A.min_lower(8n, Nat.min(da, db), Nat.min(dc, dd),
            A.min_lower(8n, da, db, distance_lower(p, a, ha), distance_lower(q, b, hb)),
            A.min_lower(8n, dc, dd, distance_lower(r, c, hc), distance_lower(s, d, hd)))

def live_bounds(+board: G.Board, +shape: G.Shape, +column: Nat,
  live: {G.is_lost(board) == False{} : Bool}) -> P.ShiftBounds(G.read_window(column, board), shape):
  +window = G.read_window(column, board)
  (lower_window(window, shape, Limits.window_of_live(column, board, live)), upper(window, shape))
