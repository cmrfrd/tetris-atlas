import Base
import ../Tetris/Game.bend as G
import ../Tetris/Placement.bend as Place
import ../Tetris/Frame.bend as F
import ./Arithmetic.bend as A
import ./Algebra.bend as Alg

# The frame of a placement: which columns of the board a move reads and
# which it writes, for every board (all ten columns symbolic).
#
#   column k   0 1 2 3 4 5 6 7 8 9      move at column 3, shape width 2
#   board      a b c d e f g h i j      read_window(3) = {d, e, f, g}
#   merged     a b c D E f g h i j      place_window writes D, E only
#                    |piece|
#              kept  |     | kept       fields >= width (f, g) are kept
#
# A move with no full row is exactly `merge`, so it changes only the piece's
# own `width` columns (`play_frame`). A clear acts on each column with the
# same `keep` mask (`collapse_cols`), and a row is full when every column
# has it (`full_rows_cols`).

# Small word facts.

def shrn_zero(shift: Nat) -> {U32.shrn(0, shift) == 0 : U32}:
  match shift:
    case 0n: {==}
    case 1n+ +s:
      %Equal.sym(U32, U32.shrn(0, s), 0, shrn_zero(s)) : {U32.shr(_) == 0 : U32}
      {==}

def or_zero_word(n: Nat, +w: Word(n)) -> {Word.or(n, w, Word.zero(n)) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %or_zero_word(p, t) : {WCon{True{}, Word.or(p, t, Word.zero(p))} == WCon{True{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %or_zero_word(p, t) : {WCon{False{}, Word.or(p, t, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
              {==}

def or_zero(+bits: U32) -> {U32.or(bits, 0) == bits : U32}:
  match bits:
    case U32{+w}:
      %or_zero_word(32n, w) : {U32{Word.or(32n, w, Word.zero(32n))} == U32{_} : U32}
      {==}

# An empty shape field adds nothing to the window field it lands on.
def tail_zero(+bits: U32, +shift: Nat) -> {U32.or(bits, U32.shrn(G.packed_cells(0), shift)) == bits : U32}:
  %Equal.sym(U32, U32.shrn(0, shift), 0, shrn_zero(shift)) : {U32.or(bits, _) == bits : U32}
  or_zero(bits)

def use_keep(same: Bool, +left: U32, +right: U32, hold: {same == True{} : Bool},
  kept: F.keep_if(same, left, right)) -> {left == right : U32}:
  match same:
    case True{}: kept
    case False{}: Empty.absurd({left == right : U32}, A.false_true(hold))

def mapped(+window: G.Window4, +shape: G.Shape) ->
  {G.place_window(window, shape) == Place.or_window(window, Place.sprite_window(shape, Place.landing_shift(window, shape))) : G.Window4}:
  match window shape:
    case G.Window4{a, b, c, d} G.Shape{p, q, r, s, width}: {==}

# 02. Placement and hard drop

# Guarantees: writing a window at `column` leaves every column outside `column .. column + width - 1` unchanged, given that the written window equals the window it replaces on every field from `width` on.
# Why it matters: this is the single locality fact behind `merge_outside` and `play_frame`; it holds for every board and every column, including the clipped columns 7 to 9 and columns past 9.
law put_window_frame:
  for +column: Nat
  for +k: Nat
  for +board: G.Board
  for +window: G.Window4
  for +width: Nat
  for outside: {F.outside(column, width, k) == True{} : Bool}
  for tail: F.Keeps(width, window, G.read_window(column, board))
  {F.col(G.put_window(column, board, window), k) == F.col(board, k) : U32}
def put_window_frame(column, k, board, window, width, outside, tail):
  match column k board window:
    case 0n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, a, outside, t0)
    case 0n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, b, outside, t1)
    case 0n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, c, outside, t2)
    case 0n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, d, outside, t3)
    case 0n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 0n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 0n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 0n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 0n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 0n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 0n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, b, outside, t0)
    case 1n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, c, outside, t1)
    case 1n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, d, outside, t2)
    case 1n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, e, outside, t3)
    case 1n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, c, outside, t0)
    case 2n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, d, outside, t1)
    case 2n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, e, outside, t2)
    case 2n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, f, outside, t3)
    case 2n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, d, outside, t0)
    case 3n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, e, outside, t1)
    case 3n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, f, outside, t2)
    case 3n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, g, outside, t3)
    case 3n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, e, outside, t0)
    case 4n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, f, outside, t1)
    case 4n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, g, outside, t2)
    case 4n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, h, outside, t3)
    case 4n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, f, outside, t0)
    case 5n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, g, outside, t1)
    case 5n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, h, outside, t2)
    case 5n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, i, outside, t3)
    case 5n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, g, outside, t0)
    case 6n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, h, outside, t1)
    case 6n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, i, outside, t2)
    case 6n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 3n), s, j, outside, t3)
    case 6n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, h, outside, t0)
    case 7n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, i, outside, t1)
    case 7n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 2n), r, j, outside, t2)
    case 7n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 8n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, i, outside, t0)
    case 8n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 1n), q, j, outside, t1)
    case 8n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 9n 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      (t0, t1, t2, t3) = tail
      use_keep(Nat.is_le(width, 0n), p, j, outside, t0)
    case 9n 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 10n+y _ G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}

# Guarantees: a merge leaves every column outside its four-column window `column .. column + 3` unchanged, on every board, for every shape and column.
# Why it matters: a family certificate can fix the columns away from a move and reason only about the window.
law merge_outside:
  for +board: G.Board
  for +shape: G.Shape
  for +column: Nat
  for +k: Nat
  for outside: {F.outside(column, 4n, k) == True{} : Bool}
  {F.col(G.merge(board, shape, column), k) == F.col(board, k) : U32}
def merge_outside(board, shape, column, k, outside):
  put_window_frame(column, k, board, G.place_window(G.read_window(column, board), shape), 4n, outside,
    (Unit{}, Unit{}, Unit{}, Unit{}))

def read_put(+column: Nat, +board: G.Board, +window: G.Window4) ->
  {G.read_window(column, G.put_window(column, board, window)) == F.clip(column, window) : G.Window4}:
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

# Guarantees: after a merge, the window read back at the same column is `place_window` of the window read before, clipped at the right wall (`F.clip` drops fields past column 9, and every field for a column past 9).
# Why it matters: the new window is a function of the old window and the shape alone; this is the exact form for every column, including 7 to 9.
law merge_window:
  for +board: G.Board
  for +shape: G.Shape
  for +column: Nat
  {G.read_window(column, G.merge(board, shape, column)) ==
    F.clip(column, G.place_window(G.read_window(column, board), shape)) : G.Window4}
def merge_window(board, shape, column):
  read_put(column, board, G.place_window(G.read_window(column, board), shape))

# Guarantees: two boards that agree on the window at `column` have the same window there after the same merge.
# Why it matters: a move's effect on its window can be computed once for a whole family of boards that share that window.
law merge_reads_window:
  for +left: G.Board
  for +right: G.Board
  for +shape: G.Shape
  for +column: Nat
  for same: {G.read_window(column, left) == G.read_window(column, right) : G.Window4}
  {G.read_window(column, G.merge(left, shape, column)) == G.read_window(column, G.merge(right, shape, column)) : G.Window4}
def merge_reads_window(left, right, shape, column, same):
  Equal.trans(G.Window4, G.read_window(column, G.merge(left, shape, column)),
    F.clip(column, G.place_window(G.read_window(column, left), shape)),
    G.read_window(column, G.merge(right, shape, column)),
    merge_window(left, shape, column),
    Equal.trans(G.Window4, F.clip(column, G.place_window(G.read_window(column, left), shape)),
      F.clip(column, G.place_window(G.read_window(column, right), shape)),
      G.read_window(column, G.merge(right, shape, column)),
      Equal.cong(G.Window4, G.Window4, window => F.clip(column, G.place_window(window, shape)),
        G.read_window(column, left), G.read_window(column, right), same),
      Equal.sym(G.Window4, G.read_window(column, G.merge(right, shape, column)),
        F.clip(column, G.place_window(G.read_window(column, right), shape)), merge_window(right, shape, column))))

# Guarantees: every canonical shape has no cells in the window fields at or past its width.
# Why it matters: the shape table agrees with its declared width, so a fitting move never writes past its own columns.
law shape_width_cells:
  for +piece: G.Piece
  for +rotation: G.Rotation
  {F.tail_cells(G.shape(piece, rotation)) == 0 : U32}
def shape_width_cells(piece, rotation):
  match piece rotation:
    case G.O{} _: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def sprite_tail(+piece: G.Piece, +rotation: G.Rotation, +window: G.Window4, +shift: Nat) ->
  F.Keeps(Place.shape_width(G.shape(piece, rotation)),
    Place.or_window(window, Place.sprite_window(G.shape(piece, rotation), shift)), window):
  match piece rotation window:
    case G.O{} _ G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.I{} G.R0{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, Unit{})
    case G.I{} G.R90{} G.Window4{+a, +b, +c, +d}: (Unit{}, tail_zero(b, shift), tail_zero(c, shift), tail_zero(d, shift))
    case G.I{} G.R180{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, Unit{})
    case G.I{} G.R270{} G.Window4{+a, +b, +c, +d}: (Unit{}, tail_zero(b, shift), tail_zero(c, shift), tail_zero(d, shift))
    case G.S{} G.R0{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.S{} G.R90{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.S{} G.R180{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.S{} G.R270{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.Z{} G.R0{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.Z{} G.R90{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.Z{} G.R180{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.Z{} G.R270{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.T{} G.R0{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.T{} G.R90{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.T{} G.R180{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.T{} G.R270{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.L{} G.R0{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.L{} G.R90{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.L{} G.R180{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.L{} G.R270{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.J{} G.R0{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.J{} G.R90{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))
    case G.J{} G.R180{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, Unit{}, tail_zero(d, shift))
    case G.J{} G.R270{} G.Window4{+a, +b, +c, +d}: (Unit{}, Unit{}, tail_zero(c, shift), tail_zero(d, shift))

# Guarantees: placing a canonical shape in any window leaves every window field at or past the shape's width unchanged.
# Why it matters: the hard drop of a width-w shape writes only its first w columns, which `play_frame` needs.
law place_window_tail:
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +window: G.Window4
  F.Keeps(Place.shape_width(G.shape(piece, rotation)), G.place_window(window, G.shape(piece, rotation)), window)
def place_window_tail(piece, rotation, window):
  %Equal.sym(G.Window4, G.place_window(window, G.shape(piece, rotation)),
    Place.or_window(window, Place.sprite_window(G.shape(piece, rotation), Place.landing_shift(window, G.shape(piece, rotation)))),
    mapped(window, G.shape(piece, rotation))) :
    F.Keeps(Place.shape_width(G.shape(piece, rotation)), _, window)
  sprite_tail(piece, rotation, window, Place.landing_shift(window, G.shape(piece, rotation)))

def width_range(+piece: G.Piece, +rotation: G.Rotation) ->
  {Nat.is_le(1n, Place.shape_width(G.shape(piece, rotation))) == True{} : Bool} &
  {Nat.is_le(Place.shape_width(G.shape(piece, rotation)), 4n) == True{} : Bool}:
  match piece rotation:
    case G.O{} _: ({==}, {==})
    case G.I{} G.R0{}: ({==}, {==})
    case G.I{} G.R90{}: ({==}, {==})
    case G.I{} G.R180{}: ({==}, {==})
    case G.I{} G.R270{}: ({==}, {==})
    case G.S{} G.R0{}: ({==}, {==})
    case G.S{} G.R90{}: ({==}, {==})
    case G.S{} G.R180{}: ({==}, {==})
    case G.S{} G.R270{}: ({==}, {==})
    case G.Z{} G.R0{}: ({==}, {==})
    case G.Z{} G.R90{}: ({==}, {==})
    case G.Z{} G.R180{}: ({==}, {==})
    case G.Z{} G.R270{}: ({==}, {==})
    case G.T{} G.R0{}: ({==}, {==})
    case G.T{} G.R90{}: ({==}, {==})
    case G.T{} G.R180{}: ({==}, {==})
    case G.T{} G.R270{}: ({==}, {==})
    case G.L{} G.R0{}: ({==}, {==})
    case G.L{} G.R90{}: ({==}, {==})
    case G.L{} G.R180{}: ({==}, {==})
    case G.L{} G.R270{}: ({==}, {==})
    case G.J{} G.R0{}: ({==}, {==})
    case G.J{} G.R90{}: ({==}, {==})
    case G.J{} G.R180{}: ({==}, {==})
    case G.J{} G.R270{}: ({==}, {==})

def clip_fit_1(+column: Nat, +board: G.Board, +window: G.Window4,
  fits: {Nat.is_le(column, 9n) == True{} : Bool}, keeps: F.Keeps(1n, window, G.read_window(column, board))) ->
  {F.clip(column, window) == window : G.Window4}:
  match column board window:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{+p, +q, +r, +s}:
      (t0, t1, t2, t3) = keeps
      %t3 : {G.Window4{p, q, r, _} == G.Window4{p, q, r, s} : G.Window4}
      {==}
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{+p, +q, +r, +s}:
      (t0, t1, t2, t3) = keeps
      %t2 : {G.Window4{p, q, _, 0} == G.Window4{p, q, r, s} : G.Window4}
      %t3 : {G.Window4{p, q, r, _} == G.Window4{p, q, r, s} : G.Window4}
      {==}
    case 9n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{+p, +q, +r, +s}:
      (t0, t1, t2, t3) = keeps
      %t1 : {G.Window4{p, _, 0, 0} == G.Window4{p, q, r, s} : G.Window4}
      %t2 : {G.Window4{p, q, _, 0} == G.Window4{p, q, r, s} : G.Window4}
      %t3 : {G.Window4{p, q, r, _} == G.Window4{p, q, r, s} : G.Window4}
      {==}
    case 10n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      Empty.absurd({F.clip(10n+x, G.Window4{p, q, r, s}) == G.Window4{p, q, r, s} : G.Window4}, A.false_true(fits))

def clip_fit_2(+column: Nat, +board: G.Board, +window: G.Window4,
  fits: {Nat.is_le(column, 8n) == True{} : Bool}, keeps: F.Keeps(2n, window, G.read_window(column, board))) ->
  {F.clip(column, window) == window : G.Window4}:
  match column board window:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{+p, +q, +r, +s}:
      (t0, t1, t2, t3) = keeps
      %t3 : {G.Window4{p, q, r, _} == G.Window4{p, q, r, s} : G.Window4}
      {==}
    case 8n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{+p, +q, +r, +s}:
      (t0, t1, t2, t3) = keeps
      %t2 : {G.Window4{p, q, _, 0} == G.Window4{p, q, r, s} : G.Window4}
      %t3 : {G.Window4{p, q, r, _} == G.Window4{p, q, r, s} : G.Window4}
      {==}
    case 9n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      Empty.absurd({F.clip(9n+x, G.Window4{p, q, r, s}) == G.Window4{p, q, r, s} : G.Window4}, A.false_true(fits))

def clip_fit_3(+column: Nat, +board: G.Board, +window: G.Window4,
  fits: {Nat.is_le(column, 7n) == True{} : Bool}, keeps: F.Keeps(3n, window, G.read_window(column, board))) ->
  {F.clip(column, window) == window : G.Window4}:
  match column board window:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{+p, +q, +r, +s}:
      (t0, t1, t2, t3) = keeps
      %t3 : {G.Window4{p, q, r, _} == G.Window4{p, q, r, s} : G.Window4}
      {==}
    case 8n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      Empty.absurd({F.clip(8n+x, G.Window4{p, q, r, s}) == G.Window4{p, q, r, s} : G.Window4}, A.false_true(fits))

def clip_fit_4(+column: Nat, +board: G.Board, +window: G.Window4,
  fits: {Nat.is_le(column, 6n) == True{} : Bool}, keeps: F.Keeps(4n, window, G.read_window(column, board))) ->
  {F.clip(column, window) == window : G.Window4}:
  match column board window:
    case 0n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 1n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 2n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 3n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 4n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 5n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 6n G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}: {==}
    case 7n+x G.Board{a, b, c, d, e, f, g, h, i, j} G.Window4{p, q, r, s}:
      Empty.absurd({F.clip(7n+x, G.Window4{p, q, r, s}) == G.Window4{p, q, r, s} : G.Window4}, A.false_true(fits))

def clip_fit(+width: Nat, +column: Nat, +window: G.Window4, +board: G.Board,
  fits: {Nat.is_le(column, Nat.sub(10n, width)) == True{} : Bool},
  keeps: F.Keeps(width, window, G.read_window(column, board)),
  range: {Nat.is_le(1n, width) == True{} : Bool} & {Nat.is_le(width, 4n) == True{} : Bool}) ->
  {F.clip(column, window) == window : G.Window4}:
  match width:
    case 0n:
      (low, high) = range
      Empty.absurd({F.clip(column, window) == window : G.Window4}, A.false_true(low))
    case 1n: clip_fit_1(column, board, window, fits, keeps)
    case 2n: clip_fit_2(column, board, window, fits, keeps)
    case 3n: clip_fit_3(column, board, window, fits, keeps)
    case 4n: clip_fit_4(column, board, window, fits, keeps)
    case 5n+x:
      (low, high) = range
      Empty.absurd({F.clip(column, window) == window : G.Window4}, A.false_true(high))

# Guarantees: for a canonical shape at a fitting column, the window after the merge is exactly `place_window` of the window before; no clipping occurs.
# Why it matters: this is the unclipped window law for every legal move, columns 7 to 9 included.
law merge_window_fit:
  for +board: G.Board
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for fits: {Nat.is_le(column, Nat.sub(10n, Place.shape_width(G.shape(piece, rotation)))) == True{} : Bool}
  {G.read_window(column, G.merge(board, G.shape(piece, rotation), column)) ==
    G.place_window(G.read_window(column, board), G.shape(piece, rotation)) : G.Window4}
def merge_window_fit(board, piece, rotation, column, fits):
  Equal.trans(G.Window4, G.read_window(column, G.merge(board, G.shape(piece, rotation), column)),
    F.clip(column, G.place_window(G.read_window(column, board), G.shape(piece, rotation))),
    G.place_window(G.read_window(column, board), G.shape(piece, rotation)),
    merge_window(board, G.shape(piece, rotation), column),
    clip_fit(Place.shape_width(G.shape(piece, rotation)), column,
      G.place_window(G.read_window(column, board), G.shape(piece, rotation)), board, fits,
      place_window_tail(piece, rotation, G.read_window(column, board)), width_range(piece, rotation)))

# 03. Row clearing and loss

def clear_dry(+mask: U32, +board: G.Board, dry: {U32.is_zero(mask) == True{} : Bool}) ->
  {G.clear(4n, mask, board, 0n, U32.is_zero(mask)) == (board, 0n) : G.Board & Nat}:
  %Equal.sym(Bool, U32.is_zero(mask), True{}, dry) : {G.clear(4n, mask, board, 0n, _) == (board, 0n) : G.Board & Nat}
  {==}

def play_shape_dry(+board: G.Board, +remaining: U32, +shape: G.Shape, +column: Nat,
  fits: {Nat.is_le(column, Nat.sub(10n, Place.shape_width(shape))) == True{} : Bool},
  dry: {U32.is_zero(G.full_rows(G.merge(board, shape, column))) == True{} : Bool}) ->
  {G.play_shape(board, remaining, shape, column) == G.finish(remaining, (G.merge(board, shape, column), 0n)) : G.Outcome}:
  match shape:
    case G.Shape{+a, +b, +c, +d, +width}:
      %Equal.sym(Bool, Nat.is_le(column, Nat.sub(10n, width)), True{}, fits) :
        {G.play_if(board, remaining, G.Shape{a, b, c, d, width}, column, _) ==
          G.finish(remaining, (G.merge(board, G.Shape{a, b, c, d, width}, column), 0n)) : G.Outcome}
      Equal.cong(G.Board & Nat, G.Outcome, cleared => G.finish(remaining, cleared),
        G.clear(4n, G.full_rows(G.merge(board, G.Shape{a, b, c, d, width}, column)),
          G.merge(board, G.Shape{a, b, c, d, width}, column), 0n,
          U32.is_zero(G.full_rows(G.merge(board, G.Shape{a, b, c, d, width}, column)))),
        (G.merge(board, G.Shape{a, b, c, d, width}, column), 0n),
        clear_dry(G.full_rows(G.merge(board, G.Shape{a, b, c, d, width}, column)),
          G.merge(board, G.Shape{a, b, c, d, width}, column), dry))

# Guarantees: a fitting move that completes no row plays exactly as the merge followed by the loss test, with zero lines.
# Why it matters: with no clear, the successor board is the merged board, so locality of `merge` carries to `play`.
law play_no_clear:
  for +board: G.Board
  for +remaining: U32
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for fits: {Nat.is_le(column, Nat.sub(10n, Place.shape_width(G.shape(piece, rotation)))) == True{} : Bool}
  for dry: {U32.is_zero(G.full_rows(G.merge(board, G.shape(piece, rotation), column))) == True{} : Bool}
  {G.play(G.Turn{board, remaining, piece}, rotation, column) ==
    G.finish(remaining, (G.merge(board, G.shape(piece, rotation), column), 0n)) : G.Outcome}
def play_no_clear(board, remaining, piece, rotation, column, fits, dry):
  play_shape_dry(board, remaining, G.shape(piece, rotation), column, fits, dry)

def collapse_zero(+keep: U32) -> {G.collapse_col(0, keep) == 0 : U32}:
  %Equal.sym(U32, U32.and(0, keep), 0, Alg.u32_and_zero(keep)) :
    {U32.or(_, U32.and(U32.shr(0), U32.not(keep))) == 0 : U32}
  %Equal.sym(U32, U32.and(0, U32.not(keep)), 0, Alg.u32_and_zero(U32.not(keep))) : {U32.or(0, _) == 0 : U32}
  {==}

# Guarantees: column k of a collapsed board is `collapse_col` of column k with the same keep mask, for every k (columns past 9 read 0 on both sides).
# Why it matters: a row clear acts on each column separately, so column families stay column families through clears.
law collapse_cols:
  for +board: G.Board
  for +keep: U32
  for +k: Nat
  {F.col(G.collapse(board, keep), k) == G.collapse_col(F.col(board, k), keep) : U32}
def collapse_cols(board, keep, k):
  match board k:
    case G.Board{a, b, c, d, e, f, g, h, i, j} 0n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 1n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 2n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 3n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 4n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 5n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 6n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 7n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 8n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 9n: {==}
    case G.Board{a, b, c, d, e, f, g, h, i, j} 10n+x:
      Equal.sym(U32, G.collapse_col(0, keep), 0, collapse_zero(keep))

# Guarantees: the full-row mask is the AND of the ten columns.
# Why it matters: a row is complete exactly when every column has it, so a family that fixes one column empty in a row rules that row out.
law full_rows_cols:
  for +board: G.Board
  {G.full_rows(board) == U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(
    F.col(board, 0n), F.col(board, 1n)), F.col(board, 2n)), F.col(board, 3n)), F.col(board, 4n)),
    F.col(board, 5n)), F.col(board, 6n)), F.col(board, 7n)), F.col(board, 8n)), F.col(board, 9n)) : U32}
def full_rows_cols(board):
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}: {==}

def finish_board(+merged: G.Board, remaining: U32, lost: Bool) ->
  {F.played_board(G.finish_if(merged, remaining, 0n, lost), merged) == merged : G.Board}:
  match lost:
    case True{}: {==}
    case False{}: {==}

# Guarantees: a fitting move that completes no row and is played leaves every column outside the piece's own columns `column .. column + width - 1` unchanged, on every board.
# Why it matters: a certificate over board families can fix the columns away from a move; only the piece's columns need a local argument.
law play_frame:
  for +board: G.Board
  for +remaining: U32
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +k: Nat
  for +next: G.Board
  for +rest: U32
  for +lines: Nat
  for fits: {Nat.is_le(column, Nat.sub(10n, Place.shape_width(G.shape(piece, rotation)))) == True{} : Bool}
  for dry: {U32.is_zero(G.full_rows(G.merge(board, G.shape(piece, rotation), column))) == True{} : Bool}
  for outside: {F.outside(column, Place.shape_width(G.shape(piece, rotation)), k) == True{} : Bool}
  for played: {G.play(G.Turn{board, remaining, piece}, rotation, column) == G.Played{G.State{next, rest}, lines} : G.Outcome}
  {F.col(next, k) == F.col(board, k) : U32}
def next_merged(+merged: G.Board, +remaining: U32, +next: G.Board, +rest: U32, +lines: Nat,
  same: {G.finish(remaining, (merged, 0n)) == G.Played{G.State{next, rest}, lines} : G.Outcome}) ->
  {next == merged : G.Board}:
  Equal.trans(G.Board, next, F.played_board(G.finish(remaining, (merged, 0n)), merged), merged,
    Equal.sym(G.Board, F.played_board(G.finish(remaining, (merged, 0n)), merged), next,
      Equal.cong(G.Outcome, G.Board, outcome => F.played_board(outcome, merged),
        G.finish(remaining, (merged, 0n)), G.Played{G.State{next, rest}, lines}, same)),
    finish_board(merged, remaining, G.is_lost(merged)))

def play_frame(board, remaining, piece, rotation, column, k, next, rest, lines, fits, dry, outside, played):
  Equal.trans(U32, F.col(next, k), F.col(G.merge(board, G.shape(piece, rotation), column), k), F.col(board, k),
    Equal.cong(G.Board, U32, value => F.col(value, k), next, G.merge(board, G.shape(piece, rotation), column),
      next_merged(G.merge(board, G.shape(piece, rotation), column), remaining, next, rest, lines,
        Equal.trans(G.Outcome, G.finish(remaining, (G.merge(board, G.shape(piece, rotation), column), 0n)),
          G.play(G.Turn{board, remaining, piece}, rotation, column), G.Played{G.State{next, rest}, lines},
          Equal.sym(G.Outcome, G.play(G.Turn{board, remaining, piece}, rotation, column),
            G.finish(remaining, (G.merge(board, G.shape(piece, rotation), column), 0n)),
            play_no_clear(board, remaining, piece, rotation, column, fits, dry)), played))),
    put_window_frame(column, k, board, G.place_window(G.read_window(column, board), G.shape(piece, rotation)),
      Place.shape_width(G.shape(piece, rotation)), outside,
      place_window_tail(piece, rotation, G.read_window(column, board))))
