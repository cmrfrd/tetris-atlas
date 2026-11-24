import Base
import ./Game.bend as G

# Proof-facing observation of the common shift in the actual window placement.
def landing_shift(window: G.Window4, shape: G.Shape) -> Nat:
  G.Window4{a, b, c, d} = window
  G.Shape{p, q, r, s, width} = shape
  Nat.min(Nat.min(G.distance(p, a), G.distance(q, b)), Nat.min(G.distance(r, c), G.distance(s, d)))

def band(window: G.Window4, shape: G.Shape) -> U32:
  U32.shrn(4026531840, landing_shift(window, shape))

def merge_band(board: G.Board, shape: G.Shape, column: Nat) -> U32:
  band(G.read_window(column, board), shape)

def mask_window(window: G.Window4, +mask: U32) -> G.Window4:
  G.Window4{a, b, c, d} = window
  G.Window4{U32.and(a, mask), U32.and(b, mask), U32.and(c, mask), U32.and(d, mask)}

def mask_board(board: G.Board, +mask: U32) -> G.Board:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  G.Board{U32.and(a, mask), U32.and(b, mask), U32.and(c, mask), U32.and(d, mask),
    U32.and(e, mask), U32.and(f, mask), U32.and(g, mask), U32.and(h, mask), U32.and(i, mask), U32.and(j, mask)}

def Heights(board: G.Board) -> Type:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  {Nat.is_le(G.height(a), 20n) == True{} : Bool} & {Nat.is_le(G.height(b), 20n) == True{} : Bool} &
  {Nat.is_le(G.height(c), 20n) == True{} : Bool} & {Nat.is_le(G.height(d), 20n) == True{} : Bool} &
  {Nat.is_le(G.height(e), 20n) == True{} : Bool} & {Nat.is_le(G.height(f), 20n) == True{} : Bool} &
  {Nat.is_le(G.height(g), 20n) == True{} : Bool} & {Nat.is_le(G.height(h), 20n) == True{} : Bool} &
  {Nat.is_le(G.height(i), 20n) == True{} : Bool} & {Nat.is_le(G.height(j), 20n) == True{} : Bool}

def WindowHeights(window: G.Window4) -> Type:
  G.Window4{a, b, c, d} = window
  {Nat.is_le(G.height(a), 20n) == True{} : Bool} & {Nat.is_le(G.height(b), 20n) == True{} : Bool} &
  {Nat.is_le(G.height(c), 20n) == True{} : Bool} & {Nat.is_le(G.height(d), 20n) == True{} : Bool}

def empty_shift(shape: G.Shape) -> Nat:
  landing_shift(G.Window4{0, 0, 0, 0}, shape)

def sprite_window(shape: G.Shape, +shift: Nat) -> G.Window4:
  G.Shape{p, q, r, s, width} = shape
  G.Window4{U32.shrn(G.packed_cells(p), shift), U32.shrn(G.packed_cells(q), shift),
    U32.shrn(G.packed_cells(r), shift), U32.shrn(G.packed_cells(s), shift)}

def or_window(left: G.Window4, right: G.Window4) -> G.Window4:
  G.Window4{a, b, c, d} = left
  G.Window4{p, q, r, s} = right
  G.Window4{U32.or(a, p), U32.or(b, q), U32.or(c, r), U32.or(d, s)}

def ShiftBounds(+window: G.Window4, +shape: G.Shape) -> Type:
  {Nat.is_le(8n, landing_shift(window, shape)) == True{} : Bool} &
  {Nat.is_le(landing_shift(window, shape), empty_shift(shape)) == True{} : Bool}

# Exact physical support required for writing all four window slots to the board.
def FitsWindow(column: Nat, window: G.Window4) -> Type:
  match column window:
    case 0n G.Window4{a, b, c, d}: Unit
    case 1n G.Window4{a, b, c, d}: Unit
    case 2n G.Window4{a, b, c, d}: Unit
    case 3n G.Window4{a, b, c, d}: Unit
    case 4n G.Window4{a, b, c, d}: Unit
    case 5n G.Window4{a, b, c, d}: Unit
    case 6n G.Window4{a, b, c, d}: Unit
    case 7n G.Window4{a, b, c, d}: {d == 0 : U32}
    case 8n G.Window4{a, b, c, d}: {c == 0 : U32} & {d == 0 : U32}
    case 9n G.Window4{a, b, c, d}: {b == 0 : U32} & {c == 0 : U32} & {d == 0 : U32}
    case 10n+p G.Window4{a, b, c, d}: {a == 0 : U32} & {b == 0 : U32} & {c == 0 : U32} & {d == 0 : U32}

def shape_width(shape: G.Shape) -> Nat:
  G.Shape{a, b, c, d, width} = shape
  width

def sprite_board(shape: G.Shape, column: Nat, shift: Nat) -> G.Board:
  G.put_window(column, G.empty(), sprite_window(shape, shift))

def or_board(left: G.Board, right: G.Board) -> G.Board:
  G.Board{a, b, c, d, e, f, g, h, i, j} = left
  G.Board{p, q, r, s, t, u, v, w, x, y} = right
  G.Board{U32.or(a, p), U32.or(b, q), U32.or(c, r), U32.or(d, s), U32.or(e, t),
    U32.or(f, u), U32.or(g, v), U32.or(h, w), U32.or(i, x), U32.or(j, y)}

def WindowDisjoint(left: G.Window4, right: G.Window4) -> Type:
  G.Window4{a, b, c, d} = left
  G.Window4{p, q, r, s} = right
  {U32.and(a, p) == 0 : U32} & {U32.and(b, q) == 0 : U32} &
  {U32.and(c, r) == 0 : U32} & {U32.and(d, s) == 0 : U32}

def BoardDisjoint(left: G.Board, right: G.Board) -> Type:
  G.Board{a, b, c, d, e, f, g, h, i, j} = left
  G.Board{p, q, r, s, t, u, v, w, x, y} = right
  {U32.and(a, p) == 0 : U32} & {U32.and(b, q) == 0 : U32} & {U32.and(c, r) == 0 : U32} &
  {U32.and(d, s) == 0 : U32} & {U32.and(e, t) == 0 : U32} & {U32.and(f, u) == 0 : U32} &
  {U32.and(g, v) == 0 : U32} & {U32.and(h, w) == 0 : U32} & {U32.and(i, x) == 0 : U32} & {U32.and(j, y) == 0 : U32}

# The exact sprite in the pre-clear merge, in original physical row coordinates.
# This is a proof-facing specification; the Game runtime does not import it.
def sprite(board: G.Board, +shape: G.Shape, +column: Nat) -> G.Board:
  sprite_board(shape,column,landing_shift(G.read_window(column,board),shape))
