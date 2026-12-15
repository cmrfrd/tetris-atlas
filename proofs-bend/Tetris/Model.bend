# A board form that the proof checker evaluates cheaply. The checker has no
# machine words: a U32 is 32 Bools and every U32 operation walks them, so
# `G.play` costs milliseconds a move there. Here a column is its height and
# the rows of its holes, both small unary Nats:
#
#   G column word  0b0011011   (bit 0 the floor)
#   Model column   Col{6n, [2n]}     cells: rows 0..5 except row 2
#
# A hard drop reads only heights. Holes matter for which rows are full and
# for what a clear uncovers. Only rows the piece covers can become full on
# a board without full rows, so `play` tests at most four rows. A clear
# moves each hole down by the cleared rows below it and drops a column's
# top while the cell under it is a hole.
#
# `decode` gives the `G.Board` a model board stands for; on boards that
# `normal` accepts, `play` agrees with `G.play` through it (the statement
# `model_play_same` and its status are in Proofs/Model.bend).
import Base
import ./Game.bend as G

# holes: strictly decreasing, each below h - 1 (the top cell is filled).
type Col is Data:
  Col{h: Nat, holes: +List<Nat>}

# rows: the empty cells of each row, floor first; rows past its end are empty.
# It repeats what the columns say (`normal` checks it) so that a full row is
# found by one walk up to the piece instead of a test of every column.
type Board is Data:
  Board{a: Col, b: Col, c: Col, d: Col, e: Col, f: Col, g: Col, h: Col, i: Col, j: Col, rows: +List<Nat>}

type Out is Data:
  MBad{}
  MLost{}
  MOk{board: Board, lines: Nat}

# One column of a piece: its lowest cell `b` rows above the piece's lowest
# cell, then `n` cells upward. Columns past the piece's width are `No`.
type PC is Data:
  Blank{}
  Cells{b: Nat, n: Nat}

# cells: the piece's cells in each of its rows, lowest row first.
type Shape is Data:
  Shape{p: PC, q: PC, r: PC, s: PC, width: Nat, height: Nat, cells: +List<Nat>}

type W4 is Data:
  W4{a: Col, b: Col, c: Col, d: Col}

def floor() -> Col:
  Col{0n, []}

def empty() -> Board:
  Board{floor(), floor(), floor(), floor(), floor(), floor(), floor(), floor(), floor(), floor(), []}

# The cells of G.shape(piece, rotation), column by column.
def shape(piece: G.Piece, rotation: G.Rotation) -> Shape:
  match piece rotation:
    case G.O{} _: Shape{Cells{0n, 2n}, Cells{0n, 2n}, Blank{}, Blank{}, 2n, 2n, [2n, 2n]}
    case G.I{} G.R0{}: Shape{Cells{0n, 1n}, Cells{0n, 1n}, Cells{0n, 1n}, Cells{0n, 1n}, 4n, 1n, [4n]}
    case G.I{} G.R90{}: Shape{Cells{0n, 4n}, Blank{}, Blank{}, Blank{}, 1n, 4n, [1n, 1n, 1n, 1n]}
    case G.I{} G.R180{}: Shape{Cells{0n, 1n}, Cells{0n, 1n}, Cells{0n, 1n}, Cells{0n, 1n}, 4n, 1n, [4n]}
    case G.I{} G.R270{}: Shape{Cells{0n, 4n}, Blank{}, Blank{}, Blank{}, 1n, 4n, [1n, 1n, 1n, 1n]}
    case G.S{} G.R0{}: Shape{Cells{0n, 1n}, Cells{0n, 2n}, Cells{1n, 1n}, Blank{}, 3n, 2n, [2n, 2n]}
    case G.S{} G.R90{}: Shape{Cells{1n, 2n}, Cells{0n, 2n}, Blank{}, Blank{}, 2n, 3n, [1n, 2n, 1n]}
    case G.S{} G.R180{}: Shape{Cells{0n, 1n}, Cells{0n, 2n}, Cells{1n, 1n}, Blank{}, 3n, 2n, [2n, 2n]}
    case G.S{} G.R270{}: Shape{Cells{1n, 2n}, Cells{0n, 2n}, Blank{}, Blank{}, 2n, 3n, [1n, 2n, 1n]}
    case G.Z{} G.R0{}: Shape{Cells{1n, 1n}, Cells{0n, 2n}, Cells{0n, 1n}, Blank{}, 3n, 2n, [2n, 2n]}
    case G.Z{} G.R90{}: Shape{Cells{0n, 2n}, Cells{1n, 2n}, Blank{}, Blank{}, 2n, 3n, [1n, 2n, 1n]}
    case G.Z{} G.R180{}: Shape{Cells{1n, 1n}, Cells{0n, 2n}, Cells{0n, 1n}, Blank{}, 3n, 2n, [2n, 2n]}
    case G.Z{} G.R270{}: Shape{Cells{0n, 2n}, Cells{1n, 2n}, Blank{}, Blank{}, 2n, 3n, [1n, 2n, 1n]}
    case G.T{} G.R0{}: Shape{Cells{1n, 1n}, Cells{0n, 2n}, Cells{1n, 1n}, Blank{}, 3n, 2n, [1n, 3n]}
    case G.T{} G.R90{}: Shape{Cells{1n, 1n}, Cells{0n, 3n}, Blank{}, Blank{}, 2n, 3n, [1n, 2n, 1n]}
    case G.T{} G.R180{}: Shape{Cells{0n, 1n}, Cells{0n, 2n}, Cells{0n, 1n}, Blank{}, 3n, 2n, [3n, 1n]}
    case G.T{} G.R270{}: Shape{Cells{0n, 3n}, Cells{1n, 1n}, Blank{}, Blank{}, 2n, 3n, [1n, 2n, 1n]}
    case G.L{} G.R0{}: Shape{Cells{0n, 1n}, Cells{0n, 1n}, Cells{0n, 2n}, Blank{}, 3n, 2n, [3n, 1n]}
    case G.L{} G.R90{}: Shape{Cells{0n, 3n}, Cells{0n, 1n}, Blank{}, Blank{}, 2n, 3n, [2n, 1n, 1n]}
    case G.L{} G.R180{}: Shape{Cells{0n, 2n}, Cells{1n, 1n}, Cells{1n, 1n}, Blank{}, 3n, 2n, [1n, 3n]}
    case G.L{} G.R270{}: Shape{Cells{2n, 1n}, Cells{0n, 3n}, Blank{}, Blank{}, 2n, 3n, [1n, 1n, 2n]}
    case G.J{} G.R0{}: Shape{Cells{0n, 2n}, Cells{0n, 1n}, Cells{0n, 1n}, Blank{}, 3n, 2n, [3n, 1n]}
    case G.J{} G.R90{}: Shape{Cells{0n, 1n}, Cells{0n, 3n}, Blank{}, Blank{}, 2n, 3n, [2n, 1n, 1n]}
    case G.J{} G.R180{}: Shape{Cells{1n, 1n}, Cells{1n, 1n}, Cells{0n, 2n}, Blank{}, 3n, 2n, [1n, 3n]}
    case G.J{} G.R270{}: Shape{Cells{0n, 3n}, Cells{2n, 1n}, Blank{}, Blank{}, 2n, 3n, [1n, 1n, 2n]}

def read(column: Nat, board: Board) -> W4:
  match column board:
    case 0n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{a, b, c, d}
    case 1n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{b, c, d, e}
    case 2n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{c, d, e, f}
    case 3n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{d, e, f, g}
    case 4n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{e, f, g, h}
    case 5n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{f, g, h, i}
    case 6n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{g, h, i, j}
    case 7n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{h, i, j, floor()}
    case 8n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{i, j, floor(), floor()}
    case 9n Board{a, b, c, d, e, f, g, h, i, j, rows}: W4{j, floor(), floor(), floor()}
    case _ _: W4{floor(), floor(), floor(), floor()}

def write(column: Nat, board: Board, window: W4) -> Board:
  match column board window:
    case 0n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{p, q, r, s, e, f, g, h, i, j, rows}
    case 1n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, p, q, r, s, f, g, h, i, j, rows}
    case 2n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, p, q, r, s, g, h, i, j, rows}
    case 3n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, p, q, r, s, h, i, j, rows}
    case 4n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, d, p, q, r, s, i, j, rows}
    case 5n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, d, e, p, q, r, s, j, rows}
    case 6n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, d, e, f, p, q, r, s, rows}
    case 7n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, d, e, f, g, p, q, r, rows}
    case 8n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, d, e, f, g, h, p, q, rows}
    case 9n Board{a, b, c, d, e, f, g, h, i, j, rows} W4{p, q, r, s}: Board{a, b, c, d, e, f, g, h, i, p, rows}
    case _ b _: b

# Rows the piece's lowest cell must clear in this column.
def need(pc: PC, col: Col) -> Nat:
  match pc col:
    case Blank{} _: 0n
    case Cells{b, n} Col{h, holes}: Nat.sub(h, b)

# The row of the piece's lowest cell: the drop stops on the first column top.
def base(+w: W4, +s: Shape) -> Nat:
  match w s:
    case W4{a, b, c, d} Shape{p, q, r, t, width, height, cells}:
      Nat.max(Nat.max(need(p, a), need(q, b)), Nat.max(need(r, c), need(t, d)))

# Rows h .. h+k-1 become holes, pushed so the list stays decreasing.
def gap(k: Nat, +h: Nat, holes: +List<Nat>) -> +List<Nat>:
  match k:
    case 0n: holes
    case 1n+p: gap(p, 1n+h, Con{h, holes})

def put(pc: PC, +y: Nat, col: Col) -> Col:
  match pc col:
    case Blank{} c: c
    case Cells{+b, n} Col{+h, holes}:
      +low = Nat.add(b, y)
      Col{Nat.add(n, low), gap(Nat.sub(low, h), h, holes)}

def place(+y: Nat, w: W4, s: Shape) -> W4:
  match w s:
    case W4{a, b, c, d} Shape{p, q, r, t, width, height, cells}:
      W4{put(p, y, a), put(q, y, b), put(r, y, c), put(t, y, d)}

def member(+r: Nat, holes: +List<Nat>) -> Bool:
  match holes:
    case Nil{}: False{}
    case Con{x, rest}: Bool.or(Nat.is_eq(r, x), member(r, rest))

def filled(+r: Nat, col: Col) -> Bool:
  match col:
    case Col{h, holes}: Bool.and(Nat.is_lt(r, h), Bool.not(member(r, holes)))

def full(+r: Nat, board: Board) -> Bool:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, rows}:
      Bool.and(filled(r, a), Bool.and(filled(r, b), Bool.and(filled(r, c), Bool.and(filled(r, d),
      Bool.and(filled(r, e), Bool.and(filled(r, f), Bool.and(filled(r, g), Bool.and(filled(r, h),
      Bool.and(filled(r, i), filled(r, j))))))))))

def keep(ok: Bool, r: Nat, rest: +List<Nat>) -> +List<Nat>:
  match ok:
    case True{}: Con{r, rest}
    case False{}: rest

# The full rows among the k rows from r up, increasing.
def fulls(k: Nat, +r: Nat, +board: Board) -> +List<Nat>:
  match k:
    case 0n: []
    case 1n+p: keep(full(r, board), r, fulls(p, 1n+r, board))

# Cleared rows below r.
def below(rows: +List<Nat>, +r: Nat) -> Nat:
  match rows:
    case Nil{}: 0n
    case Con{x, rest}: Bool.pick(Nat, Nat.is_lt(x, r), 1n+below(rest, r), 0n)

def lower(+rows: +List<Nat>, holes: +List<Nat>) -> +List<Nat>:
  match holes:
    case Nil{}: []
    case Con{+x, rest}: Con{Nat.sub(x, below(rows, x)), lower(rows, rest)}

# A top that rests on a hole falls to the cell below it.
def uncover(holes: +List<Nat>, +h: Nat) -> Col:
  match holes:
    case Nil{}: Col{h, []}
    case Con{+x, +rest}: Bool.pick(Col, Nat.is_eq(1n+x, h), uncover(rest, x), Col{h, Con{x, rest}})

def clear_col(+rows: +List<Nat>, +k: Nat, col: Col) -> Col:
  match col:
    case Col{h, holes}: uncover(lower(rows, holes), Nat.sub(h, k))

def clear_board(+rows: +List<Nat>, +k: Nat, board: Board) -> Board:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, left}:
      Board{clear_col(rows, k, a), clear_col(rows, k, b), clear_col(rows, k, c), clear_col(rows, k, d),
            clear_col(rows, k, e), clear_col(rows, k, f), clear_col(rows, k, g), clear_col(rows, k, h),
            clear_col(rows, k, i), clear_col(rows, k, j), left}

def high(col: Col) -> Bool:
  match col:
    case Col{h, holes}: Nat.is_lt(20n, h)

# G.is_lost: a cell at row 20 or above.
def is_lost(board: Board) -> Bool:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, rows}:
      Bool.or(high(a), Bool.or(high(b), Bool.or(high(c), Bool.or(high(d), Bool.or(high(e),
      Bool.or(high(f), Bool.or(high(g), Bool.or(high(h), Bool.or(high(i), high(j))))))))))

def finish(lost: Bool, board: Board, lines: Nat) -> Out:
  match lost:
    case True{}: MLost{}
    case False{}: MOk{board, lines}

def count(rows: +List<Nat>) -> Nat:
  match rows:
    case Nil{}: 0n
    case Con{x, rest}: 1n+count(rest)

def tall(s: Shape) -> Nat:
  match s:
    case Shape{p, q, r, t, width, height, cells}: height

def cells_of(s: Shape) -> +List<Nat>:
  match s:
    case Shape{p, q, r, t, width, height, cells}: cells

def rows_of(board: Board) -> +List<Nat>:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, rows}: rows

def with_rows(board: Board, rows: +List<Nat>) -> Board:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, old}: Board{a, b, c, d, e, f, g, h, i, j, rows}

# The row walk after a drop: the new row list without its full rows, and the
# full rows, increasing.
type Fill is Data:
  Fill{rows: +List<Nat>, full: +List<Nat>}

def front(x: Nat, tail: Fill) -> Fill:
  match tail:
    case Fill{rows, full}: Fill{Con{x, rows}, full}

def step(m: Nat, r: Nat, tail: Fill) -> Fill:
  match m tail:
    case 0n Fill{rows, full}: Fill{rows, Con{r, full}}
    case 1n+q Fill{rows, full}: Fill{Con{1n+q, rows}, full}

# Walk up y rows, then take the piece's cells from the rows it covers.
def fill(cells: +List<Nat>, y: Nat, rows: +List<Nat>, +r: Nat) -> Fill:
  match cells y rows:
    case _ 1n+p Nil{}: front(10n, fill(cells, p, [], 1n+r))
    case _ 1n+p Con{x, rest}: front(x, fill(cells, p, rest, 1n+r))
    case Nil{} 0n rest: Fill{rest, []}
    case Con{c, more} 0n Nil{}: step(Nat.sub(10n, c), r, fill(more, 0n, [], 1n+r))
    case Con{c, more} 0n Con{x, rest}: step(Nat.sub(x, c), r, fill(more, 0n, rest, 1n+r))

def settle(found: Fill, +top: Nat, +board: Board) -> Out:
  match found:
    case Fill{rows, Nil{}}: finish(Nat.is_lt(20n, top), with_rows(board, rows), 0n)
    case Fill{rows, Con{+x, +rest}}:
      +k = {1n+count(rest) : Nat}
      +cleared = clear_board(Con{x, rest}, k, with_rows(board, rows))
      finish(is_lost(cleared), cleared, k)

def drop(+board: Board, +s: Shape, +column: Nat) -> Out:
  +w = read(column, board)
  +y = base(w, s)
  +placed = write(column, board, place(y, w, s))
  settle(fill(cells_of(s), y, rows_of(board), 0n), Nat.add(tall(s), y), placed)

def play_if(valid: Bool, +board: Board, +s: Shape, +column: Nat) -> Out:
  match valid:
    case False{}: MBad{}
    case True{}: drop(board, s, column)

def play_shape(+board: Board, s: Shape, +column: Nat) -> Out:
  match s:
    case Shape{p, q, r, t, +width, height, cells}:
      play_if(Nat.is_le(column, Nat.sub(10n, width)), board, Shape{p, q, r, t, width, height, cells}, column)

# Same interface as G.play, with the bag left to the caller.
def play(+board: Board, piece: G.Piece, rotation: G.Rotation, +column: Nat) -> Out:
  play_shape(board, shape(piece, rotation), column)

# ---------------------------------------------------------------------------
# The G.Board a model board stands for, and the boards the model is for.

def holes_word(holes: +List<Nat>) -> U32:
  match holes:
    case Nil{}: 0
    case Con{x, rest}: U32.or(U32.shln(1, x), holes_word(rest))

def word(col: Col) -> U32:
  match col:
    case Col{h, holes}: U32.and(U32.sub(U32.shln(1, h), 1), U32.not(holes_word(holes)))

def decode(board: Board) -> G.Board:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, rows}:
      G.Board{word(a), word(b), word(c), word(d), word(e), word(f), word(g), word(h), word(i), word(j)}

def decode_out(out: Out, remaining: U32) -> G.Outcome:
  match out:
    case MBad{}: G.Invalid{}
    case MLost{}: G.TopOut{}
    case MOk{board, lines}: G.Played{G.State{decode(board), remaining}, lines}

# Holes strictly decreasing and below top (h - 1 for a column).
def holes_ok(holes: +List<Nat>, +top: Nat) -> Bool:
  match holes:
    case Nil{}: True{}
    case Con{+x, rest}: Bool.and(Nat.is_lt(x, top), holes_ok(rest, x))

def col_ok(col: Col) -> Bool:
  match col:
    case Col{+h, holes}: Bool.and(Nat.is_le(h, 20n), holes_ok(holes, Nat.sub(h, 1n)))

def no_full(+board: Board, k: Nat) -> Bool:
  match k:
    case 0n: True{}
    case 1n+ +p: Bool.and(Bool.not(full(p, board)), no_full(board, p))

def empties(+r: Nat, board: Board) -> Nat:
  match board:
    case Board{a, b, c, d, e, f, g, h, i, j, rows}:
      Nat.add(Bool.pick(Nat, filled(r, a), 0n, 1n), Nat.add(Bool.pick(Nat, filled(r, b), 0n, 1n),
      Nat.add(Bool.pick(Nat, filled(r, c), 0n, 1n), Nat.add(Bool.pick(Nat, filled(r, d), 0n, 1n),
      Nat.add(Bool.pick(Nat, filled(r, e), 0n, 1n), Nat.add(Bool.pick(Nat, filled(r, f), 0n, 1n),
      Nat.add(Bool.pick(Nat, filled(r, g), 0n, 1n), Nat.add(Bool.pick(Nat, filled(r, h), 0n, 1n),
      Nat.add(Bool.pick(Nat, filled(r, i), 0n, 1n), Bool.pick(Nat, filled(r, j), 0n, 1n))))))))))

# The row list agrees with the columns on the n rows from r up.
def rows_ok(n: Nat, rows: +List<Nat>, +board: Board, +r: Nat) -> Bool:
  match n rows:
    case 0n _: True{}
    case 1n+p Nil{}: Bool.and(Nat.is_eq(empties(r, board), 10n), rows_ok(p, [], board, 1n+r))
    case 1n+p Con{x, rest}: Bool.and(Nat.is_eq(empties(r, board), x), rows_ok(p, rest, board, 1n+r))

# A live board of the game: columns of at most 20 rows, no full row and a row
# list that matches the columns.
def normal(+board: Board) -> Bool:
  match board:
    case Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, +rows}:
      Bool.and(Bool.and(col_ok(a), Bool.and(col_ok(b), Bool.and(col_ok(c), Bool.and(col_ok(d),
        Bool.and(col_ok(e), Bool.and(col_ok(f), Bool.and(col_ok(g), Bool.and(col_ok(h),
        Bool.and(col_ok(i), col_ok(j)))))))))),
        Bool.and(no_full(Board{a, b, c, d, e, f, g, h, i, j, rows}, 20n), rows_ok(24n, rows, Board{a, b, c, d, e, f, g, h, i, j, rows}, 0n)))

# ---------------------------------------------------------------------------
# Exact equality, for memo hits in a guided replay.

# Nat.is_eq without the Cmp detour.
def eqn(a: Nat, b: Nat) -> Bool:
  match a b:
    case 0n 0n: True{}
    case 1n+p 1n+q: eqn(p, q)
    case _ _: False{}

def holes_same(xs: +List<Nat>, ys: +List<Nat>) -> Bool:
  match xs ys:
    case Nil{} Nil{}: True{}
    case Con{x, xr} Con{y, yr}: Bool.and(eqn(x, y), holes_same(xr, yr))
    case _ _: False{}

def col_same(x: Col, y: Col) -> Bool:
  match x y:
    case Col{h, hs} Col{k, ks}: Bool.and(eqn(h, k), holes_same(hs, ks))

def same(x: Board, y: Board) -> Bool:
  match x y:
    case Board{a, b, c, d, e, f, g, h, i, j, rows} Board{p, q, r, s, t, u, v, w, k, l, others}:
      Bool.and(col_same(a, p), Bool.and(col_same(b, q), Bool.and(col_same(c, r), Bool.and(col_same(d, s),
      Bool.and(col_same(e, t), Bool.and(col_same(f, u), Bool.and(col_same(g, v), Bool.and(col_same(h, w),
      Bool.and(col_same(i, k), col_same(j, l))))))))))
