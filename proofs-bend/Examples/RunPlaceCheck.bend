# Native engine cross-check: random placements through G.play.
#
#   place-check N SEED
#
# Prints one line per placement, in the format of `complete place N SEED`
# (proofs-bend/search-c/complete.c):
#
#   c0 .. c9 PIECE ROTATION COLUMN : I                  invalid column
#   c0 .. c9 PIECE ROTATION COLUMN : T                  top out
#   c0 .. c9 PIECE ROTATION COLUMN : P LINES d0 .. d9   played, rows cleared
#
# Boards and moves come from the xorshift32 generator below (13, 17, 5),
# drawn in a fixed order, so the C program and this file see the same
# inputs; `cmp` of the two outputs compares the C engine with G.play.
# Per placement: a base height (mod 21), a row mask, then for each column a
# height offset (mod 5, height = base + offset - 2 clamped to 0..20) and a
# cell word (or-ed with the row mask, cut to the height, top cell set),
# then the piece (mod 7), rotation (mod 4) and column (mod 11).

import Base
import ../Tetris/Game.bend as G

def next(+x: U32) -> U32:
  +a = U32.xor(x, U32.shln(x, 13n))
  +b = U32.xor(a, U32.shrn(a, 17n))
  U32.xor(b, U32.shln(b, 5n))

def steps(n: Nat, x: U32) -> U32:
  match n:
    case 0n: x
    case 1n+p: steps(p, next(x))

def lowered(+s: U32) -> U32:
  Bool.pick(U32, U32.is_lt(s, 2), 0, (s - 2 : U32))

def top_cell(+h: U32) -> U32:
  Bool.pick(U32, U32.is_zero(h), 0, U32.shln(1, U32.to_nat((h - 1 : U32))))

def cut(+h: U32) -> U32:
  (U32.shln(1, U32.to_nat(h)) - 1 : U32)

def column_of(+height: U32, cell: U32, +rows: U32) -> U32:
  U32.or(U32.and(U32.or(cell, rows), cut(height)), top_cell(height))

# Column k reads draws 3 + 2k (offset) and 4 + 2k (cells) after x.
def column(+k: Nat, +x: U32, +base: U32, +rows: U32) -> U32:
  +offset = U32.mod(steps(Nat.add(3n, Nat.mul(2n, k)), x), 5)
  column_of(U32.min(lowered((base + offset : U32)), 20), steps(Nat.add(4n, Nat.mul(2n, k)), x), rows)

def board_at(+x: U32) -> G.Board:
  +base = U32.mod(steps(1n, x), 21)
  +rows = steps(2n, x)
  G.Board{column(0n, x, base, rows), column(1n, x, base, rows), column(2n, x, base, rows), column(3n, x, base, rows),
    column(4n, x, base, rows), column(5n, x, base, rows), column(6n, x, base, rows), column(7n, x, base, rows),
    column(8n, x, base, rows), column(9n, x, base, rows)}

def piece_of(n: Nat) -> G.Piece:
  match n:
    case 0n: G.O{}
    case 1n: G.I{}
    case 2n: G.S{}
    case 3n: G.Z{}
    case 4n: G.T{}
    case 5n: G.L{}
    case _: G.J{}

def rotation_of(n: Nat) -> G.Rotation:
  match n:
    case 0n: G.R0{}
    case 1n: G.R90{}
    case 2n: G.R180{}
    case _: G.R270{}

def piece_text(piece: G.Piece) -> String:
  match piece:
    case G.O{}: "O"
    case G.I{}: "I"
    case G.S{}: "S"
    case G.Z{}: "Z"
    case G.T{}: "T"
    case G.L{}: "L"
    case G.J{}: "J"

def board_words(board: G.Board) -> String:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  String.join([U32.show(a), U32.show(b), U32.show(c), U32.show(d), U32.show(e),
    U32.show(f), U32.show(g), U32.show(h), U32.show(i), U32.show(j)], " ")

def outcome_text(outcome: G.Outcome) -> String:
  match outcome:
    case G.Invalid{}: " I"
    case G.TopOut{}: " T"
    case G.Played{G.State{board, remaining}, lines}: " P " ++ Nat.show(lines) ++ " " ++ board_words(board)

# One placement from generator state x; the next placement starts at
# steps(25, x).
def line_of(+x: U32) -> String:
  +board = board_at(x)
  +piece = piece_of(U32.to_nat(U32.mod(steps(23n, x), 7)))
  +rot = U32.to_nat(U32.mod(steps(24n, x), 4))
  +col = U32.to_nat(U32.mod(steps(25n, x), 11))
  board_words(board) ++ " " ++ piece_text(piece) ++ " " ++ Nat.show(rot) ++ " " ++ Nat.show(col) ++ " :" ++
    outcome_text(G.play(G.Turn{board, 0, piece}, rotation_of(rot), col))

def block(n: Nat, +x: U32) -> +List<String>:
  match n:
    case 0n: []
    case 1n+p: Con{line_of(x), block(p, steps(25n, x))}

def jump(n: Nat, x: U32) -> U32:
  match n:
    case 0n: x
    case 1n+p: jump(p, steps(25n, x))

def run(fuel: Nat, +left: Nat, +x: U32) -> IO(Unit):
  match fuel:
    case 0n: IO.pure(Unit, Unit{})
    case 1n+more:
      +size = Nat.min(left, 1000n)
      Bool.pick(IO(Unit), Nat.is_eq(size, 0n), IO.pure(Unit, Unit{}),
        do IO<Unit>:
          IO.print(String.join(block(size, x), "\n"))
          run(more, Nat.sub(left, size), jump(size, x)))

def start(n: Maybe<&2, Nat>, seed: Maybe<&2, U32>) -> IO(Unit):
  match n seed:
    case Some{+count} Some{+s}: run(1n+count, count, Bool.pick(U32, U32.is_zero(s), 1, s))
    case _ _: IO.die(Unit, 2, "usage: place-check N SEED")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case [exe, n, seed]: start(Nat.read(n), U32.read(seed))
    case _: IO.die(Unit, 2, "usage: place-check N SEED")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
