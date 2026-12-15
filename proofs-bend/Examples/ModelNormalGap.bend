# A normal model board whose played board is not normal.
#
# `M.normal` checks the row list on rows 0..23 only. The list below carries
# an extra entry 0 at index 24 (row 24 really has 10 empties). An upright I
# in column 0 fills rows 0..3 there and clears row 0; the walk keeps the
# list's tail, so after the clear the stray entry lands at index 23, inside
# the checked range, and the played board fails `M.normal`:
#
#   rows    [1, 10 x 23, 0]  ->  [9, 9, 9, 10 x 20, 0]   (index 23 reads 0)
#
# So "a played normal board is normal again" needs a further premise, for
# example a row list of at most 24 entries. `M.play` itself is unaffected
# (Proofs/ModelPlaySame.bend proves it equal to `G.play` on every normal
# board): the walk reads only list entries below row 24.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M

def one() -> M.Col:
  M.Col{1n, []}

def board() -> M.Board:
  M.Board{M.Col{0n, []}, one(), one(), one(), one(), one(), one(), one(), one(), one(),
    [1n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 10n, 0n]}

# True for an invalid or lost move, else whether the played board is normal.
def played_normal(out: M.Out) -> Bool:
  match out:
    case M.MBad{}: True{}
    case M.MLost{}: True{}
    case M.MOk{b, lines}: M.normal(b)

# Guarantees: the board above is accepted by `M.normal`.
# Why it matters: the counterexample starts from a normal board.
law gap_normal:
  {M.normal(board()) == True{} : Bool}

def gap_normal():
  {==}

# Guarantees: an upright I in column 0 of that board clears one row and gives a board `M.normal` rejects.
# Why it matters: normality alone is not kept by a played move; the invariant needs a premise on the row list's length.
law gap_played_not_normal:
  {played_normal(M.play(board(), G.I{}, G.R90{}, 0n)) == False{} : Bool}

def gap_played_not_normal():
  {==}
