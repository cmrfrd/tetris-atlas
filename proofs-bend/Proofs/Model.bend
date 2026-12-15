# The bridge from the cheap board model (Tetris/Model.bend) to the game.
#
# `ModelPlaySame` is the statement a kernel replay on the model needs: on a
# normal model board, a model move decodes to exactly the `G.play` outcome.
# It is stated here as a type and proven for every move by
# `model_play_same` and `model_play_same_holds` (Proofs/ModelPlaySame.bend;
# the clearing case is Proofs/ModelWet.bend and ModelWetCol.bend). Open:
# that a played board is normal again (fact 9). As stated with `M.normal`
# alone that is false: `M.normal` reads the row list on rows 0..23 only, and
# a stray entry past row 23 moves into that range after a clear
# (Examples/ModelNormalGap.bend). The native cross-check
# Examples/RunModelCheck.bend compares both sides on real strategy boards;
# that is evidence, not a proof. The laws below are the shape facts.
#
# How the statement splits (see the worker report for the plan):
#   1. validity: same widths, so the same column-range test  (model_width_same)
#   2. invalid moves give Invalid on both sides
#   3. column height: G.height(M.word(col)) == h on a normal column
#   4. landing: G.distance(shape column, word) == 28 + bottom - h, and the
#      minimum over the window is 28 - M.base
#   5. placement: each placed G column word == M.word(M.put(...))
#   6. full rows: the walk `M.fill` returns exactly the set bits of
#      G.full_rows(placed), given the row-list invariant of `M.normal`
#   7. clear: G.clear on those rows == M.word of M.clear_col per column
#   8. loss: G.is_lost == M.is_lost on cleared boards, and the shortcut
#      `20 < base + height` when nothing clears (needs `M.normal`)
#   9. normal boards stay normal after a played move (open; needs a premise
#      on the row list's length, see Examples/ModelNormalGap.bend)
# Facts 3-8 are per column over heights at most 24 and hole lists of a
# normal column; Proofs/FastPlay.bend already reduces G.play to bit walks.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M

def ModelPlaySame() -> Type:
  @+board: M.Board -> @+remaining: U32 -> @+piece: G.Piece -> @+rotation: G.Rotation -> @+column: Nat ->
  @live: {M.normal(board) == True{} : Bool} ->
  {M.decode_out(M.play(board, piece, rotation, column), remaining) == G.play(G.Turn{M.decode(board), remaining, piece}, rotation, column) : G.Outcome}

def g_width(s: G.Shape) -> Nat:
  match s:
    case G.Shape{a, b, c, d, width}: width

def m_width(s: M.Shape) -> Nat:
  match s:
    case M.Shape{p, q, r, t, width, height, cells}: width

# ===========================================================================
# 1. Shapes
# ===========================================================================

# Guarantees: every piece and rotation has the same width in the model as in `G.shape`.
# Why it matters: both sides reject exactly the same columns (fact 1 of the bridge).
law model_width_same:
  for piece: G.Piece
  for rotation: G.Rotation
  {m_width(M.shape(piece, rotation)) == g_width(G.shape(piece, rotation)) : Nat}

def model_width_same(piece, rotation):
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

# Guarantees: the empty model board decodes to `G.empty()`.
# Why it matters: a replay that starts from the empty board starts from the game's board.
law model_empty_same:
  {M.decode(M.empty()) == G.empty() : G.Board}

def model_empty_same():
  {==}
