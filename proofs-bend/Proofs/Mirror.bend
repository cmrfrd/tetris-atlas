import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Placement.bend as Placement
import ../Tetris/Reflection.bend as Reflection
import ../Tetris/Mirror.bend as M
import ./Reflection.bend as Spatial
import ./ReflectionBag.bend as Bag
import ./ReflectionGame.bend as Game
import ./ReflectionPolicy.bend as Turns

# 1. Mirror involutions

# Guarantees: mirroring a board twice returns the same ten columns.
# Why it matters: the mirror pairs boards, so one board stands for its pair.
law board_involution:
  for b: G.Board
  {M.board(M.board(b)) == b : G.Board}
def board_involution(b):
  Spatial.board_involution(b)

# Guarantees: mirroring a piece twice returns the same piece.
# Why it matters: S/Z and L/J pair up and O, I, T are their own mirrors.
law piece_involution:
  for p: G.Piece
  {M.piece(M.piece(p)) == p : G.Piece}
def piece_involution(p):
  Bag.piece_involution(p)

# Guarantees: swapping the S/Z and L/J bag bits twice returns every 32-bit mask, valid or not.
# Why it matters: the bag map is a bijection, so no bag state is lost by reflection.
law mask_involution:
  for m: U32
  {M.mask(M.mask(m)) == m : U32}
def mask_involution(m):
  Bag.mask_involution(m)

# Guarantees: mirroring a complete state twice returns it.
# Why it matters: state orbits under reflection have one or two members.
law state_involution:
  for s: G.State
  {M.state(M.state(s)) == s : G.State}
def state_involution(s):
  Game.state_involution(s)

# Guarantees: mirroring a visible turn twice returns it.
# Why it matters: a mirrored reply can be mapped back to the original turn.
law turn_involution:
  for t: G.Turn
  {M.turn(M.turn(t)) == t : G.Turn}
def turn_involution(t):
  Turns.turn_involution(t)

# 2. Mirrored play

def width_mirror(+piece: G.Piece, +rotation: G.Rotation) ->
  {M.width(M.piece(piece), Reflection.rotation(piece, rotation)) == M.width(piece, rotation) : Nat}:
  match piece rotation:
    case G.O{} G.R0{}: {==}
    case G.O{} G.R90{}: {==}
    case G.O{} G.R180{}: {==}
    case G.O{} G.R270{}: {==}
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

# A column past the right wall is rejected whatever the board.
def misfit_shape(board: G.Board, remaining: U32, +shape: G.Shape, +x: Nat,
  misfit: {Nat.is_le(x, Nat.sub(10n, Placement.shape_width(shape))) == False{} : Bool}) ->
  {G.play_shape(board, remaining, shape, x) == G.Invalid{} : G.Outcome}:
  match shape:
    case G.Shape{a, b, c, d, +width}:
      %Equal.sym(Bool, Nat.is_le(x, Nat.sub(10n, width)), False{}, misfit) :
        {G.play_if(board, remaining, G.Shape{a, b, c, d, width}, x, _) == G.Invalid{} : G.Outcome}
      {==}

def fit_cases(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +x: Nat, fits: Bool,
  +same: {Nat.is_le(x, Nat.sub(10n, M.width(piece, rotation))) == fits : Bool}) ->
  {P.play_move(M.turn(G.Turn{board, remaining, piece}), M.move(piece, P.AtlasMove{rotation, x})) ==
    M.outcome(P.play_move(G.Turn{board, remaining, piece}, P.AtlasMove{rotation, x})) : G.Outcome}:
  match fits:
    case True{}:
      %Equal.sym(Bool, Nat.is_le(x, Nat.sub(10n, M.width(piece, rotation))), True{}, same) :
        {G.play(M.turn(G.Turn{board, remaining, piece}), Reflection.rotation(piece, rotation),
          M.column_if(M.width(piece, rotation), x, _)) ==
          M.outcome(G.play(G.Turn{board, remaining, piece}, rotation, x)) : G.Outcome}
      Equal.sym(G.Outcome, Reflection.outcome(G.play(G.Turn{board, remaining, piece}, rotation, x)),
        G.play(Reflection.turn(G.Turn{board, remaining, piece}), Reflection.rotation(piece, rotation),
          Reflection.column(M.width(piece, rotation), x)),
        Game.play(G.Turn{board, remaining, piece}, rotation, x, same))
    case False{}:
      +mirrored = G.shape(M.piece(piece), Reflection.rotation(piece, rotation))
      +original = G.shape(piece, rotation)
      +misfit = Equal.trans(Bool, Nat.is_le(x, Nat.sub(10n, Placement.shape_width(mirrored))),
        Nat.is_le(x, Nat.sub(10n, M.width(piece, rotation))), False{},
        Equal.cong(Nat, Bool, n => Nat.is_le(x, Nat.sub(10n, n)), Placement.shape_width(mirrored),
          M.width(piece, rotation), width_mirror(piece, rotation)),
        same)
      %Equal.sym(Bool, Nat.is_le(x, Nat.sub(10n, M.width(piece, rotation))), False{}, same) :
        {G.play(M.turn(G.Turn{board, remaining, piece}), Reflection.rotation(piece, rotation),
          M.column_if(M.width(piece, rotation), x, _)) ==
          M.outcome(G.play(G.Turn{board, remaining, piece}, rotation, x)) : G.Outcome}
      Equal.trans(G.Outcome, G.play_shape(M.board(board), M.mask(remaining), mirrored, x), G.Invalid{},
        M.outcome(G.play_shape(board, remaining, original, x)),
        misfit_shape(M.board(board), M.mask(remaining), mirrored, x, misfit),
        Equal.sym(G.Outcome, M.outcome(G.play_shape(board, remaining, original, x)), G.Invalid{},
          Equal.cong(G.Outcome, G.Outcome, o => M.outcome(o), G.play_shape(board, remaining, original, x), G.Invalid{},
            misfit_shape(board, remaining, original, x, same))))

# Guarantees: for every turn and every move, including columns that do not fit and plays that top out, playing the mirrored move on the mirrored turn gives the mirrored outcome; the line count is unchanged.
# Why it matters: a reply found for one board of a mirror pair is a reply for the other, so families need one board per pair.
law play_mirror:
  for turn: G.Turn
  for move: P.AtlasMove
  {P.play_move(M.turn(turn), M.move(M.current(turn), move)) == M.outcome(P.play_move(turn, move)) : G.Outcome}
def play_mirror(turn, move):
  match turn move:
    case G.Turn{+board, +remaining, +piece} P.AtlasMove{+rotation, +x}:
      fit_cases(board, remaining, piece, rotation, x, Nat.is_le(x, Nat.sub(10n, M.width(piece, rotation))), {==})

# 3. Mirrored draws

# Guarantees: drawing the mirrored piece from the mirrored state is the mirror of the original draw, including a rejected draw and bag refill.
# Why it matters: the environment's legal draws correspond one to one across a mirror pair.
law draw_mirror:
  for s: G.State
  for p: G.Piece
  {G.draw(M.state(s), M.piece(p)) == M.drawn(G.draw(s, p)) : Maybe<&2, G.Turn>}
def draw_mirror(s, p):
  Equal.sym(Maybe<&2, G.Turn>, Reflection.drawn(G.draw(s, p)), G.draw(Reflection.state(s), Reflection.piece(p)),
    Bag.draw(s, p))

# 4. Mirrored admission

def bag_high_bits(bag: U32) ->
  {U32.shrn(bag, 7n) == U32.shrn(M.mask(bag), 7n) : U32}:
  match bag:
    case U32{WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}}: {==}

# Guarantees: a state passes the node check exactly when its mirror does: no full row, no cell above row 20, no bag bit above bit 6.
# Why it matters: membership tests built on node_valid treat both boards of a mirror pair alike.
law valid_mirror:
  for s: G.State
  {P.node_valid(M.state(s)) == P.node_valid(s) : Bool}
def valid_mirror(s):
  match s:
    case G.State{+board, +bag}:
      %Spatial.full_rows(board) :
        {Bool.and(U32.is_zero(_), Bool.and(Bool.not(G.is_lost(M.board(board))), U32.is_zero(U32.shrn(M.mask(bag), 7n)))) ==
          P.node_valid(G.State{board, bag}) : Bool}
      %Spatial.loss(board) :
        {Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(_), U32.is_zero(U32.shrn(M.mask(bag), 7n)))) ==
          P.node_valid(G.State{board, bag}) : Bool}
      %bag_high_bits(bag) :
        {Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(_))) ==
          P.node_valid(G.State{board, bag}) : Bool}
      {==}
