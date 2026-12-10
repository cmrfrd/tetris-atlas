# Left-right mirror of the game, packaged for symmetry reductions.
# Board, piece, bag mask, state and turn are the maps of Reflection.bend.
# The move map differs from ReflectionPolicy.move only for columns that
# do not fit: those stay where they are, so both plays are Invalid.
import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Placement.bend as Placement
import ./Reflection.bend as Reflection

# Board{a..j} becomes Board{j..a}.
def board(value: G.Board) -> G.Board:
  Reflection.board(value)

# S and Z swap, L and J swap; O, I and T are fixed.
def piece(value: G.Piece) -> G.Piece:
  Reflection.piece(value)

# Swap the S/Z and L/J bits of a bag mask; all other bits are kept.
def mask(value: U32) -> U32:
  Reflection.mask(value)

def state(value: G.State) -> G.State:
  Reflection.state(value)

def turn(value: G.Turn) -> G.Turn:
  Reflection.turn(value)

def drawn(value: Maybe<&2, G.Turn>) -> Maybe<&2, G.Turn>:
  Reflection.drawn(value)

def outcome(value: G.Outcome) -> G.Outcome:
  Reflection.outcome(value)

def current(value: G.Turn) -> G.Piece:
  G.Turn{cells, remaining, drawn} = value
  drawn

# Occupied width of the piece in that rotation.
def width(piece: G.Piece, rotation: G.Rotation) -> Nat:
  Placement.shape_width(G.shape(piece, rotation))

def column_if(span: Nat, left: Nat, fits: Bool) -> Nat:
  match fits:
    case True{}: Reflection.column(span, left)
    case False{}: left

# A fitting left column x becomes 10 - width - x; a column that does not
# fit is kept, and it does not fit the mirrored shape either.
def column(+span: Nat, +left: Nat) -> Nat:
  column_if(span, left, Nat.is_le(left, Nat.sub(10n, span)))

# T swaps R90 and R270; every other label already names the mirrored shape.
def move(+kind: G.Piece, choice: P.AtlasMove) -> P.AtlasMove:
  P.AtlasMove{+rotation, left} = choice
  P.AtlasMove{Reflection.rotation(kind, rotation), column(width(kind, rotation), left)}

# The mirror of a candidate list for a turn holding `kind`, in the same order.
def moves(+kind: G.Piece, list: +List<P.AtlasMove>) -> +List<P.AtlasMove>:
  match list:
    case Nil{}: Nil{}
    case Con{choice, rest}: Con{move(kind, choice), moves(kind, rest)}
