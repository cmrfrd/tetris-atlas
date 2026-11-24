import Base
import ../Tetris/Game.bend as Game

def board(value: Game.Board) -> Game.Board:
  Game.Board{a, b, c, d, e, f, g, h, i, j} = value
  Game.Board{j, i, h, g, f, e, d, c, b, a}

def piece(value: Game.Piece) -> Game.Piece:
  match value:
    case Game.S{}: Game.Z{}
    case Game.Z{}: Game.S{}
    case Game.L{}: Game.J{}
    case Game.J{}: Game.L{}
    case other: other

# Game's L and J quarter-turn labels already pair as horizontal mirrors.
def rotation(value: Game.Piece, turn: Game.Rotation) -> Game.Rotation:
  match value turn:
    case Game.T{} Game.R90{}: Game.R270{}
    case Game.T{} Game.R270{}: Game.R90{}
    case _ other: other

# Reverse occupied shape columns only. The unused right padding stays in place.
def shape(value: Game.Shape) -> Game.Shape:
  match value:
    case Game.Shape{a, b, c, d, 2n}: Game.Shape{b, a, c, d, 2n}
    case Game.Shape{a, b, c, d, 3n}: Game.Shape{c, b, a, d, 3n}
    case Game.Shape{a, b, c, d, 4n}: Game.Shape{d, c, b, a, 4n}
    case other: other

def cleared(result: Game.Board & Nat) -> Game.Board & Nat:
  (value, count) = result
  (board(value), count)

def column(width: Nat, left: Nat) -> Nat:
  Nat.sub(Nat.sub(10n, width), left)

# The supplied turn already records the draw. Bag permutation is separate.
def placement_outcome(value: Game.Outcome) -> Game.Outcome:
  match value:
    case Game.Invalid{}: Game.Invalid{}
    case Game.TopOut{}: Game.TopOut{}
    case Game.Played{Game.State{value, remaining}, count}:
      Game.Played{Game.State{board(value), remaining}, count}
