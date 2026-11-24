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

# Low bits are O, I, S, Z, T, L, J. Preserve all other raw bits.
def mask(value: U32) -> U32:
  U32{WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}} = value
  U32{WCon{o, WCon{i, WCon{z, WCon{s, WCon{t, WCon{j, WCon{l, rest}}}}}}}}

def state(value: Game.State) -> Game.State:
  Game.State{value, remaining} = value
  Game.State{board(value), mask(remaining)}

def turn(value: Game.Turn) -> Game.Turn:
  Game.Turn{value, remaining, current} = value
  Game.Turn{board(value), mask(remaining), piece(current)}

def drawn(value: Maybe<&2, Game.Turn>) -> Maybe<&2, Game.Turn>:
  match value:
    case None{}: None{}
    case Some{value}: Some{turn(value)}

def remap_remaining(value: Game.Outcome) -> Game.Outcome:
  match value:
    case Game.Invalid{}: Game.Invalid{}
    case Game.TopOut{}: Game.TopOut{}
    case Game.Played{Game.State{value, remaining}, count}:
      Game.Played{Game.State{value, mask(remaining)}, count}

def outcome(value: Game.Outcome) -> Game.Outcome:
  remap_remaining(placement_outcome(value))
