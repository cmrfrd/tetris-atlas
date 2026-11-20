import Base
import ../Tetris/Game.bend as G
import ./State.bend as R

type BagDraw is Data:
  BagDraw{piece: G.Piece, remaining: U32}

def length(records: +List<BagDraw>) -> Nat:
  match records:
    case Nil{}: 0n
    case Con{head, tail}: 1n+length(tail)

# One epoch: each recorded step is an actual accepted draw from a nonempty bag.
# Refilling belongs between epochs, never inside one.
def Epoch(+start: U32, records: +List<BagDraw>, +end: U32) -> Type:
  match records:
    case Nil{}: {start == end : U32}
    case Con{BagDraw{+piece, +remaining}, +tail}:
      {U32.is_zero(start) == False{} : Bool} &
      {G.draw(G.State{G.empty(), start}, piece) == Some{G.Turn{G.empty(), remaining, piece}} : Maybe<&2, G.Turn>} &
      Epoch(remaining, tail, end)

type PlayRecord is Data:
  PlayRecord{piece: G.Piece, rotation: G.Rotation, column: Nat, next: G.State, lines: Nat}

def plays(records: +List<PlayRecord>) -> Nat:
  match records:
    case Nil{}: 0n
    case Con{head, tail}: 1n+plays(tail)

def cleared(records: +List<PlayRecord>) -> Nat:
  match records:
    case Nil{}: 0n
    case Con{PlayRecord{piece, rotation, column, next, lines}, tail}: Nat.add(lines, cleared(tail))

# Every step must be an actual accepted draw followed by actual successful play.
def GameHistory(records: +List<PlayRecord>, +start: G.State, +end: G.State) -> Type:
  match records:
    case Nil{}: {start == end : G.State}
    case Con{PlayRecord{+piece, +rotation, +column, +next, +lines}, +tail}:
      {R.play_draw(G.draw(start, piece), rotation, column) == G.Played{next, lines} : G.Outcome} &
      GameHistory(tail, next, end)
