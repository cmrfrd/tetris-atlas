import Base
import ../Tetris/Game.bend as G
import ./History.bend as H
import ./State.bend as S

def append(records: +List<H.BagDraw>, +suffix: +List<H.BagDraw>) -> +List<H.BagDraw>:
  match records:
    case Nil{}: suffix
    case Con{head, tail}: Con{head, append(tail, suffix)}

def flatten(batches: +List<+List<H.BagDraw>>) -> +List<H.BagDraw>:
  match batches:
    case Nil{}: []
    case Con{head, tail}: append(head, flatten(tail))

# Unlike Epoch, this continuous trace permits automatic refill at mask zero.
def Run(records: +List<H.BagDraw>, +start: U32, +end: U32) -> Type:
  match records:
    case Nil{}: {start == end : U32}
    case Con{H.BagDraw{+piece, +remaining}, +tail}:
      {G.draw(G.State{G.empty(), start}, piece) == Some{G.Turn{G.empty(), remaining, piece}} : Maybe<&2, G.Turn>} &
      Run(tail, remaining, end)

def end_mask(batches: +List<+List<H.BagDraw>>) -> U32:
  match batches:
    case Nil{}: 127
    case Con{head, tail}: 0

def project(records: +List<H.PlayRecord>) -> +List<H.BagDraw>:
  match records:
    case Nil{}: []
    case Con{H.PlayRecord{piece, rotation, column, next, lines}, tail}:
      Con{H.BagDraw{piece, S.state_bag(next)}, project(tail)}
