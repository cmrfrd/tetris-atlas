import Base
import ../Tetris/CodecRoofCount.bend as Count

def Exact(~factor: Nat -> Count.Row -> +List<Count.Term>) -> Type:
  @+width: Nat -> @+row: Count.Row -> {Count.factor(width,row) == factor(width,row) : +List<Count.Term>}
