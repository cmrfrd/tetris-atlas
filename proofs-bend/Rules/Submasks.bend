import Base
import ../Tetris/Game.bend as G
import ./Cells.bend as C
import ./Placement.bend as P
import ./Occupancy.bend as O
import ./RowSupport.bend as Support

def prefix(+n: Nat,+bit: Bool,values: +List<Word(n)>) -> +List<Word(1n+n)>:
  match values:
    case Nil{}: Nil{}
    case Con{head,tail}: Con{WCon{bit,head},prefix(n,bit,tail)}

def expand(+n: Nat,values: +List<Word(n)>) -> +List<Word(1n+n)>:
  match values:
    case Nil{}: Nil{}
    case Con{+head,tail}: Con{WCon{False{},head},Con{WCon{True{},head},expand(n,tail)}}

# Internal general enumerator: output grows exponentially with support popcount.
def words(n: Nat,allowed: Word(n)) -> +List<Word(n)>:
  match n:
    case 0n: [WNil{}]
    case 1n++p:
      match allowed:
        case WCon{False{},tail}: prefix(p,False{},words(p,tail))
        case WCon{True{},tail}: expand(p,words(p,tail))

def wrap(values: +List<Word(32n)>) -> +List<U32>:
  match values:
    case Nil{}: Nil{}
    case Con{head,tail}: Con{U32{head},wrap(tail)}

def masks(allowed: U32) -> +List<U32>:
  U32{bits} = allowed
  wrap(words(32n,bits))

# The game-facing carrier never exceeds four support rows, including raw clipping.
def support(+board: G.Board,+shape: G.Shape,+column: Nat) -> U32:
  U32.and(P.merge_band(board,shape,column),O.rows(Support.sprite(board,shape,column)))

def actual(board: G.Board,shape: G.Shape,column: Nat) -> +List<U32>:
  masks(support(board,shape,column))

# Proof-facing membership preserves actual list equality, without a second equality test.
def WordMember(+n: Nat,+value: Word(n),values: +List<Word(n)>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head,tail}: Either<&2,&2,{value == head : Word(n)},WordMember(n,value,tail)>

def Member(+value: U32,values: +List<U32>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head,tail}: Either<&2,&2,{value == head : U32},Member(value,tail)>
