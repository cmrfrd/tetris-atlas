import Base
import ../Tetris/Game.bend as G
import ./Policy.bend as Policy
import ./Predecessor.bend as Predecessor
import ./Placement.bend as P
import ./Occupancy.bend as O
import ./Submasks.bend as Masks
import ./ParentRestore.bend as Restore

# Factor the finite carrier so a caller need retain only one <=16-board bucket.
def actions() -> +List<Policy.AtlasMove>:
  Predecessor.candidates()

def shifts() -> +List<Nat>:
  [8n,9n,10n,11n,12n,13n,14n,15n,16n,17n,18n,19n,
   20n,21n,22n,23n,24n,25n,26n,27n,28n,29n,30n,31n]

def sprite(piece: G.Piece,move: Policy.AtlasMove,shift: Nat) -> G.Board:
  Policy.AtlasMove{rotation,column} = move
  P.sprite_board(G.shape(piece,rotation),column,shift)

def masks(+piece: G.Piece,+move: Policy.AtlasMove,+shift: Nat) -> +List<U32>:
  Masks.masks(U32.and(U32.shrn(4026531840,shift),O.rows(sprite(piece,move,shift))))

def restore_all(+child: G.Board,+sprite: G.Board,removed: +List<U32>) -> +List<G.Board>:
  match removed:
    case Nil{}: Nil{}
    case Con{head,tail}: Con{Restore.restore(child,head,sprite),restore_all(child,sprite,tail)}

def parents(child: G.Board,+piece: G.Piece,+move: Policy.AtlasMove,+shift: Nat) -> +List<G.Board>:
  restore_all(child,sprite(piece,move,shift),masks(piece,move,shift))

def ShiftMember(+shift: Nat,values: +List<Nat>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head,tail}: Either<&2,&2,{shift == head : Nat},ShiftMember(shift,tail)>

def BoardMember(+board: G.Board,values: +List<G.Board>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head,tail}: Either<&2,&2,{board == head : G.Board},BoardMember(board,tail)>

# This carrier includes unfiltered candidates; actual Game.play must check legality.
def Covered(+child: G.Board,+piece: G.Piece,parent: G.Board,+move: Policy.AtlasMove,+shift: Nat) -> Type:
  Predecessor.ActionMember(move,actions()) & ShiftMember(shift,shifts()) & BoardMember(parent,parents(child,piece,move,shift))
