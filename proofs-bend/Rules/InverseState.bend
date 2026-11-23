import Base
import ../Tetris/Game.bend as G
import ./Policy.bend as P
import ./State.bend as State
import ./Equality.bend as E
import ./InverseGrid.bend as Grid

# A raw candidate pair; actual draw/replay rejects inapplicable refill cases.
def bags(after: U32,piece: G.Piece) -> +List<U32>:
  [0,U32.or(after,G.piece_mask(piece))]

def replay(parent: G.State,piece: G.Piece,move: P.AtlasMove) -> G.Outcome:
  P.AtlasMove{rotation,column} = move
  State.play_draw(G.draw(parent,piece),rotation,column)

def matches(+child: G.State,outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state,lines}: E.state_same(state,child)

def accept_if(child: G.State,parent: G.State,piece: G.Piece,move: P.AtlasMove,valid: Bool) -> Bool:
  match valid:
    case False{}: False{}
    case True{}: matches(child,replay(parent,piece,move))

def accept(+child: G.State,+parent: G.State,piece: G.Piece,move: P.AtlasMove) -> Bool:
  accept_if(child,parent,piece,move,P.node_valid(parent))

def lift(+before: U32,boards: +List<G.Board>) -> +List<G.State>:
  match boards:
    case Nil{}: Nil{}
    case Con{head,tail}: Con{G.State{head,before},lift(before,tail)}

def bucket(+child: G.State,before: U32,piece: G.Piece,move: P.AtlasMove,shift: Nat) -> +List<G.State>:
  lift(before,Grid.parents(State.state_board(child),piece,move,shift))

def BagMember(+before: U32,values: +List<U32>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head,tail}: Either<&2,&2,{before == head : U32},BagMember(before,tail)>

def Member(+parent: G.State,values: +List<G.State>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head,tail}: Either<&2,&2,{parent == head : G.State},Member(parent,tail)>

def Edge(+child: G.State,+parent: G.State,+piece: G.Piece,+move: P.AtlasMove) -> Type:
  State.StateValid(parent) & Exists(Nat,lines => {replay(parent,piece,move) == G.Played{child,lines} : G.Outcome})

# Four independent witnesses: geometry, prior bag, exact state candidate, replay.
def Covered(+child: G.State,+piece: G.Piece,+parent: G.State,+move: P.AtlasMove,+shift: Nat) -> Type:
  Grid.Covered(State.state_board(child),piece,State.state_board(parent),move,shift) &
  BagMember(State.state_bag(parent),bags(State.state_bag(child),piece)) &
  Member(parent,bucket(child,State.state_bag(parent),piece,move,shift)) &
  {accept(child,parent,piece,move) == True{} : Bool}
