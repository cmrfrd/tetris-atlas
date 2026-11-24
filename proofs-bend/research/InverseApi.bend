# Pure research bridge to the existing, proved candidate carrier; no new game model.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/InverseGrid.bend as Grid
import ../Tetris/InverseState.bend as I

def actions() -> +List<P.AtlasMove>: Grid.actions()
def shifts() -> +List<Nat>: Grid.shifts()
def bags(after: U32,piece: G.Piece) -> +List<U32>: I.bags(after,piece)
def bucket(child: G.State,before: U32,piece: G.Piece,move: P.AtlasMove,shift: Nat) -> +List<G.State>:
  I.bucket(child,before,piece,move,shift)
def accept(child: G.State,parent: G.State,piece: G.Piece,move: P.AtlasMove) -> Bool:
  I.accept(child,parent,piece,move)
def replay(parent: G.State,piece: G.Piece,move: P.AtlasMove) -> G.Outcome:
  I.replay(parent,piece,move)
