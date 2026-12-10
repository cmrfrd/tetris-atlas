import Base
import ../Tetris/Game.bend as G
import ../Tetris/OpeningBoundary.bend as Boundary
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R

# The five lanes from left to right hold Z/T, I, S, O, and L/J.
# The two shared lanes observe only which partner has already been drawn.
def remaining(mask: U32, piece: G.Piece) -> Bool:
  U32.is_ne(U32.and(mask,G.piece_mask(piece)),0)

def move(piece: G.Piece, bag: U32) -> P.AtlasMove:
  match piece:
    case G.O{}: P.AtlasMove{G.R0{},5n}
    case G.I{}: P.AtlasMove{G.R90{},2n}
    case G.S{}: P.AtlasMove{G.R90{},3n}
    case G.Z{}: P.AtlasMove{G.R90{},0n}
    case G.T{}:
      P.AtlasMove{Bool.pick(G.Rotation,remaining(bag,G.Z{}),G.R90{},G.R270{}),0n}
    case G.L{}:
      Bool.pick(P.AtlasMove,remaining(bag,G.J{}),P.AtlasMove{G.R0{},7n},P.AtlasMove{G.R90{},8n})
    case G.J{}:
      P.AtlasMove{Bool.pick(G.Rotation,remaining(bag,G.L{}),G.R0{},G.R90{}),7n}

def target() -> R.ReturnTarget:
  R.Atlas{[Boundary.z_first(),Boundary.t_first()]}

# A failed move yields an edge that cannot pass the checker for a legal draw.
def played(+choice: P.AtlasMove, result: G.Outcome, onward: G.State -> R.ReturnTree) -> R.ReturnEdge:
  match result:
    case G.Played{+state, lines}: R.ReturnEdge{choice,state,onward(state)}
    case _: R.ReturnEdge{choice,G.init(),R.Finish{}}

def edge(drawn: Maybe<&2,G.Turn>, onward: G.State -> R.ReturnTree) -> R.ReturnEdge:
  match drawn:
    case None{}: R.ReturnEdge{P.AtlasMove{G.R0{},0n},G.init(),R.Finish{}}
    case Some{G.Turn{board,+bag,+piece}}:
      +choice = move(piece,bag)
      played(choice,P.play_move(G.Turn{board,bag,piece},choice),onward)

def tree(depth: Nat) -> G.State -> R.ReturnTree:
  match depth:
    case 0n: state => R.Finish{}
    case 1n+ +n: +state =>
      R.Respond{edge(G.draw(state,G.O{}),tree(n)),edge(G.draw(state,G.I{}),tree(n)),
        edge(G.draw(state,G.S{}),tree(n)),edge(G.draw(state,G.Z{}),tree(n)),
        edge(G.draw(state,G.T{}),tree(n)),edge(G.draw(state,G.L{}),tree(n)),edge(G.draw(state,G.J{}),tree(n))}

# Every legal first bag reaches one of the two exact waypoints. Packaging the
# tree with its check lets callers compose it without unfolding all seven draws.
law first_bag_entry:
  exs prefix: R.ReturnTree
  {R.check(prefix,target(),G.init()) == True{} : Bool}
def first_bag_entry():
  (tree(7n)(G.init()),{==})
