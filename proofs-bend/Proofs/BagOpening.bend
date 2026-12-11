import Base
import ../Tetris/Game.bend as G
import ../Tetris/OpeningBoundary.bend as Boundary
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R

# The return-tree and first-loss proofs play the same OpeningBoundary.move.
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
      +choice = Boundary.move(piece,bag)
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
