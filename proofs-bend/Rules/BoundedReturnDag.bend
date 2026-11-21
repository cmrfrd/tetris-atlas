# Bounded-duration lane. Exact ReturnDag checking remains unchanged.
import Base
import ../Tetris/Game.bend as G
import ./Policy.bend as P
import ./Return.bend as R
import ./ReturnDag.bend as D

# A positive rank permits an actual admitted target leaf. Positive references
# still decrease rank by exactly one and name an exact older successor.
def continuation(depth: Nat, ref: Nat, +state: G.State, older: +List<D.DagNode>, goal: R.ReturnTarget) -> Bool:
  match depth ref:
    case 0n _: False{}
    case 1n+p 0n: R.check(R.Finish{},goal,state)
    case 1n 1n+r: False{}
    case 1n+1n+p 1n+r: D.referenced(1n+p,state,D.lookup(1n+r,older))

def outcome(depth: Nat, ref: Nat, older: +List<D.DagNode>, goal: R.ReturnTarget, actual: G.Outcome) -> Bool:
  match actual:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state,lines}: continuation(depth,ref,state,older,goal)

def edge(+depth: Nat, +choice: D.DagEdge, +older: +List<D.DagNode>, +goal: R.ReturnTarget, drawn: Maybe<&2,G.Turn>) -> Bool:
  match choice drawn:
    case D.DagEdge{code,ref} None{}: Bool.and(Nat.is_eq(code,40n),Nat.is_eq(ref,0n))
    case D.DagEdge{+code,ref} Some{turn}:
      Bool.and(Nat.is_lt(code,40n),outcome(depth,ref,older,goal,P.play_move(turn,D.move(code))))

def local(node: D.DagNode, +older: +List<D.DagNode>, +goal: R.ReturnTarget) -> Bool:
  D.DagNode{id,+depth,+state,o,i,s,z,t,l,j} = node
  Bool.and(D.ordered(id,older),Bool.and(Nat.is_lt(0n,depth),Bool.and(P.node_valid(state),R.all(
    edge(depth,o,older,goal,G.draw(state,G.O{})),
    edge(depth,i,older,goal,G.draw(state,G.I{})),
    edge(depth,s,older,goal,G.draw(state,G.S{})),
    edge(depth,z,older,goal,G.draw(state,G.Z{})),
    edge(depth,t,older,goal,G.draw(state,G.T{})),
    edge(depth,l,older,goal,G.draw(state,G.L{})),
    edge(depth,j,older,goal,G.draw(state,G.J{}))))))

def check(nodes: +List<D.DagNode>, +goal: R.ReturnTarget) -> Bool:
  match nodes:
    case Nil{}: True{}
    case Con{head,+older}: Bool.and(local(head,older,goal),check(older,goal))

def accepts(+nodes: +List<D.DagNode>, +goal: R.ReturnTarget, root: Nat, state: G.State, depth: Nat) -> Bool:
  Bool.and(check(nodes,goal),D.root_matches(state,depth,D.lookup(root,nodes)))
