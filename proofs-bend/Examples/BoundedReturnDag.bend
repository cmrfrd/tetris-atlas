import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/BoundedReturnDag.bend as B
import ./ReturnDag.bend as E

# Add unused budget while keeping every positive reference one rank smaller.
def boost(nodes: +List<D.DagNode>) -> +List<D.DagNode>:
  match nodes:
    case Nil{}: []
    case Con{D.DagNode{id,depth,state,o,i,s,z,t,l,j},tail}:
      Con{D.DagNode{id,1n+depth,state,o,i,s,z,t,l,j},boost(tail)}

# Guarantees: The O-only partial-bag graph finishes after one placement within budget two; the exact checker rejects this same boosted graph.
# Why it matters: This exercises an early target leaf without asserting a fresh-bag or infinite-play result.
law one_piece_early:
  {B.accepts(boost(E.one_piece()),R.Boundary{2n},1n,G.State{G.empty(),1},2n) == True{} : Bool} &
  {D.accepts(boost(E.one_piece()),R.Boundary{2n},1n,G.State{G.empty(),1},2n) == False{} : Bool}

# Guarantees: Both O/I partial-bag orders finish after two placements within budget three; the exact checker rejects this same boosted graph.
# Why it matters: Early termination also composes through exact older-node references and online branching.
law two_piece_early:
  {B.accepts(boost(E.two_pieces()),R.Boundary{2n},3n,G.State{G.empty(),3},3n) == True{} : Bool} &
  {D.accepts(boost(E.two_pieces()),R.Boundary{2n},3n,G.State{G.empty(),3},3n) == False{} : Bool}

def one_piece_early():
  ({==},{==})

def two_piece_early():
  ({==},{==})
