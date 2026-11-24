import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D

def absent() -> D.DagEdge:
  D.DagEdge{40n,0n}

def one_piece() -> +List<D.DagNode>:
  [D.DagNode{1n,1n,G.State{G.empty(),1},D.DagEdge{0n,0n},absent(),absent(),absent(),absent(),absent(),absent()}]

def two_pieces() -> +List<D.DagNode>:
  [D.DagNode{3n,2n,G.State{G.empty(),3},D.DagEdge{8n,1n},D.DagEdge{6n,2n},absent(),absent(),absent(),absent(),absent()},
   D.DagNode{2n,1n,G.State{G.Board{0,0,0,0,0,0,1,1,1,1},1},D.DagEdge{4n,0n},absent(),absent(),absent(),absent(),absent(),absent()},
   D.DagNode{1n,1n,G.State{G.Board{0,0,0,0,0,0,0,0,3,3},2},absent(),D.DagEdge{4n,0n},absent(),absent(),absent(),absent(),absent()}]

# Guarantees: A literal one-piece O-only graph is accepted and returns to an exhausted board of height at most two.
# Why it matters: Generic graph soundness must have an actual positive instance, even before a full-bag witness is imported into the proof file.
law one_piece_accepted:
  {D.accepts(one_piece(),R.Boundary{2n},1n,G.State{G.empty(),1},1n) == True{} : Bool}

# Guarantees: A literal O/I graph is accepted for either remaining order, ending exhausted within two placements and two rows.
# Why it matters: This exercises older-node references and two distinct online current-piece responses without supplying either future order.
law two_piece_accepted:
  {D.accepts(two_pieces(),R.Boundary{2n},3n,G.State{G.empty(),3},2n) == True{} : Bool}

def one_piece_accepted():
  {==}

def two_piece_accepted():
  {==}
