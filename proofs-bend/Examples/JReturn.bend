import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/History.bend as H

def start() -> G.State:
  G.State{G.Board{15,3,3,0,3,1,1,1,3,2},56}

def leaves() -> +List<G.State>:
  [G.State{G.Board{7,1,3,3,1,1,7,7,3,0},0},
   G.State{G.Board{7,1,3,3,3,3,3,3,3,0},0},
   G.State{G.Board{7,1,3,7,7,3,3,1,1,0},0}]

def target() -> R.ReturnTarget:
  R.Atlas{leaves()}

def nodes() -> +List<D.DagNode>:
  [D.DagNode{8n,3n,G.State{G.Board{15,3,3,0,3,1,1,1,3,2},56},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{4n,3n},D.DagEdge{25n,6n},D.DagEdge{32n,7n},D.DagEdge{40n,0n}},
   D.DagNode{7n,2n,G.State{G.Board{15,3,7,7,3,1,1,1,3,2},24},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{4n,2n},D.DagEdge{25n,5n},D.DagEdge{40n,0n},D.DagEdge{40n,0n}},
   D.DagNode{6n,2n,G.State{G.Board{15,3,3,0,3,3,7,3,3,2},40},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{6n,4n},D.DagEdge{40n,0n},D.DagEdge{32n,5n},D.DagEdge{40n,0n}},
   D.DagNode{5n,1n,G.State{G.Board{7,1,3,3,1,1,3,1,1,0},8},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{3n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n}},
   D.DagNode{4n,1n,G.State{G.Board{15,3,3,0,3,3,15,15,7,2},32},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{32n,0n},D.DagEdge{40n,0n}},
   D.DagNode{3n,2n,G.State{G.Board{15,3,3,0,7,7,3,1,3,2},48},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{6n,1n},D.DagEdge{32n,2n},D.DagEdge{40n,0n}},
   D.DagNode{2n,1n,G.State{G.Board{15,3,7,7,7,7,3,1,3,2},16},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{6n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n}},
   D.DagNode{1n,1n,G.State{G.Board{15,3,3,0,7,7,7,7,7,2},32},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{40n,0n},D.DagEdge{32n,0n},D.DagEdge{40n,0n}}]

# Guarantees: From this literal three-piece state, the stored online policy returns to one of three literal exhausted boards for every order of the remaining Z, T and L.
# Why it matters: A recovered search component should have a typed Bend acceptance instance independent of its host binary decoder; full initial J coverage and safe closure remain separate.
law captured_j_suffix_accepted:
  {D.accepts(nodes(),target(),8n,start(),3n) == True{} : Bool}

def captured_j_suffix_accepted():
  {==}

def prefix() -> +List<H.PlayRecord>:
  [H.PlayRecord{G.J{},G.R0{},4n,G.State{G.Board{0,0,0,0,3,1,1,0,0,0},63},0n},
   H.PlayRecord{G.O{},G.R0{},1n,G.State{G.Board{0,3,3,0,3,1,1,0,0,0},62},0n},
   H.PlayRecord{G.I{},G.R90{},0n,G.State{G.Board{15,3,3,0,3,1,1,0,0,0},60},0n},
   H.PlayRecord{G.S{},G.R0{},7n,G.State{G.Board{15,3,3,0,3,1,1,1,3,2},56},0n}]

# Guarantees: The literal J4/O1/I10/S7 prefix is a successful actual draw/play history from init to this captured state, including each recorded successor and line count.
# Why it matters: The small suffix witness must be tied to a real finite opening, while other opening orders and a complete initial J response remain separate obligations.
law captured_j_prefix_reaches:
  H.GameHistory(prefix(),G.init(),start())

def captured_j_prefix_reaches():
  ({==},({==},({==},({==},{==}))))
