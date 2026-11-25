import Base
import ./Game.bend as Game
import ./Return.bend as Return
import ./ReturnDag.bend as Dag
import ./Policy.bend as Policy

type Cursor is Data:
  Cursor{node: Dag.DagNode, older: +List<Dag.DagNode>}

type Step is Data:
  Unavailable{}
  Failed{}
  Reached{state: Game.State}
  Advanced{state: Game.State, cursor: Cursor}

def length(rows: +List<Dag.DagNode>) -> Nat:
  List.length(&2,Dag.DagNode,rows)

# Position zero is the newest row; retain its suffix for checked continuation.
def at(offset: Nat, rows: +List<Dag.DagNode>) -> Maybe<&2, Cursor>:
  match offset rows:
    case _ Nil{}: None{}
    case 0n Con{row, older}: Some{Cursor{row, older}}
    case 1n+p Con{row, older}: at(p, older)

# Fixed-width files put the oldest row in byte slot zero.
def byte_offset(zero_based_id: Nat) -> Nat:
  Nat.mul(104n, zero_based_id)

def node(cursor: Cursor) -> Dag.DagNode:
  Cursor{row, older} = cursor
  row

def choose(same: Bool, cursor: Cursor, rest: Unit -> Maybe<&2, Cursor>) -> Maybe<&2, Cursor>:
  match same:
    case True{}: Some{cursor}
    case False{}: rest(Unit{})

def find(rows: +List<Dag.DagNode>, +id: Nat) -> Maybe<&2, Cursor>:
  match rows:
    case Nil{}: None{}
    case Con{+row, +older}:
      choose(Nat.is_eq(id, Dag.identity(row)), Cursor{row, older}, unit => find(older, id))

def as_node(found: Maybe<&2, Cursor>) -> Maybe<&2, Dag.DagNode>:
  match found:
    case None{}: None{}
    case Some{cursor}: Some{node(cursor)}

def valid(cursor: Cursor, +goal: Return.ReturnTarget) -> Bool:
  Cursor{row, +older} = cursor
  Bool.and(Dag.local(row, older, goal), Dag.check(older, goal))

def Selected(found: Maybe<&2, Cursor>, +goal: Return.ReturnTarget, +state: Game.State, +depth: Nat) -> Type:
  match found:
    case None{}: Empty
    case Some{+cursor}:
      {valid(cursor, goal) == True{} : Bool} &
      {Dag.origin(node(cursor)) == state : Game.State} & {Dag.rank(node(cursor)) == depth : Nat}

def linked(found: Maybe<&2, Cursor>, state: Game.State) -> Step:
  match found:
    case None{}: Failed{}
    case Some{cursor}: Advanced{state, cursor}

def resume(older: +List<Dag.DagNode>, ref: Nat, state: Game.State) -> Step:
  match ref:
    case 0n: Reached{state}
    case 1n+p: linked(find(older, ref), state)

def after(older: +List<Dag.DagNode>, ref: Nat, result: Game.Outcome) -> Step:
  match result:
    case Game.Played{state, lines}: resume(older, ref, state)
    case _: Failed{}

def reply(older: +List<Dag.DagNode>, edge: Dag.DagEdge, drawn: Maybe<&2, Game.Turn>) -> Step:
  match edge drawn:
    case _ None{}: Unavailable{}
    case Dag.DagEdge{code, ref} Some{turn}: after(older, ref, Policy.play_move(turn, Dag.move(code)))

def select(piece: Game.Piece, o: Dag.DagEdge, i: Dag.DagEdge, s: Dag.DagEdge, z: Dag.DagEdge, t: Dag.DagEdge, l: Dag.DagEdge, j: Dag.DagEdge) -> Dag.DagEdge:
  match piece:
    case Game.O{}: o
    case Game.I{}: i
    case Game.S{}: s
    case Game.Z{}: z
    case Game.T{}: t
    case Game.L{}: l
    case Game.J{}: j

def advance(cursor: Cursor, +piece: Game.Piece) -> Step:
  Cursor{Dag.DagNode{id, depth, state, o, i, s, z, t, l, j}, older} = cursor
  reply(older, select(piece, o, i, s, z, t, l, j), Game.draw(state, piece))

def previous(depth: Nat) -> Nat:
  match depth:
    case 0n: 0n
    case 1n+p: p

def Good(step: Step, +goal: Return.ReturnTarget, +depth: Nat) -> Type:
  match step:
    case Unavailable{}: Unit
    case Failed{}: Empty
    case Reached{state}: {depth == 1n : Nat} & {Return.check(Return.Finish{}, goal, state) == True{} : Bool}
    case Advanced{+state, +cursor}:
      Selected(Some{cursor}, goal, state, previous(depth))
