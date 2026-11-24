import Base
import ../Tetris/Game.bend as Game
import ./Return.bend as Return
import ./ReturnCursor.bend as Cursor
import ./ReturnDag.bend as Dag
import ./ReturnGraphBank.bend as Bank

type Root is Data:
  Root{state: Game.State, id: Nat, depth: Nat}

def starts(roots: +List<Root>) -> +List<Game.State>:
  match roots:
    case Nil{}: []
    case Con{Root{state, id, depth}, rest}: Con{state, starts(rest)}

def check_roots(roots: +List<Root>, +graph: +List<Dag.DagNode>) -> Bool:
  match roots:
    case Nil{}: True{}
    case Con{Root{state, id, depth}, rest}:
      Bool.and(Dag.root_matches(state, depth, Cursor.as_node(Cursor.find(graph, id))), check_roots(rest, graph))

def check(+graph: +List<Dag.DagNode>, roots: +List<Root>, goal: Return.ReturnTarget) -> Bool:
  Bool.and(Dag.check(graph, goal), check_roots(roots, graph))

def closed(graph: +List<Dag.DagNode>, +roots: +List<Root>) -> Bool:
  check(graph, roots, Return.Atlas{starts(roots)})

# Every record refers to the same immutable row list.
def attach(roots: +List<Root>, +graph: +List<Dag.DagNode>) -> +List<Bank.Program>:
  match roots:
    case Nil{}: []
    case Con{Root{state, id, depth}, rest}: Con{Bank.Program{state, graph, id, depth}, attach(rest, graph)}

def suffix(count: Nat, rows: +List<Dag.DagNode>) -> +List<Dag.DagNode>:
  match count rows:
    case 0n _: rows
    case 1n+p Nil{}: []
    case 1n+p Con{row, older}: suffix(p, older)

def check_prefix(count: Nat, rows: +List<Dag.DagNode>, +goal: Return.ReturnTarget) -> Bool:
  match count rows:
    case 0n _: True{}
    case 1n+p Nil{}: False{}
    case 1n+p Con{row, +older}: Bool.and(Dag.local(row, older, goal), check_prefix(p, older, goal))
