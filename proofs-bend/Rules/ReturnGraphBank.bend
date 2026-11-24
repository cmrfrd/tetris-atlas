import Base
import ../Tetris/Game.bend as Game
import ./Equality.bend as Exact
import ./Return.bend as Return
import ./ReturnCursor.bend as Cursor
import ./ReturnDag.bend as Dag

type Program is Data:
  Program{state: Game.State, graph: +List<Dag.DagNode>, root: Nat, depth: Nat}

def starts(bank: +List<Program>) -> +List<Game.State>:
  match bank:
    case Nil{}: []
    case Con{Program{state, graph, root, depth}, rest}: Con{state, starts(rest)}

def find_key(same: Bool, hit: Unit -> Maybe<&2, Cursor.Cursor>, miss: Unit -> Maybe<&2, Cursor.Cursor>) -> Maybe<&2, Cursor.Cursor>:
  match same:
    case True{}: hit(Unit{})
    case False{}: miss(Unit{})

def lookup(bank: +List<Program>, +state: Game.State) -> Maybe<&2, Cursor.Cursor>:
  match bank:
    case Nil{}: None{}
    case Con{Program{key, graph, root, depth}, rest}:
      # Delay opening the graph until its exact state key matches.
      find_key(Exact.state_same(state, key), unit => Cursor.find(graph, root), unit => lookup(rest, state))

def check(bank: +List<Program>, +goal: Return.ReturnTarget) -> Bool:
  match bank:
    case Nil{}: True{}
    case Con{Program{state, graph, root, depth}, rest}:
      Bool.and(Dag.accepts(graph, goal, root, state, depth), check(rest, goal))

def closed(+bank: +List<Program>) -> Bool:
  check(bank, Return.Atlas{starts(bank)})

def Ready(found: Maybe<&2, Cursor.Cursor>, +state: Game.State, +goal: Return.ReturnTarget) -> Type:
  match found:
    case None{}: Empty
    case Some{+cursor}:
      {Cursor.valid(cursor, goal) == True{} : Bool} & {Dag.origin(Cursor.node(cursor)) == state : Game.State}

def resume(step: Cursor.Step, bank: +List<Program>, later: Maybe<&2, Cursor.Cursor> -> Bool) -> Bool:
  match step:
    case Cursor.Unavailable{}: True{}
    case Cursor.Failed{}: False{}
    case Cursor.Reached{state}: later(lookup(bank, state))
    case Cursor.Advanced{state, cursor}: later(Some{cursor})

def run(pieces: +List<Game.Piece>, +bank: +List<Program>, active: Maybe<&2, Cursor.Cursor>) -> Bool:
  match pieces active:
    case Nil{} _: True{}
    case Con{piece, rest} None{}: False{}
    case Con{piece, +rest} Some{cursor}:
      resume(Cursor.advance(cursor, piece), bank, next => run(rest, bank, next))
