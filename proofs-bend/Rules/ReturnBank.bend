import Base
import ../Tetris/Game.bend as Game
import ./Equality.bend as Equality
import ./Policy.bend as Policy
import ./Return.bend as Return
import ./ReturnDag.bend as Dag

type Row is Data:
  Row{start: Game.State, tree: Return.ReturnTree}

type Step is Data:
  Unavailable{}
  Failed{}
  Continue{state: Game.State, tree: Return.ReturnTree}

def starts(rows: +List<Row>) -> +List<Game.State>:
  match rows:
    case Nil{}: []
    case Con{Row{state, tree}, rest}: Con{state, starts(rest)}

def choose(same: Bool, tree: Return.ReturnTree, later: Unit -> Return.ReturnTree) -> Return.ReturnTree:
  match same:
    case True{}: tree
    case False{}: later(Unit{})

def lookup(rows: +List<Row>, +state: Game.State) -> Return.ReturnTree:
  match rows:
    case Nil{}: Return.Finish{}
    case Con{Row{key, tree}, rest}:
      choose(Equality.state_same(state, key), tree, unit => lookup(rest, state))

def ready(+rows: +List<Row>, tree: Return.ReturnTree, state: Game.State) -> Return.ReturnTree:
  match tree:
    case Return.Finish{}: lookup(rows, state)
    case +active: active

def check_row(+tree: Return.ReturnTree, goal: Return.ReturnTarget, state: Game.State) -> Bool:
  Bool.and(Dag.nonempty(tree), Return.check(tree, goal, state))

def check(rows: +List<Row>, +goal: Return.ReturnTarget) -> Bool:
  match rows:
    case Nil{}: True{}
    case Con{Row{state, tree}, rest}: Bool.and(check_row(tree, goal, state), check(rest, goal))

def closed(+rows: +List<Row>) -> Bool:
  check(rows, Return.Atlas{starts(rows)})

def outcome(actual: Game.Outcome, child: Return.ReturnTree) -> Step:
  match actual:
    case Game.Played{state, lines}: Continue{state, child}
    case _: Failed{}

def reply(edge: Return.ReturnEdge, drawn: Maybe<&2, Game.Turn>) -> Step:
  match edge drawn:
    case _ None{}: Unavailable{}
    case Return.ReturnEdge{move, expected, child} Some{turn}:
      outcome(Policy.play_move(turn, move), child)

def advance(tree: Return.ReturnTree, +state: Game.State, +piece: Game.Piece) -> Step:
  match tree piece:
    case Return.Finish{} _: Failed{}
    case Return.Respond{o, i, s, z, t, l, j} Game.O{}: reply(o, Game.draw(state, piece))
    case Return.Respond{o, i, s, z, t, l, j} Game.I{}: reply(i, Game.draw(state, piece))
    case Return.Respond{o, i, s, z, t, l, j} Game.S{}: reply(s, Game.draw(state, piece))
    case Return.Respond{o, i, s, z, t, l, j} Game.Z{}: reply(z, Game.draw(state, piece))
    case Return.Respond{o, i, s, z, t, l, j} Game.T{}: reply(t, Game.draw(state, piece))
    case Return.Respond{o, i, s, z, t, l, j} Game.L{}: reply(l, Game.draw(state, piece))
    case Return.Respond{o, i, s, z, t, l, j} Game.J{}: reply(j, Game.draw(state, piece))

def resume(step: Step, later: Return.ReturnTree -> Game.State -> Bool) -> Bool:
  match step:
    case Unavailable{}: True{}
    case Failed{}: False{}
    case Continue{state, tree}: later(tree)(state)

def run(pieces: +List<Game.Piece>, +rows: +List<Row>, tree: Return.ReturnTree) -> Game.State -> Bool:
  match pieces:
    case Nil{}: state => True{}
    case Con{+piece, +rest}: +state =>
      resume(advance(ready(rows, tree, state), state, piece), next => run(rest, rows, next))

def Continues(step: Step, +goal: Return.ReturnTarget) -> Type:
  match step:
    case Unavailable{}: Unit
    case Failed{}: Empty
    case Continue{state, tree}: Return.Meaning(tree, goal, state)
