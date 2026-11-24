import Base
import ../Tetris/Game.bend as Game
import ./Placement.bend as Placement
import ./Policy.bend as Policy
import ./Reflection.bend as Reflection

# Interpret a move selected on a visible representative turn in the other orientation.
def move(proxy: Game.Turn, choice: Policy.AtlasMove) -> Policy.AtlasMove:
  Game.Turn{board, remaining, +piece} = proxy
  Policy.AtlasMove{+rotation, column} = choice
  Policy.AtlasMove{Reflection.rotation(piece, rotation),
    Reflection.column(Placement.shape_width(Game.shape(piece, rotation)), column)}

def on_draw(choice: Policy.AtlasMove, drawn: Maybe<&2, Game.Turn>) -> Maybe<&2, Game.Outcome>:
  match drawn:
    case None{}: None{}
    case Some{+actual}:
      Some{Policy.play_move(actual, move(Reflection.turn(actual), choice))}

def replay(state: Game.State, piece: Game.Piece, choice: Policy.AtlasMove) -> Maybe<&2, Game.Outcome>:
  on_draw(choice, Game.draw(state, piece))

def orbit_member(+state: Game.State, +representatives: +List<Game.State>) -> Bool:
  Bool.or(Policy.member(state, representatives), Policy.member(Reflection.state(state), representatives))

def OrbitStep(+representatives: +List<Game.State>, reply: Maybe<&2, Game.Outcome>) -> Data:
  match reply:
    case Some{Game.Played{next, lines}}: {orbit_member(next, representatives) == True{} : Bool}
    case _: Empty

def OrbitContinuation(+representatives: +List<Game.State>, step: Maybe<&2, Game.Outcome>) -> Data:
  match step:
    case None{}: Unit
    case Some{Game.Played{next, lines}}: {orbit_member(next, representatives) == True{} : Bool}
    case _: Empty

def good_outcome(+representatives: +List<Game.State>, outcome: Game.Outcome) -> Bool:
  match outcome:
    case Game.Played{next, lines}: orbit_member(next, representatives)
    case _: False{}

def good_draw(+policy: +List<Policy.AtlasRule>, +representatives: +List<Game.State>,
  drawn: Maybe<&2, Game.Turn>) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{turn}: good_outcome(representatives, Policy.respond(policy, turn))

def pieces() -> +List<Game.Piece>:
  [Game.O{}, Game.I{}, Game.S{}, Game.Z{}, Game.T{}, Game.L{}, Game.J{}]

def check_draws(todo: +List<Game.Piece>, +policy: +List<Policy.AtlasRule>,
  +representatives: +List<Game.State>, +state: Game.State) -> Bool:
  match todo:
    case Nil{}: True{}
    case Con{piece, rest}:
      Bool.and(good_draw(policy, representatives, Game.draw(state, piece)), check_draws(rest, policy, representatives, state))

def check_entries(todo: +List<Game.State>, +policy: +List<Policy.AtlasRule>,
  +representatives: +List<Game.State>) -> Bool:
  match todo:
    case Nil{}: True{}
    case Con{state, rest}:
      Bool.and(check_draws(pieces(), policy, representatives, state), check_entries(rest, policy, representatives))

def closed(+policy: +List<Policy.AtlasRule>, +representatives: +List<Game.State>) -> Bool:
  check_entries(representatives, policy, representatives)

def orient(policy: +List<Policy.AtlasRule>, drawn: Maybe<&2, Game.Turn>, direct: Bool) -> Maybe<&2, Game.Outcome>:
  match drawn direct:
    case None{} _: None{}
    case Some{turn} True{}: Some{Policy.respond(policy, turn)}
    case Some{+turn} False{}: on_draw(Policy.choose(policy, Reflection.turn(turn)), Some{turn})

def advance(+policy: +List<Policy.AtlasRule>, +representatives: +List<Game.State>,
  +state: Game.State, piece: Game.Piece) -> Maybe<&2, Game.Outcome>:
  orient(policy, Game.draw(state, piece), Policy.member(state, representatives))

def run(todo: +List<Game.Piece>, +policy: +List<Policy.AtlasRule>,
  +representatives: +List<Game.State>) -> Game.State -> Bool:
  match todo:
    case Nil{}: state => True{}
    case Con{+piece, +rest}: state =>
      Policy.resume(run(rest, policy, representatives), advance(policy, representatives, state, piece))
