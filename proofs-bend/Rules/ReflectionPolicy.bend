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
