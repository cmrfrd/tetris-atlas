# Exact short-horizon survival over the visible turn and all legal future draws.
# Each draw is resolved before the player chooses a placement.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./BoardEnvelope.bend as Envelope

def max_future_plies() -> Nat:
  3n

def safe_move(~continuation: Envelope.Limits -> Game.State -> Bool, limits: Envelope.Limits, outcome: Game.Outcome) -> Bool:
  match outcome:
    case Game.Played{state,lines}: continuation(limits,state)
    case _: False{}

def some_placement(~continuation: Envelope.Limits -> Game.State -> Bool, +limits: Envelope.Limits, +turn: Game.Turn,
  moves: +List<Policy.AtlasMove>, found: Bool) -> Bool:
  match moves found:
    case _ True{}: True{}
    case Nil{} False{}: False{}
    case Con{move,rest} False{}:
      some_placement(~continuation,limits,turn,rest,safe_move(~continuation,limits,Envelope.play(limits,turn,move)))

def safe_draw(~continuation: Envelope.Limits -> Game.State -> Bool, limits: Envelope.Limits, drawn: Maybe<&2,Game.Turn>) -> Bool:
  match drawn:
    case None{}: True{}
    case Some{Game.Turn{board,remaining,+piece}}:
      some_placement(~continuation,limits,Game.Turn{board,remaining,piece},Moves.actions(piece),False{})

def all_draws(~continuation: Envelope.Limits -> Game.State -> Bool, +limits: Envelope.Limits, +state: Game.State,
  pieces: +List<Game.Piece>, passed: Bool) -> Bool:
  match pieces passed:
    case _ False{}: False{}
    case Nil{} True{}: True{}
    case Con{piece,rest} True{}:
      all_draws(~continuation,limits,state,rest,safe_draw(~continuation,limits,Game.draw(state,piece)))

def survives_one(limits: Envelope.Limits, state: Game.State) -> Bool:
  all_draws(~(bounds => next => True{}),limits,state,Game.pieces(),True{})

def survives_two(limits: Envelope.Limits, state: Game.State) -> Bool:
  all_draws(~survives_one,limits,state,Game.pieces(),True{})

def survives_three(limits: Envelope.Limits, state: Game.State) -> Bool:
  all_draws(~survives_two,limits,state,Game.pieces(),True{})

def survives(plies: Nat, limits: Envelope.Limits, state: Game.State) -> Bool:
  match plies:
    case 0n: True{}
    case 1n: survives_one(limits,state)
    case 2n: survives_two(limits,state)
    case _: survives_three(limits,state)
