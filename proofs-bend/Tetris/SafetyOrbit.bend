import Base
import ./Game.bend as G
import ./Equality.bend as Keys
import ./Policy.bend as P
import ./Reflection.bend as R

# Keep the first move in each orbit of successful complete afterstates.
# The current move was already revealed, so its identity need not be
# part of the key. This is only for the future-survival objective.
def same(+next: G.State, +retained: G.State) -> Bool:
  Bool.or(Keys.state_same(next, retained), Keys.state_same(R.state(next), retained))

def seen(+next: G.State, states: +List<G.State>) -> Bool:
  match states:
    case Nil{}: False{}
    case Con{+state, rest}:
      Bool.or(same(next, state), seen(next, rest))

def keep(+move: P.AtlasMove, +next: G.State, duplicate: Bool,
  +states: +List<G.State>, more: +List<G.State> -> +List<P.AtlasMove>) -> +List<P.AtlasMove>:
  match duplicate:
    case True{}: more(states)
    case False{}: Con{move, more(Con{next, states})}

def check_outcome(move: P.AtlasMove, outcome: G.Outcome,
  +states: +List<G.State>, more: +List<G.State> -> +List<P.AtlasMove>) -> +List<P.AtlasMove>:
  match outcome:
    case G.Played{+next, lines}: keep(move, next, seen(next, states), states, more)
    case _: more(states)

def representatives(moves: +List<P.AtlasMove>, +turn: G.Turn, states: +List<G.State>) -> +List<P.AtlasMove>:
  match moves:
    case Nil{}: []
    case Con{+move, rest}:
      check_outcome(move, P.play_move(turn, move), states, next => representatives(rest, turn, next))
