# Optional limits on the settled board after the game has cleared full rows.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ./Metrics.bend as Metrics

type Limits is Data:
  Unbounded{}
  Bounded{max_height: Nat, max_holes: Nat}

def accepts(limits: Limits, surface: Metrics.Surface) -> Bool:
  match limits surface:
    case Unbounded{} _: True{}
    case Bounded{max_height,max_holes} Metrics.Surface{height,previous,holes,bumpiness}:
      Bool.and(Nat.is_le(height,max_height),Nat.is_le(holes,max_holes))

def restrict(+limits: Limits, outcome: Game.Outcome) -> Game.Outcome:
  match limits outcome:
    case Unbounded{} ordinary: ordinary
    case Bounded{height,holes} Game.Played{+state,lines}:
      Game.State{board,remaining} = state
      Bool.pick(Game.Outcome,accepts(limits,Metrics.surface(board)),Game.Played{state,lines},Game.Invalid{})
    case _ rejected: rejected

def play(limits: Limits, turn: Game.Turn, move: Policy.AtlasMove) -> Game.Outcome:
  restrict(limits,Policy.play_move(turn,move))
