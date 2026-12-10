# Rank legal draws by the cheapest settled board reachable in one placement.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ./Search.bend as Search

type Rated is Data:
  Rated{turn: Game.Turn, cost: Nat}

type Schedule is Data:
  Terminal{piece: Game.Piece}
  Shortlist{turns: +List<Game.Turn>}

def board_cost(state: Game.State) -> Nat:
  Game.State{board,bag} = state
  Search.board_cost(board)

def lower(+cost: Nat, best: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match best:
    case None{}: Some{cost}
    case Some{old}: Some{Nat.min(old,cost)}

def placement_cost(outcome: Game.Outcome, best: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match outcome:
    case Game.Played{state,lines}: lower(board_cost(state),best)
    case _: best

def best_cost(moves: +List<Policy.AtlasMove>, +turn: Game.Turn, best: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match moves:
    case Nil{}: best
    case Con{move,rest}: best_cost(rest,turn,placement_cost(Policy.play_move(turn,move),best))

def more_pressure(left: Rated, right: Rated) -> Bool:
  Rated{a,x} = left
  Rated{b,y} = right
  Nat.is_le(y,x)

def take_turns(n: Nat, ratings: +List<Rated>) -> +List<Game.Turn>:
  match n ratings:
    case _ Nil{}: []
    case 0n _: []
    case 1n+p Con{Rated{turn,cost},rest}: Con{turn,take_turns(p,rest)}

def checked_rating(cost: Maybe<&2,Nat>, turn: Game.Turn, piece: Game.Piece,
  next: Rated -> Schedule) -> Schedule:
  match cost:
    case None{}: Terminal{piece}
    case Some{value}: next(Rated{turn,value})

def rank(width: Nat, turns: +List<Game.Turn>, +ratings: +List<Rated>) -> Schedule:
  match turns:
    case Nil{}: Shortlist{take_turns(width,List.sort(Rated,more_pressure,List.reverse(&2,Rated,ratings)))}
    case Con{Game.Turn{board,bag,+piece},rest}:
      +turn : Game.Turn = Game.Turn{board,bag,piece}
      checked_rating(best_cost(Moves.actions(piece),turn,None{}),turn,piece,
        rated => rank(width,rest,Con{rated,ratings}))
