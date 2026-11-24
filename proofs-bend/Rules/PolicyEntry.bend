import Base
import ../Tetris/Game.bend as Game
import ./PolicyShards.bend as Shards
import ./ReflectionPolicy.bend as Reflected

type Plan is Data:
  Safe{}
  Level{start: +List<Game.State>, shards: +List<Shards.Shard>, next: Plan}

type Arrival is Data:
  Reached{state: Game.State, rest: +List<Game.Piece>}
  Waiting{}
  RejectedDraw{state: Game.State, piece: Game.Piece}
  FailedMove{}

def start(plan: Plan, safe: +List<Game.State>) -> +List<Game.State>:
  match plan:
    case Safe{}: safe
    case Level{nodes, shards, next}: nodes

def checked(plan: Plan, +safe: +List<Game.State>) -> Bool:
  match plan:
    case Safe{}: True{}
    case Level{nodes, +shards, +next}:
      Bool.and(Shards.check_coverage(nodes, shards),
        Bool.and(Shards.check_shards(shards, start(next, safe)), checked(next, safe)))

def enough(plan: Plan, pieces: +List<Game.Piece>) -> Bool:
  match plan pieces:
    case Safe{} _: True{}
    case Level{nodes, shards, next} Nil{}: False{}
    case Level{nodes, shards, next} Con{piece, tail}: enough(next, tail)

def after(state: Game.State, piece: Game.Piece, step: Maybe<&2, Game.Outcome>,
  resume: Game.State -> Arrival) -> Arrival:
  match step:
    case None{}: RejectedDraw{state, piece}
    case Some{Game.Played{next, lines}}: resume(next)
    case Some{Game.Invalid{}}: FailedMove{}
    case Some{Game.TopOut{}}: FailedMove{}

def enter(plan: Plan, pieces: +List<Game.Piece>) -> Game.State -> Arrival:
  match plan pieces:
    case Safe{} _: state => Reached{state, pieces}
    case Level{nodes, shards, next} Nil{}: state => Waiting{}
    case Level{nodes, shards, next} Con{+piece, rest}: +state =>
      after(state, piece, Shards.advance(shards, state, piece), enter(next, rest))

def Entered(+safe: +List<Game.State>, sufficient: Bool, result: Arrival) -> Data:
  match result:
    case Reached{state, rest}: {Reflected.orbit_member(state, safe) == True{} : Bool}
    case Waiting{}: {sufficient == False{} : Bool}
    case RejectedDraw{state, piece}: {Shards.has_draw(Game.draw(state, piece)) == False{} : Bool}
    case FailedMove{}: Empty

def survives(result: Arrival, shards: +List<Shards.Shard>) -> Bool:
  match result:
    case Reached{state, rest}: Shards.run(rest, shards)(state)
    case Waiting{}: True{}
    case RejectedDraw{state, piece}: True{}
    case FailedMove{}: False{}
