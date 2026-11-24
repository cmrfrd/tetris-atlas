import Base
import ../Tetris/Game.bend as Game
import ./Policy.bend as Policy
import ./ReflectionPolicy.bend as Reflected

type Shard is Data:
  Shard{local: +List<Game.State>, policy: +List<Policy.AtlasRule>}

def covered(+shards: +List<Shard>, +state: Game.State) -> Bool:
  match shards:
    case Nil{}: False{}
    case Con{Shard{local, policy}, rest}:
      Bool.or(Reflected.orbit_member(state, local), covered(rest, state))

def check_coverage(todo: +List<Game.State>, +shards: +List<Shard>) -> Bool:
  match todo:
    case Nil{}: True{}
    case Con{state, rest}: Bool.and(covered(shards, state), check_coverage(rest, shards))

def check_shards(shards: +List<Shard>, +representatives: +List<Game.State>) -> Bool:
  match shards:
    case Nil{}: True{}
    case Con{Shard{local, policy}, rest}:
      Bool.and(Reflected.check_entries(local, policy, representatives), check_shards(rest, representatives))

def closed(+shards: +List<Shard>, +representatives: +List<Game.State>) -> Bool:
  Bool.and(check_coverage(representatives, shards), check_shards(shards, representatives))

def select(hit: Bool, policy: +List<Policy.AtlasRule>, direct: Bool, state: Game.State, piece: Game.Piece,
  otherwise: Unit -> Maybe<&2, Game.Outcome>) -> Maybe<&2, Game.Outcome>:
  match hit:
    case True{}: Reflected.orient(policy, Game.draw(state, piece), direct)
    case False{}: otherwise(Unit{})

def advance(+shards: +List<Shard>, +state: Game.State, +piece: Game.Piece) -> Maybe<&2, Game.Outcome>:
  match shards:
    case Nil{}:
      # Even an uncovered legal draw is a failed reply.
      Reflected.orient([], Game.draw(state, piece), True{})
    case Con{Shard{+local, policy}, +rest}:
      select(Reflected.orbit_member(state, local), policy, Policy.member(state, local),
        state, piece, unit => advance(rest, state, piece))

def run(todo: +List<Game.Piece>, +shards: +List<Shard>) -> Game.State -> Bool:
  match todo:
    case Nil{}: state => True{}
    case Con{+piece, +rest}: state =>
      Policy.resume(run(rest, shards), advance(shards, state, piece))

def has_draw(drawn: Maybe<&2, Game.Turn>) -> Bool:
  match drawn:
    case None{}: False{}
    case Some{turn}: True{}

def has_step(outcome: Maybe<&2, Game.Outcome>) -> Bool:
  match outcome:
    case None{}: False{}
    case Some{value}: True{}
