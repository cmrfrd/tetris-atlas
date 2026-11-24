import Base
import ../Tetris/Game.bend as Game
import ../Rules/Policy.bend as Policy
import ../Rules/PolicyShards.bend as Shards
import ../Rules/Reflection.bend as Reflection

def start() -> Game.State:
  Game.State{Game.Board{1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1}

def target() -> Game.State:
  Game.State{Game.Board{1, 0, 3, 3, 0, 0, 0, 0, 0, 0}, 0}

def source_shard() -> Shards.Shard:
  Shards.Shard{[start()],
    [Policy.AtlasRule{Game.Turn{Game.Board{1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0, Game.O{}}, Policy.AtlasMove{Game.R0{}, 2n}}]}

def shards() -> +List<Shards.Shard>:
  [Shards.Shard{[target()], []}, source_shard()]

law local_shard_accepts_external_successor:
  {Shards.check_shards([source_shard()], [start(), target()]) == True{} : Bool}
def local_shard_accepts_external_successor():
  {==}

law reflected_dispatch_uses_the_later_shard:
  {Shards.advance(shards(), Reflection.state(start()), Game.O{}) ==
    Some{Game.Played{Reflection.state(target()), 0n}} : Maybe<&2, Game.Outcome>}
def reflected_dispatch_uses_the_later_shard():
  {==}

law closure_rejects_uncovered_orbit:
  {Shards.closed([], [Game.init()]) == False{} : Bool}
def closure_rejects_uncovered_orbit():
  {==}

law closure_rejects_missing_shard_replies:
  {Shards.closed(shards(), [start(), target()]) == False{} : Bool}
def closure_rejects_missing_shard_replies():
  {==}
