import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Value.bend as Value

# 15. Value functions and safety

# Guarantees: appending exact turn supports takes the maximum of their scores.
# Why it matters: assembling certificate shards implements logical union, not
# intersection or an order-dependent overwrite.
law value_union_score_append:
  for +left: Value.Keys()
  for +right: Value.Keys()
  for +turn: Game.Turn
  {Value.indicators(Value.keys_union(left, right), turn) ==
    Nat.max(Value.indicators(left, turn), Value.indicators(right, turn)) : Nat}

# Guarantees: an appended exact support passes threshold one exactly when
# either component passes it.
# Why it matters: duplicate or reordered certificate shards cannot change
# which complete visible turns the combined score admits.
law value_union_score_threshold:
  for +left: Value.Keys()
  for +right: Value.Keys()
  for +turn: Game.Turn
  {Nat.is_le(1n,
      Value.indicators(Value.keys_union(left, right), turn)) ==
    Bool.or(
      Nat.is_le(1n, Value.indicators(left, turn)),
      Nat.is_le(1n, Value.indicators(right, turn))) : Bool}

# Guarantees: two independently self-closed exact supports remain closed
# after append under the combined score.
# Why it matters: certificate shards can be proved separately and merged
# without re-running one joint search or fixing their chosen moves.
law value_union_closed:
  for +left: Value.Keys()
  for +right: Value.Keys()
  for closed_left:
    {Value.keys_closed(left, left) == True{} : Bool}
  for closed_right:
    {Value.keys_closed(right, right) == True{} : Bool}
  {Value.keys_closed(
    Value.keys_union(left, right),
    Value.keys_union(left, right)) == True{} : Bool}

# Guarantees: self-closed components whose combined support covers the actual
# initial draws survive every finite legal prefix under one combined
# score-derived selector.
# Why it matters: different certificate shards may cover different opening
# pieces; no single shard has to enter from the empty board by itself.
law value_union_verified_new_game:
  for +left: Value.Keys()
  for +right: Value.Keys()
  for +pieces: +List<Game.Piece>
  for closed_left:
    {Value.keys_closed(left, left) == True{} : Bool}
  for closed_right:
    {Value.keys_closed(right, right) == True{} : Bool}
  for entry:
    {Value.keys_entry(Value.keys_union(left, right)) == True{} : Bool}
  {Value.run(
    ~Value.Keys(), ~Value.choose_key,
    Value.keys_union(left, right), pieces)(Game.init()) == True{} : Bool}
