import Base
import ../Tetris/Policy.bend as Policy
import ../Tetris/Game.bend as Game
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/Value.bend as Value

# 15. Value functions and safety

# Guarantees: Boolean membership has an exact numeric representation at threshold one.
# Why it matters: one bit of score is enough to express a safe region.
law value_indicator_exact:
  for +bit: Bool
  {Nat.is_le(1n, Value.Mark(bit)) == bit : Bool}

# Guarantees: the minimum clears a threshold exactly when both inputs do.
# Why it matters: an adversarial draw must preserve the threshold in every branch.
law value_min_threshold:
  for +level: Nat
  for +a: Nat
  for +b: Nat
  {Nat.is_le(level, Nat.min(a, b)) ==
    Bool.and(Nat.is_le(level, a), Nat.is_le(level, b)) : Bool}

# Guarantees: the maximum clears a threshold exactly when at least one input does.
# Why it matters: the player needs one robust response after seeing the current draw.
law value_max_threshold:
  for +level: Nat
  for +a: Nat
  for +b: Nat
  {Nat.is_le(level, Nat.max(a, b)) ==
    Bool.or(Nat.is_le(level, a), Nat.is_le(level, b)) : Bool}

# Guarantees: for an atlas score, the capped floor checks precisely the attainable threshold on each available next draw.
# Why it matters: the checked interpretation excludes unavailable draws, including correct refill from an exhausted bag.
law value_next_draw_floor_exact:
  for +atlas: Value.Atlas
  for +level: Nat
  for +state: Game.State
  (Value.AtLeast(level, Value.floor(~Value.Atlas, ~Value.score_atlas, atlas, level, Game.pieces(), state)) ->
    Value.FloorOK(Value.score_atlas(atlas), level, Game.pieces(), state)) &
  (Value.FloorOK(Value.score_atlas(atlas), level, Game.pieces(), state) ->
    Value.AtLeast(level, Value.floor(~Value.Atlas, ~Value.score_atlas, atlas, level, Game.pieces(), state)))

# Guarantees: a positive continuation rating at the chosen threshold is equivalent to a successful placement with an admitted successor preserving the threshold for all next draws.
# Why it matters: failed placements contribute zero and there is one chosen move before all next draws.
law value_continuation_exact:
  for +atlas: Value.Atlas
  for +lower: Nat
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  (Value.AtLeast(1n+lower, Value.continuation(~Value.Atlas, ~Value.score_atlas, atlas, 1n+lower, Game.Turn{board, remaining, piece})) ->
    Value.HasPreservingMove(Value.score_atlas(atlas), 1n+lower, Predecessor.actions(piece), Game.Turn{board, remaining, piece})) &
  (Value.HasPreservingMove(Value.score_atlas(atlas), 1n+lower, Predecessor.actions(piece), Game.Turn{board, remaining, piece}) ->
    Value.AtLeast(1n+lower, Value.continuation(~Value.Atlas, ~Value.score_atlas, atlas, 1n+lower, Game.Turn{board, remaining, piece})))

# Guarantees: every node of a certified atlas is admitted and passes threshold one on every available draw.
# Why it matters: binary scores express the existing closed-policy certificate in the same visible-turn interface.
law value_atlas_region:
  for +atlas: Value.Atlas
  for +state: Game.State
  for checked: Value.Checked(atlas)
  for member: {Policy.member(state, Value.atlas_nodes(atlas)) == True{} : Bool}
  Value.region(Value.score_atlas(atlas), 1n, state)

# Guarantees: a threshold-one atlas turn gets a successful move and a successor in the admitted threshold region.
# Why it matters: a positive score has a local progress obligation, even before a next piece is revealed.
law value_atlas_step:
  for +atlas: Value.Atlas
  for +turn: Game.Turn
  for checked: Value.Checked(atlas)
  for scored: Value.AtLeast(1n, Value.score_atlas(atlas, turn))
  Value.SafeOutcome(Value.score_atlas(atlas), 1n, Policy.play_move(turn, Value.choose_atlas(atlas, turn)))

# Guarantees: a certified atlas whose threshold region contains the real new game survives every finite legal draw prefix under one policy.
# Why it matters: the entry premise goes through the actual empty board and full bag.
law value_atlas_all_prefixes:
  for +atlas: Value.Atlas
  for +pieces: +List<Game.Piece>
  for checked: Value.Checked(atlas)
  for start: Value.region(Value.score_atlas(atlas), 1n, Game.init())
  {Value.run(~Value.Atlas, ~Value.choose_atlas, atlas, pieces)(Game.init()) == True{} : Bool}

# Guarantees: x + y − xy equals max(x, y) on two Boolean indicators.
# Why it matters: a finite OR of exact-state tests is expressible arithmetically.
law value_polynomial_union:
  for +a: Bool
  for +b: Bool
  {Value.bit_union(Value.Mark(a), Value.Mark(b)) == Nat.max(Value.Mark(a), Value.Mark(b)) : Nat}

# Guarantees: a strictly descending natural rank bounds the number of transitions recorded outside a target.
# Why it matters: safety uses a closed threshold, and bounded return requires a separate decreasing measure.
law value_rank_bounds_outside_steps:
  for +start: Nat
  for +ranks: +List<Nat>
  for decreases: Value.Drops(start, ranks)
  Value.AtLeast(Value.rank_steps(ranks), start)

def always_one(context: Unit, turn: Game.Turn) -> Nat:
  1n

def shaft() -> Game.Board:
  Game.Board{0, 524287, 524287, 524287, 524287, 524287, 524287, 524287, 524287, 524287}

# Guarantees: with the same board and exhausted post-draw bag, I has a successful response and O has none.
# Why it matters: features that omit the current piece cannot represent even one-step survival exactly.
law value_piece_changes_one_step_survival:
  {Value.continuation(~Unit, ~always_one, Unit{}, 1n, Game.Turn{shaft(), 0, Game.I{}}) == 1n : Nat} &
  {Value.continuation(~Unit, ~always_one, Unit{}, 1n, Game.Turn{shaft(), 0, Game.O{}}) == 0n : Nat}

# Guarantees: the deterministic selector turns a passing continuation test into a real move reaching the admitted threshold region.
# Why it matters: a proved value inequality can select a policy without storing a placement table.
law value_score_selects_safe_successor:
  for +atlas: Value.Atlas
  for +lower: Nat
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for passing: Value.AtLeast(1n+lower, Value.continuation(~Value.Atlas, ~Value.score_atlas, atlas, 1n+lower, Game.Turn{board, remaining, piece}))
  Value.SafeOutcome(Value.score_atlas(atlas), 1n+lower,
    Policy.play_move(Game.Turn{board, remaining, piece}, Value.choose_scored(~Value.Atlas, ~Value.score_atlas, atlas, 1n+lower, Game.Turn{board, remaining, piece})))

# Guarantees: two work lists whose turns preserve the same support may be checked independently and appended.
# Why it matters: separate certificates may rely on each other's turns when both use the same admission support.
law value_keys_append_closure:
  for +support: Value.Keys()
  for +left: Value.Keys()
  for +right: Value.Keys()
  for left_checked: {Value.keys_closed(support, left) == True{} : Bool}
  for right_checked: {Value.keys_closed(support, right) == True{} : Bool}
  {Value.keys_closed(support, Value.keys_union(left, right)) == True{} : Bool}

# Guarantees: a finite value support with checked closure and entry proves all finite legal new-game prefixes using only the score-selected moves.
# Why it matters: no placement table is required when local closure can be checked over the score support.
law value_keys_verified_new_game:
  for +keys: Value.Keys()
  for +pieces: +List<Game.Piece>
  for closed: {Value.keys_closed(keys, keys) == True{} : Bool}
  for entry: {Value.keys_entry(keys) == True{} : Bool}
  {Value.run(~Value.Keys(), ~Value.choose_key, keys, pieces)(Game.init()) == True{} : Bool}

# Guarantees: the empty support passes neighborhood closure vacuously but fails new-game entry.
# Why it matters: the soundness theorem requires coverage at the actual initial board and bag.
law value_empty_support_rejects_entry:
  {Value.keys_closed([], []) == True{} : Bool} &
  {Value.keys_entry([]) == False{} : Bool}
