import Base
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/Equality.bend as Equality
import ../Tetris/State.bend as State
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/Value.bend as Value

# 17. Markov state and positional safety

# Guarantees: equal complete states give exactly the same draw and the same draw-then-placement outcome.
# Why it matters: legal choices, clears, top-out, refill and the exact successor depend only on the current state and actions.
law markov_same_state_same_step:
  for +left: Game.State
  for +right: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for same: {Equality.state_same(left, right) == True{} : Bool}
  {Game.draw(left, piece) == Game.draw(right, piece) : Maybe<&2, Game.Turn>} &
  {State.play_draw(Game.draw(left, piece), rotation, column) ==
    State.play_draw(Game.draw(right, piece), rotation, column) : Game.Outcome}

# Guarantees: a legal draw and placement history extending a state can follow any successful prefix ending there.
# Why it matters: full board-and-bag equality is sufficient to splice future behavior across histories.
law markov_history_splice:
  for +prefix: +List<History.PlayRecord>
  for +suffix: +List<History.PlayRecord>
  for +start: Game.State
  for +shared: Game.State
  for +end: Game.State
  for before: History.GameHistory(prefix, start, shared)
  for after: History.GameHistory(suffix, shared, end)
  History.GameHistory(List.append(&2, History.PlayRecord, prefix, suffix), start, end)

# Guarantees: existential closure lets a fixed visible-turn selector choose an actual in-family reply after every legal draw.
# Why it matters: the checker assumes some response per draw and synthesizes the same response on repeated turns without past memory.
law markov_selector_closed_step:
  for +nodes: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {Predecessor.closed(nodes) == True{} : Bool}
  for member: {Policy.member(state, nodes) == True{} : Bool}
  Policy.StepGood(nodes, Value.step(~List<&2, Game.State>, ~Predecessor.choose_in_set, nodes, Game.draw(state, piece)))

# Guarantees: a fixed selector synthesized from an existentially closed family survives every finite legal prefix from each member.
# Why it matters: this certifies positional safety from the actual empty game when the family also contains Game.init().
law markov_positional_from_closed:
  for +nodes: +List<Game.State>
  for +start: Game.State
  for +pieces: +List<Game.Piece>
  for checked: {Predecessor.closed(nodes) == True{} : Bool}
  for member: {Policy.member(start, nodes) == True{} : Bool}
  {Value.run(~List<&2, Game.State>, ~Predecessor.choose_in_set, nodes, pieces)(start) == True{} : Bool}
