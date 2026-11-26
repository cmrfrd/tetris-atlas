import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/Process.bend as Process

# 19. Choice across horizons

def Refuted(+turn: Game.Turn, moves: +List<Policy.AtlasMove>) -> Type:
  match moves:
    case Nil{}: Unit
    case Con{move, rest}:
      Exists(Nat, depth => {Process.reaches(~Nat, ~Process.survives, depth, Policy.play_move(turn, move)) == False{} : Bool}) &
      Refuted(turn, rest)

# Guarantees: one more turn of survival agrees exactly with the original choice table aimed at the previous horizon.
# Why it matters: finite survival iterates the same draw-before-placement operator.
law choice_horizon_step:
  for +depth: Nat
  for +state: Game.State
  {Process.survives(1n+depth, state) == Bool.and(Policy.node_valid(state),
    Process.can_stay(Process.table(~Nat, ~Process.survives, Game.pieces(), depth, state))) : Bool}

# Guarantees: at any specified horizon the adversary's defeat test complements the player's survival test.
# Why it matters: any failed finite survival obligation can be explained by a draw blocking every continuation.
law choice_horizon_duality:
  for +depth: Nat
  for +state: Game.State
  {Process.defeats(depth, state) == Bool.not(Process.survives(depth, state)) : Bool}

# Guarantees: surviving a longer finite horizon implies survival for every shorter horizon at the same state.
# Why it matters: survival regions form a descending chain as the horizon grows.
law choice_horizon_prefix:
  for +shorter: Nat
  for +longer: Nat
  for +state: Game.State
  for ordered: {Nat.is_le(shorter, longer) == True{} : Bool}
  for live: {Process.survives(longer, state) == True{} : Bool}
  {Process.survives(shorter, state) == True{} : Bool}

# Guarantees: individual finite refutations of all listed moves after a turn combine into a single finite horizon where every move fails.
# Why it matters: different cutoffs for different placements still yield one common cutoff for that draw.
law choice_uniform_reply_cutoff:
  for +moves: +List<Policy.AtlasMove>
  for +turn: Game.Turn
  for refuted: Refuted(turn, moves)
  exs depth: Nat
  {Process.all_replies_miss(Process.replies(~Nat, ~Process.survives, moves, depth, turn)) == True{} : Bool}

# Guarantees: one legal draw whose every candidate has a finite refutation supplies a finite losing horizon from the given state.
# Why it matters: a local family of continuations can prove defeat with one draw and one uniform time bound.
law choice_uniform_draw_cutoff:
  for +state: Game.State
  for +piece: Game.Piece
  for +turn: Game.Turn
  for drawn: {Game.draw(state, piece) == Some{turn} : Maybe<&2, Game.Turn>}
  for refuted: Refuted(turn, Predecessor.candidates())
  exs depth: Nat
  {Process.survives(1n+depth, state) == False{} : Bool}
