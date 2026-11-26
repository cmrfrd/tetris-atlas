import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Linear.bend as Linear
import ../Tetris/Policy.bend as Policy
import ../Tetris/Value.bend as Value

# 16. Linear policies on raw board bits

# Guarantees: the scores from rewarding a bit and its complement sum to the weight.
# Why it matters: a complemented feature implements a negative coefficient up to a constant.
law linear_complement_weight:
  for +bit: Bool
  for +weight: Nat
  {Nat.add(Linear.contribution(True{}, bit, weight), Linear.contribution(False{}, bit, weight)) == weight : Nat}

# Guarantees: the ranked selector returns the maximum score, with zero as the empty-list convention.
# Why it matters: verification must replay the same raw score ordering as the policy.
law linear_argmax_score:
  for +candidates: +List<Linear.Rated>
  {Linear.points_or_zero(Linear.argmax(candidates)) == Linear.maximum(candidates) : Nat}

# Guarantees: when comparing equal scores, the earlier placement wins.
# Why it matters: repeated visible turns always get the same deterministic tie break.
law linear_tie_keeps_first:
  for +first: Policy.AtlasMove
  for +second: Policy.AtlasMove
  for +points: Nat
  {Linear.compare(Linear.Rated{first, points}, Linear.Rated{second, points}) ==
    Linear.Rated{first, points} : Linear.Rated}

# Guarantees: every listed turn in a closed support plays the linear policy's exact move and reaches an admitted successor whose every legal next draw stays in the support.
# Why it matters: the verifier cannot substitute a safer move for the argmax.
law linear_closed_step:
  for +cert: Linear.Certificate
  for +turn: Game.Turn
  for closed: {Linear.closed(cert) == True{} : Bool}
  for inside: Value.AtLeast(1n, Linear.key_score(cert, turn))
  Value.SafeOutcome(Linear.key_score(cert), 1n, Policy.play_move(turn, Linear.choose_cert(cert, turn)))

# Guarantees: closure for the linear selector and entry into its support from all first draws give successful play on every finite legal prefix.
# Why it matters: a passing certificate proves survival from the actual empty board under the same affine policy.
law linear_verified_new_game:
  for +cert: Linear.Certificate
  for +pieces: +List<Game.Piece>
  for closed: {Linear.closed(cert) == True{} : Bool}
  for entry: {Value.keys_entry(Linear.keys(cert)) == True{} : Bool}
  {Value.run(~Linear.Certificate, ~Linear.choose_cert, cert, pieces)(Game.init()) == True{} : Bool}
