import Base
import ../Examples/LinearTail.bend as Tail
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

# An affine rectangle is presented as two diagonals. A cell is balanced when
# both diagonals have the same pair of bits, in either order.
type Diagonals is Data:
  Diagonals{a: Game.Board, b: Game.Board, c: Game.Board, d: Game.Board}

def EqualBitPairs(+a: Bool, +b: Bool, +c: Bool, +d: Bool) -> Data:
  Either<&2, &2,
    Sigma<&2, &2, {a == c : Bool}, _ => {b == d : Bool}>,
    Sigma<&2, &2, {a == d : Bool}, _ => {b == c : Bool}>>

def CellBalance(boards: Diagonals, +column: Nat, +row: Nat) -> Data:
  Diagonals{a, b, c, d} = boards
  EqualBitPairs(Linear.occupancy(a, column, row), Linear.occupancy(b, column, row),
    Linear.occupancy(c, column, row), Linear.occupancy(d, column, row))

def TermsBalance(+boards: Diagonals, terms: +List<Linear.Term>) -> Data:
  match terms:
    case Nil{}: Unit
    case Con{Linear.Term{column, row, expected, weight}, rest}:
      Sigma<&2, &2, CellBalance(boards, column, row), _ => TermsBalance(boards, rest)>

def FormBalance(boards: Diagonals, form: Linear.Affine) -> Data:
  Linear.Affine{bias, terms} = form
  TermsBalance(boards, terms)

# Guarantees: balancing the bits on the two diagonals gives equal sums of affine scores.
# Why it matters: the law applies to arbitrary biases, occupied and empty tests, and repeated terms.
law linear_balanced_diagonals:
  for +a: Game.Board
  for +b: Game.Board
  for +c: Game.Board
  for +d: Game.Board
  for +form: Linear.Affine
  for balanced: FormBalance(Diagonals{a, b, c, d}, form)
  {Nat.add(Linear.score(a, form), Linear.score(b, form)) ==
    Nat.add(Linear.score(c, form), Linear.score(d, form)) : Nat}

# Guarantees: two balanced affine forms cannot satisfy opposite ranking demands on the two diagonals when any demand is strict.
# Why it matters: with a fixed tie break, switching the winner on the opposite diagonal introduces strict preference.
law linear_opposite_diagonals_impossible:
  for +a: Game.Board
  for +b: Game.Board
  for +c: Game.Board
  for +d: Game.Board
  for +earlier: Linear.Affine
  for +later: Linear.Affine
  for first_balanced: FormBalance(Diagonals{a, b, c, d}, earlier)
  for second_balanced: FormBalance(Diagonals{a, b, c, d}, later)
  for on_a: {Nat.is_le(Linear.score(a, later), Linear.score(a, earlier)) == True{} : Bool}
  for on_b: {Nat.is_le(Linear.score(b, later), Linear.score(b, earlier)) == True{} : Bool}
  for on_c: {Nat.is_lt(Linear.score(c, earlier), Linear.score(c, later)) == True{} : Bool}
  for on_d: {Nat.is_le(Linear.score(d, earlier), Linear.score(d, later)) == True{} : Bool}
  Empty

def first_column_from(source: Game.Board, rest: Game.Board) -> Game.Board:
  Game.Board{a, b, c, d, e, f, g, h, i, j} = source
  Game.Board{k, l, m, n, o, p, q, r, s, t} = rest
  Game.Board{a, l, m, n, o, p, q, r, s, t}

# Guarantees: exchanging the first columns of any two boards gives a concrete rectangle that defeats opposite preferences.
# Why it matters: these four boards require no additional premise about feature balance.
law linear_first_column_swap_impossible:
  for +a: Game.Board
  for +b: Game.Board
  for +earlier: Linear.Affine
  for +later: Linear.Affine
  for on_a: {Nat.is_le(Linear.score(a, later), Linear.score(a, earlier)) == True{} : Bool}
  for on_b: {Nat.is_le(Linear.score(b, later), Linear.score(b, earlier)) == True{} : Bool}
  for on_c: {Nat.is_lt(Linear.score(first_column_from(b, a), earlier), Linear.score(first_column_from(b, a), later)) == True{} : Bool}
  for on_d: {Nat.is_le(Linear.score(first_column_from(a, b), earlier), Linear.score(first_column_from(a, b), later)) == True{} : Bool}
  Empty

def tail_passes(+board: Game.Board, earlier_wins: Bool) -> Bool:
  Tail.completes_tail(Policy.play_move(Tail.board_turn(board),
    Policy.choose_if(Policy.AtlasMove{Game.R90{}, 0n}, unit => Policy.AtlasMove{Game.R270{}, 0n}, earlier_wins)))

def pair_passes(+board: Game.Board, earlier: Linear.Affine, later: Linear.Affine) -> Bool:
  tail_passes(board, Nat.is_le(Linear.score(board, later), Linear.score(board, earlier)))

# Guarantees: no pair of raw affine forms for the two required T placements completes the bag tail on all four boards.
# Why it matters: the completed T and O drops supply the conflicting ranking requirements.
law linear_tail_affine_pair_impossible:
  for +earlier: Linear.Affine
  for +later: Linear.Affine
  for a: {pair_passes(Tail.lower_front_original(), earlier, later) == True{} : Bool}
  for b: {pair_passes(Tail.upper_front_original(), earlier, later) == True{} : Bool}
  for c: {pair_passes(Tail.lower_front_swapped(), earlier, later) == True{} : Bool}
  for d: {pair_passes(Tail.upper_front_swapped(), earlier, later) == True{} : Bool}
  Empty

# Guarantees: two matching visible turns produce the same affine move and the same complete played outcome.
# Why it matters: no history flag or prior placement can affect a fixed affine policy once the visible turn agrees.
law linear_markov_choice:
  for +contexts: +List<Linear.Context>
  for +left: Game.Turn
  for +right: Game.Turn
  for same: {Policy.turn_same(left, right) == True{} : Bool}
  {Linear.choose(contexts, left) == Linear.choose(contexts, right) : Policy.AtlasMove} &
  {Policy.play_move(left, Linear.choose(contexts, left)) ==
    Policy.play_move(right, Linear.choose(contexts, right)) : Game.Outcome}

# Guarantees: a bank containing one affine form scores every board exactly as that form does.
# Why it matters: a maximum over several forms extends the raw affine model while retaining its single-form case.
law linear_singleton_bank:
  for +board: Game.Board
  for +form: Linear.Affine
  {Linear.bank_score([form], board) == Linear.score(board, form) : Nat}

# Guarantees: replacing each action's affine form with its singleton bank preserves the chosen move exactly.
# Why it matters: score banks extend the existing model with identical action order, defaults, and ties.
law linear_singleton_banks_same_move:
  for +forms: +List<Linear.Affine>
  for +turn: Game.Turn
  {Linear.choose_banks(Linear.singleton_banks(forms), turn) ==
    Linear.choose_forms(forms, turn) : Policy.AtlasMove}

# Guarantees: matching visible turns give identical choices under the same score banks.
# Why it matters: adding piecewise-affine scores requires no history or extra observation.
law linear_banks_markov_choice:
  for +banks: +List<+List<Linear.Affine>>
  for +left: Game.Turn
  for +right: Game.Turn
  for same: {Policy.turn_same(left, right) == True{} : Bool}
  {Linear.choose_banks(banks, left) == Linear.choose_banks(banks, right) : Policy.AtlasMove}
