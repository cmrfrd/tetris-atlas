import Base
import ../Examples/Choice.bend as Examples
import ./ChoicePrefix.bend as Prefix
import ./ChoiceLaws.bend as Laws
import ./Process.bend as Logic
import ./ProcessLaws.bend as Local
import ./Arithmetic.bend as A
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./Bag.bend as Bag
import ../Tetris/Equality.bend as Keys
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T

# Both forms compute the same one-turn operator: an expression with successor
# states at the leaves, and a table of the replies that meet a target.

def outcome_exact(+depth: Nat, +outcome: G.Outcome) ->
  {T.evaluate(depth, T.outcome_choice(outcome)) == T.reaches(~Nat, ~T.survives, depth, outcome) : Bool}:
  match outcome:
    case G.Played{next, lines}: {==}
    case G.Invalid{}: Prefix.known_evaluation(depth, False{})
    case G.TopOut{}: Prefix.known_evaluation(depth, False{})

def replies_exact(+depth: Nat, +moves: +List<P.AtlasMove>, +turn: G.Turn) ->
  {T.evaluate(depth, T.reply_choices(moves, turn)) == T.some_reply(T.replies(~Nat, ~T.survives, moves, depth, turn)) : Bool}:
  match moves:
    case Nil{}: Prefix.known_evaluation(depth, False{})
    case Con{+move, +rest}:
      +outcome = P.play_move(turn, move)
      +head = T.outcome_choice(outcome)
      +tail = T.reply_choices(rest, turn)
      +a = T.evaluate(depth, head)
      +b = T.evaluate(depth, tail)
      +c = T.reaches(~Nat, ~T.survives, depth, outcome)
      +d = T.some_reply(T.replies(~Nat, ~T.survives, rest, depth, turn))
      Equal.trans(Bool, T.evaluate(depth, T.Any{head, tail}), Bool.or(a, b), Bool.or(c, d),
        Prefix.any_evaluation(depth, head, tail), Logic.combine(Bool.or, a, b, c, d,
          outcome_exact(depth, outcome), replies_exact(depth, rest, turn)))

def draw_exact(+depth: Nat, +drawn: Maybe<&2, G.Turn>, +tail: T.Choice, +rows: +List<+List<Bool>>,
  same: {T.evaluate(depth, tail) == T.can_stay(rows) : Bool}) ->
  {T.evaluate(depth, T.draw_choice(drawn, tail)) == T.can_stay(T.add_draw(~Nat, ~T.survives, depth, drawn, rows)) : Bool}:
  match drawn:
    case None{}: same
    case Some{+turn}:
      +head = T.reply_choices(C.candidates(), turn)
      +a = T.evaluate(depth, head)
      +b = T.evaluate(depth, tail)
      +c = T.some_reply(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn))
      +d = T.can_stay(rows)
      Equal.trans(Bool, T.evaluate(depth, T.All{head, tail}), Bool.and(a, b), Bool.and(c, d),
        Prefix.all_evaluation(depth, head, tail), Logic.combine(Bool.and, a, b, c, d,
          replies_exact(depth, C.candidates(), turn), same))

def choices_exact(+depth: Nat, +pieces: +List<G.Piece>, +state: G.State) ->
  {T.evaluate(depth, T.draw_choices(pieces, state)) ==
    T.can_stay(T.table(~Nat, ~T.survives, pieces, depth, state)) : Bool}:
  match pieces:
    case Nil{}: Prefix.known_evaluation(depth, True{})
    case Con{piece, +rest}:
      draw_exact(depth, G.draw(state, piece), T.draw_choices(rest, state),
        T.table(~Nat, ~T.survives, rest, depth, state), choices_exact(depth, rest, state))

def Laws.choice_horizon_step(depth, state):
  Equal.cong(Bool, Bool, bit => Bool.and(P.node_valid(state), bit),
    T.evaluate(depth, T.draw_choices(G.pieces(), state)),
    T.can_stay(T.table(~Nat, ~T.survives, G.pieces(), depth, state)),
    choices_exact(depth, G.pieces(), state))

def defeat_step(+admitted: Bool, +rows: +List<+List<Bool>>) ->
  {Bool.or(Bool.not(admitted), T.can_force_miss(rows)) == Bool.not(Bool.and(admitted, T.can_stay(rows))) : Bool}:
  +stays = T.can_stay(rows)
  Equal.trans(Bool, Bool.or(Bool.not(admitted), T.can_force_miss(rows)),
    Bool.or(Bool.not(admitted), Bool.not(stays)), Bool.not(Bool.and(admitted, stays)),
    Logic.combine(Bool.or, Bool.not(admitted), T.can_force_miss(rows), Bool.not(admitted), Bool.not(stays),
      {==}, Local.process_choice_duality(rows)),
    Logic.not_and(admitted, stays))

def Laws.choice_horizon_duality(depth, state):
  match depth:
    case 0n: {==}
    case 1n+rest:
      +rows = T.table(~Nat, ~T.survives, G.pieces(), rest, state)
      Equal.trans(Bool, T.defeats(1n+rest, state),
        Bool.not(Bool.and(P.node_valid(state), T.can_stay(rows))), Bool.not(T.survives(1n+rest, state)),
        defeat_step(P.node_valid(state), rows),
        Equal.cong(Bool, Bool, Bool.not, Bool.and(P.node_valid(state), T.can_stay(rows)), T.survives(1n+rest, state),
          Equal.sym(Bool, T.survives(1n+rest, state), Bool.and(P.node_valid(state), T.can_stay(rows)),
            Laws.choice_horizon_step(rest, state))))

def Laws.choice_horizon_prefix(shorter, longer, state, ordered, live):
  Prefix.evaluation_prefix(shorter, longer, T.Follow{state}, ordered, live)

# Collect the finitely many failure depths by taking their maximum.

def false_later(+earlier: Bool, +later: Bool, no: {earlier == False{} : Bool},
  prefix: {later == True{} : Bool} -> {earlier == True{} : Bool}) -> {later == False{} : Bool}:
  match later:
    case False{}: {==}
    case True{}:
      Empty.absurd({True{} == False{} : Bool}, A.false_true(Equal.trans(Bool, False{}, earlier, True{},
        Equal.sym(Bool, earlier, False{}, no), prefix({==}))))

def miss_later(+earlier: Nat, +later: Nat, +outcome: G.Outcome,
  ordered: {Nat.is_le(earlier, later) == True{} : Bool},
  no: {T.reaches(~Nat, ~T.survives, earlier, outcome) == False{} : Bool}) ->
  {T.reaches(~Nat, ~T.survives, later, outcome) == False{} : Bool}:
  match outcome:
    case G.Invalid{}: {==}
    case G.TopOut{}: {==}
    case G.Played{+next, lines}:
      false_later(T.survives(earlier, next), T.survives(later, next), no,
        yes => Laws.choice_horizon_prefix(earlier, later, next, ordered, yes))

def max_left(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n y: A.zero_le(y)
    case 1n+x 0n: A.le_refl(1n+x)
    case 1n+x 1n+y: max_left(x, y)

def max_right(+a: Nat, +b: Nat) -> {Nat.is_le(b, Nat.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n y: A.le_refl(y)
    case 1n+x 0n: A.zero_le(1n+x)
    case 1n+x 1n+y: max_right(x, y)

def MissesFrom(-depth: Nat, -moves: +List<P.AtlasMove>, -turn: G.Turn) -> Type:
  @+later: Nat -> {Nat.is_le(depth, later) == True{} : Bool} ->
    {T.all_replies_miss(T.replies(~Nat, ~T.survives, moves, later, turn)) == True{} : Bool}

def extend_cutoff(+move: P.AtlasMove, +rest: +List<P.AtlasMove>, +turn: G.Turn, +first: Nat, +tail: Nat,
  no: {T.reaches(~Nat, ~T.survives, first, P.play_move(turn, move)) == False{} : Bool},
  misses: MissesFrom(tail, rest, turn)) ->
  MissesFrom(Nat.max(first, tail), Con{move, rest}, turn):
  +later => ordered =>
    +within = ordered
    +end = Nat.max(first, tail)
    +outcome = P.play_move(turn, move)
    +hit = T.reaches(~Nat, ~T.survives, later, outcome)
    +no_first = miss_later(first, later, outcome, A.le_trans(first, end, later, max_left(first, tail), within), no)
    Policy.and_intro(Bool.not(hit), T.all_replies_miss(T.replies(~Nat, ~T.survives, rest, later, turn)),
      Equal.cong(Bool, Bool, Bool.not, hit, False{}, no_first),
      misses(later, A.le_trans(tail, end, later, max_right(first, tail), within)))

def merge_cutoffs(+move: P.AtlasMove, +rest: +List<P.AtlasMove>, +turn: G.Turn,
  head: Exists(Nat, depth => {T.reaches(~Nat, ~T.survives, depth, P.play_move(turn, move)) == False{} : Bool}),
  tail: Exists(Nat, depth => MissesFrom(depth, rest, turn))) ->
  Exists(Nat, depth => MissesFrom(depth, Con{move, rest}, turn)):
  (+head_depth, no) = head
  (+tail_depth, misses) = tail
  (Nat.max(head_depth, tail_depth), extend_cutoff(move, rest, turn, head_depth, tail_depth, no, misses))

def cutoff(+moves: +List<P.AtlasMove>, +turn: G.Turn, refuted: Laws.Refuted(turn, moves)) ->
  Exists(Nat, depth => MissesFrom(depth, moves, turn)):
  match moves:
    case Nil{}: (0n, +later => ordered => {==})
    case Con{+move, +rest}:
      (first, more) = refuted
      merge_cutoffs(move, rest, turn, first, cutoff(rest, turn, more))

def at_cutoff(+moves: +List<P.AtlasMove>, +turn: G.Turn, result: Exists(Nat, depth => MissesFrom(depth, moves, turn))) ->
  Exists(Nat, depth => {T.all_replies_miss(T.replies(~Nat, ~T.survives, moves, depth, turn)) == True{} : Bool}):
  (+depth, misses) = result
  (depth, misses(depth, A.le_refl(depth)))

def Laws.choice_uniform_reply_cutoff(moves, turn, refuted):
  at_cutoff(moves, turn, cutoff(moves, turn, refuted))

# Find the row of a specified legal draw, then lift its failure through OR.

def first_miss(+depth: Nat, +drawn: Maybe<&2, G.Turn>, +turn: G.Turn, +rows: +List<+List<Bool>>,
  accepted: {drawn == Some{turn} : Maybe<&2, G.Turn>},
  miss: {T.all_replies_miss(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn)) == True{} : Bool}) ->
  {T.can_force_miss(T.add_draw(~Nat, ~T.survives, depth, drawn, rows)) == True{} : Bool}:
  %Equal.sym(Maybe<&2, G.Turn>, drawn, Some{turn}, accepted) :
    {T.can_force_miss(T.add_draw(~Nat, ~T.survives, depth, _, rows)) == True{} : Bool}
  Prefix.or_left(T.all_replies_miss(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn)), T.can_force_miss(rows), miss)

def later_miss(+depth: Nat, +drawn: Maybe<&2, G.Turn>, +rows: +List<+List<Bool>>,
  miss: {T.can_force_miss(rows) == True{} : Bool}) ->
  {T.can_force_miss(T.add_draw(~Nat, ~T.survives, depth, drawn, rows)) == True{} : Bool}:
  match drawn:
    case None{}: miss
    case Some{turn}: Prefix.or_right(T.all_replies_miss(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn)), T.can_force_miss(rows), miss)

def draw_miss(+depth: Nat, +pieces: +List<G.Piece>, +state: G.State, +piece: G.Piece, +turn: G.Turn,
  listed: Keys.Member(G.Piece, piece, pieces), accepted: {G.draw(state, piece) == Some{turn} : Maybe<&2, G.Turn>},
  miss: {T.all_replies_miss(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn)) == True{} : Bool}) ->
  {T.can_force_miss(T.table(~Nat, ~T.survives, pieces, depth, state)) == True{} : Bool}:
  match pieces:
    case Nil{}: Empty.absurd({False{} == True{} : Bool}, listed)
    case Con{+first, +rest}:
      match listed:
        case Inl{same}:
          +after = G.draw(state, first)
          +actual = G.draw(state, piece)
          first_miss(depth, after, turn, T.table(~Nat, ~T.survives, rest, depth, state),
            Equal.trans(Maybe<&2, G.Turn>, after, actual, Some{turn},
              Equal.cong(G.Piece, Maybe<&2, G.Turn>, draw => G.draw(state, draw), first, piece,
                Equal.sym(G.Piece, piece, first, same)), accepted), miss)
        case Inr{later}:
          later_miss(depth, G.draw(state, first), T.table(~Nat, ~T.survives, rest, depth, state),
            draw_miss(depth, rest, state, piece, turn, later, accepted, miss))

def not_true_means_false(+bit: Bool, checked: {Bool.not(bit) == True{} : Bool}) -> {bit == False{} : Bool}:
  match bit:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(checked))

def defeat_from_row(+depth: Nat, +state: G.State,
  miss: {T.can_force_miss(T.table(~Nat, ~T.survives, G.pieces(), depth, state)) == True{} : Bool}) ->
  {T.survives(1n+depth, state) == False{} : Bool}:
  +defeat = T.defeats(1n+depth, state)
  +survives = T.survives(1n+depth, state)
  not_true_means_false(survives,
    Prefix.truth_to_equal(defeat, Bool.not(survives), Laws.choice_horizon_duality(1n+depth, state),
      Prefix.or_right(Bool.not(P.node_valid(state)), T.can_force_miss(T.table(~Nat, ~T.survives, G.pieces(), depth, state)), miss)))

def at_draw_cutoff(+state: G.State, +piece: G.Piece, +turn: G.Turn,
  drawn: {G.draw(state, piece) == Some{turn} : Maybe<&2, G.Turn>},
  result: Exists(Nat, depth => {T.all_replies_miss(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn)) == True{} : Bool})) ->
  Exists(Nat, depth => {T.survives(1n+depth, state) == False{} : Bool}):
  (+depth, miss) = result
  (depth, defeat_from_row(depth, state, draw_miss(depth, G.pieces(), state, piece, turn, Bag.piece_member(piece), drawn, miss)))

def Laws.choice_uniform_draw_cutoff(state, piece, turn, drawn, refuted):
  at_draw_cutoff(state, piece, turn, drawn, Laws.choice_uniform_reply_cutoff(C.candidates(), turn, refuted))
