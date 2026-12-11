import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ./Arithmetic.bend as A
import ./ActionCoverageLaws.bend as Coverage
import ./ActionCoverage.bend as CoverageProof
import ./Process.bend as Logic
import ./ChoiceLaws.bend as Choice
import ./Choice.bend as ChoiceProof
import ./ChoicePrefix.bend as PrefixFacts
import ./SafetyLaws.bend as Laws
import ./Policy.bend as Valid
import ./Equality.bend as E

def both_exact(first: Bool, +rest: Bool) -> {S.both(first, unit => rest) == Bool.and(first, rest) : Bool}:
  match first:
    case True{}: {==}
    case False{}: {==}

def either_exact(first: Bool, +rest: Bool) -> {S.either(first, unit => rest) == Bool.or(first, rest) : Bool}:
  match first:
    case True{}: {==}
    case False{}: {==}

def both_to_and(+a: Bool, +b: Bool, yes: {S.both(a, unit => b) == True{} : Bool}) ->
  {Bool.and(a, b) == True{} : Bool}:
  PrefixFacts.truth_to_equal(S.both(a, unit => b), Bool.and(a, b), both_exact(a, b), yes)

def both_from_and(+a: Bool, +b: Bool, yes: {Bool.and(a, b) == True{} : Bool}) ->
  {S.both(a, unit => b) == True{} : Bool}:
  PrefixFacts.truth_from_equal(S.both(a, unit => b), Bool.and(a, b), both_exact(a, b), yes)

def either_to_or(+a: Bool, +b: Bool, yes: {S.either(a, unit => b) == True{} : Bool}) ->
  {Bool.or(a, b) == True{} : Bool}:
  PrefixFacts.truth_to_equal(S.either(a, unit => b), Bool.or(a, b), either_exact(a, b), yes)

def either_from_or(+a: Bool, +b: Bool, yes: {Bool.or(a, b) == True{} : Bool}) ->
  {S.either(a, unit => b) == True{} : Bool}:
  PrefixFacts.truth_from_equal(S.either(a, unit => b), Bool.or(a, b), either_exact(a, b), yes)

def known(~D: Data, ~admit: D -> G.State -> Bool, depth: Nat, bit: Bool, ctx: D) ->
  {S.evaluate(~D, ~admit, depth, T.Known{bit}, ctx) == bit : Bool}:
  match depth:
    case 0n: {==}
    case 1n+rest: {==}

def transport_known(~D: Data, ~admit: D -> G.State -> Bool, +s: Nat, +l: Nat, +bit: Bool, +ctx: D,
  live: {S.evaluate(~D, ~admit, l, T.Known{bit}, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, s, T.Known{bit}, ctx) == True{} : Bool}:
  PrefixFacts.truth_from_equal(S.evaluate(~D, ~admit, s, T.Known{bit}, ctx), bit, known(~D, ~admit, s, bit, ctx),
    PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, l, T.Known{bit}, ctx), bit, known(~D, ~admit, l, bit, ctx), live))

def eval_all(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +head: T.Choice, +tail: T.Choice, +ctx: D) ->
  {S.evaluate(~D, ~admit, depth, T.All{head, tail}, ctx) == S.both(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)) : Bool}:
  match depth:
    case 0n: {==}
    case 1n+rest: {==}

def eval_all_live(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +head: T.Choice, +tail: T.Choice, +ctx: D,
  live: {S.evaluate(~D, ~admit, depth, T.All{head, tail}, ctx) == True{} : Bool}) ->
  {S.both(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)) == True{} : Bool}:
  PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, depth, T.All{head, tail}, ctx),
    S.both(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)),
    eval_all(~D, ~admit, depth, head, tail, ctx), live)

def eval_all_live_back(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +head: T.Choice, +tail: T.Choice, +ctx: D,
  live: {S.both(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, T.All{head, tail}, ctx) == True{} : Bool}:
  PrefixFacts.truth_from_equal(S.evaluate(~D, ~admit, depth, T.All{head, tail}, ctx),
    S.both(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)),
    eval_all(~D, ~admit, depth, head, tail, ctx), live)

def eval_any(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +head: T.Choice, +tail: T.Choice, +ctx: D) ->
  {S.evaluate(~D, ~admit, depth, T.Any{head, tail}, ctx) == S.either(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)) : Bool}:
  match depth:
    case 0n: {==}
    case 1n+rest: {==}

def eval_any_live(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +head: T.Choice, +tail: T.Choice, +ctx: D,
  live: {S.evaluate(~D, ~admit, depth, T.Any{head, tail}, ctx) == True{} : Bool}) ->
  {S.either(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)) == True{} : Bool}:
  PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, depth, T.Any{head, tail}, ctx),
    S.either(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)),
    eval_any(~D, ~admit, depth, head, tail, ctx), live)

def eval_any_live_back(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +head: T.Choice, +tail: T.Choice, +ctx: D,
  live: {S.either(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, T.Any{head, tail}, ctx) == True{} : Bool}:
  PrefixFacts.truth_from_equal(S.evaluate(~D, ~admit, depth, T.Any{head, tail}, ctx),
    S.either(S.evaluate(~D, ~admit, depth, head, ctx), unit => S.evaluate(~D, ~admit, depth, tail, ctx)),
    eval_any(~D, ~admit, depth, head, tail, ctx), live)

def prefix(~D: Data, ~admit: D -> G.State -> Bool, +shorter: Nat, +longer: Nat, +tree: T.Choice, +ctx: D,
  +ordered: {Nat.is_le(shorter, longer) == True{} : Bool},
  live: {S.evaluate(~D, ~admit, longer, tree, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, shorter, tree, ctx) == True{} : Bool}:
  match shorter longer tree:
    case +s +l T.Known{+bit}:
      transport_known(~D, ~admit, s, l, bit, ctx, live)
    case 0n 0n T.Follow{state}: live
    case 0n 1n+l T.Follow{+state}:
      +a = admit(ctx, state)
      +b = S.evaluate(~D, ~admit, l, S.choices(G.pieces(), state), ctx)
      E.and_left(a, b, both_to_and(a, b, live))
    case 1n+s 0n T.Follow{+state}:
      Empty.absurd({S.evaluate(~D, ~admit, 1n+s, T.Follow{state}, ctx) == True{} : Bool}, A.false_true(ordered))
    case 1n+s 1n+l T.Follow{+state}:
      +a = admit(ctx, state)
      +replies = S.choices(G.pieces(), state)
      +b = S.evaluate(~D, ~admit, l, replies, ctx)
      +c = S.evaluate(~D, ~admit, s, replies, ctx)
      +yes = both_to_and(a, b, live)
      both_from_and(a, c, Valid.and_intro(a, c, E.and_left(a, b, yes),
        prefix(~D, ~admit, s, l, replies, ctx, ordered, E.and_right(a, b, yes))))
    case +s +l T.All{+head, +tail}:
      +a = S.evaluate(~D, ~admit, l, head, ctx)
      +b = S.evaluate(~D, ~admit, l, tail, ctx)
      +c = S.evaluate(~D, ~admit, s, head, ctx)
      +d = S.evaluate(~D, ~admit, s, tail, ctx)
      +yes = both_to_and(a, b, eval_all_live(~D, ~admit, l, head, tail, ctx, live))
      eval_all_live_back(~D, ~admit, s, head, tail, ctx, both_from_and(c, d,
        Valid.and_intro(c, d, prefix(~D, ~admit, s, l, head, ctx, ordered, E.and_left(a, b, yes)),
          prefix(~D, ~admit, s, l, tail, ctx, ordered, E.and_right(a, b, yes)))))
    case +s +l T.Any{+head, +tail}:
      +a = S.evaluate(~D, ~admit, l, head, ctx)
      +b = S.evaluate(~D, ~admit, l, tail, ctx)
      +c = S.evaluate(~D, ~admit, s, head, ctx)
      +d = S.evaluate(~D, ~admit, s, tail, ctx)
      eval_any_live_back(~D, ~admit, s, head, tail, ctx, either_from_or(c, d,
        PrefixFacts.or_preserves(a, b, c, d,
          yes => prefix(~D, ~admit, s, l, head, ctx, ordered, yes),
          yes => prefix(~D, ~admit, s, l, tail, ctx, ordered, yes),
          either_to_or(a, b, eval_any_live(~D, ~admit, l, head, tail, ctx, live)))))

def split_depth(+upper: Nat, +depth: Nat) ->
  Either<&2, &2, {Nat.is_le(depth, upper) == True{} : Bool}, {Nat.is_le(1n+upper, depth) == True{} : Bool}>:
  match upper depth:
    case _ 0n: Inl{{==}}
    case 0n 1n+rest: Inr{A.zero_le(rest)}
    case 1n+u 1n+d: split_depth(u, d)

def compare_bounds(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +better: G.State, +worse: G.State,
  +lower: Nat, +upper: Nat, +depth: Nat, ordered: {Nat.is_le(upper, lower) == True{} : Bool},
  reaches: {S.survives(~D, ~admit, lower, ctx, better) == True{} : Bool},
  cutoff: {S.survives(~D, ~admit, 1n+upper, ctx, worse) == False{} : Bool},
  rival: {S.survives(~D, ~admit, depth, ctx, worse) == True{} : Bool},
  split: Either<&2, &2, {Nat.is_le(depth, upper) == True{} : Bool}, {Nat.is_le(1n+upper, depth) == True{} : Bool}>) ->
  {S.survives(~D, ~admit, depth, ctx, better) == True{} : Bool}:
  match split:
    case Inl{before}:
      prefix(~D, ~admit, depth, lower, T.Follow{better}, ctx, A.le_trans(depth, upper, lower, before, ordered), reaches)
    case Inr{after}:
      +test = S.survives(~D, ~admit, 1n+upper, ctx, worse)
      Empty.absurd({S.survives(~D, ~admit, depth, ctx, better) == True{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, test, True{}, Equal.sym(Bool, test, False{}, cutoff),
          prefix(~D, ~admit, 1n+upper, depth, T.Follow{worse}, ctx, after, rival))))

def Laws.safety_dominates(D, admit, context, better, worse, lower, upper, depth, ordered, reaches, cutoff, rival):
  compare_bounds(~D, ~admit, context, better, worse, lower, upper, depth, ordered, reaches, cutoff, rival, split_depth(upper, depth))

def outcome_dominates(~D: Data, ~admit: D -> G.State -> Bool, +context: D, +lower: Nat, +depth: Nat,
  better: G.Outcome, worse: G.Outcome,
  reaches: {S.evaluate(~D, ~admit, lower, T.outcome_choice(better), context) == True{} : Bool},
  cutoff: {S.evaluate(~D, ~admit, 1n+lower, T.outcome_choice(worse), context) == False{} : Bool},
  available: {S.evaluate(~D, ~admit, depth, T.outcome_choice(worse), context) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, depth, T.outcome_choice(better), context) == True{} : Bool}:
  match better worse:
    case G.Played{next, lines} G.Played{other, cleared}:
      Laws.safety_dominates(~D, ~admit, context, next, other, lower, lower, depth, A.le_refl(lower), reaches, cutoff, available)
    case G.Played{next, lines} G.Invalid{}:
      Empty.absurd({S.survives(~D, ~admit, depth, context, next) == True{} : Bool},
        A.false_true(PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, depth, T.Known{False{}}, context),
          False{}, known(~D, ~admit, depth, False{}, context), available)))
    case G.Played{next, lines} G.TopOut{}:
      Empty.absurd({S.survives(~D, ~admit, depth, context, next) == True{} : Bool},
        A.false_true(PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, depth, T.Known{False{}}, context),
          False{}, known(~D, ~admit, depth, False{}, context), available)))
    case G.Invalid{} _:
      Empty.absurd({S.evaluate(~D, ~admit, depth, T.Known{False{}}, context) == True{} : Bool},
        A.false_true(PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, lower, T.Known{False{}}, context),
          False{}, known(~D, ~admit, lower, False{}, context), reaches)))

    case G.TopOut{} _:
      Empty.absurd({S.evaluate(~D, ~admit, depth, T.Known{False{}}, context) == True{} : Bool},
        A.false_true(PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, lower, T.Known{False{}}, context),
          False{}, known(~D, ~admit, lower, False{}, context), reaches)))

def Laws.safety_move_optimal_against(D, admit, context, turn, chosen, rival, lower, depth, reaches, cutoff, available):
  outcome_dominates(~D, ~admit, context, lower, depth, P.play_move(turn, chosen), P.play_move(turn, rival),
    reaches, cutoff, available)

def not_true(bit: Bool, yes: {Bool.not(bit) == True{} : Bool}) -> {bit == False{} : Bool}:
  match bit:
    case False{}: {==}
    case True{}: Equal.sym(Bool, False{}, True{}, yes)

def excluded_at(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +ctx: D, +turn: G.Turn, +rival: P.AtlasMove,
  moves: +List<P.AtlasMove>, member: C.ActionMember(rival, moves),
  none: {S.no_reply_at(~D, ~admit, depth, ctx, turn, moves) == True{} : Bool}) ->
  {S.move_survives(~D, ~admit, depth, ctx, turn, rival) == False{} : Bool}:
  match moves:
    case Nil{}:
      Empty.absurd({S.move_survives(~D, ~admit, depth, ctx, turn, rival) == False{} : Bool}, member)
    case Con{+move, +rest}:
      match member:
        case Inl{same}:
          +hit = S.move_survives(~D, ~admit, depth, ctx, turn, move)
          +tail = S.no_reply_at(~D, ~admit, depth, ctx, turn, rest)
          Equal.trans(Bool, S.move_survives(~D, ~admit, depth, ctx, turn, rival), hit, False{},
            Equal.cong(P.AtlasMove, Bool, S.move_survives(~D, ~admit, depth, ctx, turn), rival, move, same),
            not_true(hit, E.and_left(Bool.not(hit), tail, both_to_and(Bool.not(hit), tail, none))))
        case Inr{later}:
          +miss = Bool.not(S.move_survives(~D, ~admit, depth, ctx, turn, move))
          +tail = S.no_reply_at(~D, ~admit, depth, ctx, turn, rest)
          excluded_at(~D, ~admit, depth, ctx, turn, rival, rest, later,
            E.and_right(miss, tail, both_to_and(miss, tail, none)))

def Laws.safety_verified_best(D, admit, context, turn, chosen, rival, moves, future, depth, checked, member, available):
  +lower = S.move_survives(~D, ~admit, future, context, turn, chosen)
  +upper = S.no_reply_at(~D, ~admit, 1n+future, context, turn, moves)
  +proof = both_to_and(lower, upper, checked)
  Laws.safety_move_optimal_against(~D, ~admit, context, turn, chosen, rival, future, depth,
    E.and_left(lower, upper, proof),
    excluded_at(~D, ~admit, 1n+future, context, turn, rival, moves, member, E.and_right(lower, upper, proof)),
    available)

def reference_reply(+depth: Nat, +board: G.Board, +mask: U32, +piece: G.Piece) ->
  {T.evaluate(depth, T.reply_choices(C.actions(piece), G.Turn{board, mask, piece})) ==
    T.evaluate(depth, T.reply_choices(C.candidates(), G.Turn{board, mask, piece})) : Bool}:
  +turn = {G.Turn{board, mask, piece} : G.Turn}
  +a = T.evaluate(depth, T.reply_choices(C.actions(piece), turn))
  +b = T.some_reply(T.replies(~Nat, ~T.survives, C.actions(piece), depth, turn))
  +c = T.some_reply(T.replies(~Nat, ~T.survives, C.candidates(), depth, turn))
  +d = T.evaluate(depth, T.reply_choices(C.candidates(), turn))
  Equal.trans(Bool, a, b, d, ChoiceProof.replies_exact(depth, C.actions(piece), turn),
    Equal.trans(Bool, b, c, d, Equal.sym(Bool, c, b, Coverage.action_coverage_replies(~Nat, ~T.survives, depth, board, mask, piece)),
      Equal.sym(Bool, d, c, ChoiceProof.replies_exact(depth, C.candidates(), turn))))

def reference_draw(+depth: Nat, drawn: Maybe<&2, G.Turn>, +reduced: T.Choice, +full: T.Choice,
  tail: {T.evaluate(depth, reduced) == T.evaluate(depth, full) : Bool}) ->
  {T.evaluate(depth, S.draw_tree(drawn, reduced)) == T.evaluate(depth, T.draw_choice(drawn, full)) : Bool}:
  match drawn:
    case None{}: tail
    case Some{G.Turn{+board, +bag, +piece}}:
      +turn = {G.Turn{board, bag, piece} : G.Turn}
      +r = T.reply_choices(C.actions(piece), turn)
      +f = T.reply_choices(C.candidates(), turn)
      +a = T.evaluate(depth, r)
      +b = T.evaluate(depth, reduced)
      +c = T.evaluate(depth, f)
      +d = T.evaluate(depth, full)
      Equal.trans(Bool, T.evaluate(depth, T.All{r, reduced}), Bool.and(a, b), T.evaluate(depth, T.All{f, full}),
        PrefixFacts.all_evaluation(depth, r, reduced),
        Equal.trans(Bool, Bool.and(a, b), Bool.and(c, d), T.evaluate(depth, T.All{f, full}),
          Logic.combine(Bool.and, a, b, c, d, reference_reply(depth, board, bag, piece), tail),
          Equal.sym(Bool, T.evaluate(depth, T.All{f, full}), Bool.and(c, d), PrefixFacts.all_evaluation(depth, f, full))))

def reference_choices(+depth: Nat, pieces: +List<G.Piece>, +state: G.State) ->
  {T.evaluate(depth, S.choices(pieces, state)) == T.evaluate(depth, T.draw_choices(pieces, state)) : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{piece, +rest}:
      reference_draw(depth, G.draw(state, piece), S.choices(rest, state), T.draw_choices(rest, state),
        reference_choices(depth, rest, state))

def canonical(depth: Nat, tree: T.Choice) -> Bool:
  S.evaluate(~Unit, ~(unit => P.node_valid), depth, tree, Unit{})

def reference_eval(+depth: Nat, tree: T.Choice) ->
  {canonical(depth, tree) == T.evaluate(depth, tree) : Bool}:
  match depth tree:
    case +n T.Known{+bit}:
      Equal.trans(Bool, canonical(n, T.Known{bit}), bit, T.evaluate(n, T.Known{bit}),
        known(~Unit, ~(unit => P.node_valid), n, bit, Unit{}),
        Equal.sym(Bool, T.evaluate(n, T.Known{bit}), bit, PrefixFacts.known_evaluation(n, bit)))
    case 0n T.Follow{state}: {==}
    case 1n+n T.Follow{+state}:
      +valid = P.node_valid(state)
      +reduced = S.choices(G.pieces(), state)
      +full = T.draw_choices(G.pieces(), state)
      +a = canonical(n, reduced)
      +b = T.evaluate(n, reduced)
      +c = T.evaluate(n, full)
      Equal.trans(Bool, S.both(valid, unit => a), Bool.and(valid, a), Bool.and(valid, c), both_exact(valid, a),
        Equal.cong(Bool, Bool, Bool.and(valid), a, c,
          Equal.trans(Bool, a, b, c, reference_eval(n, reduced), reference_choices(n, G.pieces(), state))))
    case +n T.All{+head, +rest}:
      +a = canonical(n, head)
      +b = canonical(n, rest)
      +c = T.evaluate(n, head)
      +d = T.evaluate(n, rest)
      Equal.trans(Bool, canonical(n, T.All{head, rest}), S.both(a, unit => b), T.evaluate(n, T.All{head, rest}),
        eval_all(~Unit, ~(unit => P.node_valid), n, head, rest, Unit{}),
        Equal.trans(Bool, S.both(a, unit => b), Bool.and(a, b), T.evaluate(n, T.All{head, rest}), both_exact(a, b),
          Equal.trans(Bool, Bool.and(a, b), Bool.and(c, d), T.evaluate(n, T.All{head, rest}),
            Logic.combine(Bool.and, a, b, c, d, reference_eval(n, head), reference_eval(n, rest)),
            Equal.sym(Bool, T.evaluate(n, T.All{head, rest}), Bool.and(c, d), PrefixFacts.all_evaluation(n, head, rest)))))
    case +n T.Any{+head, +rest}:
      +a = canonical(n, head)
      +b = canonical(n, rest)
      +c = T.evaluate(n, head)
      +d = T.evaluate(n, rest)
      Equal.trans(Bool, canonical(n, T.Any{head, rest}), S.either(a, unit => b), T.evaluate(n, T.Any{head, rest}),
        eval_any(~Unit, ~(unit => P.node_valid), n, head, rest, Unit{}),
        Equal.trans(Bool, S.either(a, unit => b), Bool.or(a, b), T.evaluate(n, T.Any{head, rest}), either_exact(a, b),
          Equal.trans(Bool, Bool.or(a, b), Bool.or(c, d), T.evaluate(n, T.Any{head, rest}),
            Logic.combine(Bool.or, a, b, c, d, reference_eval(n, head), reference_eval(n, rest)),
            Equal.sym(Bool, T.evaluate(n, T.Any{head, rest}), Bool.or(c, d), PrefixFacts.any_evaluation(n, head, rest)))))

def Laws.safety_exact(depth, state):
  reference_eval(depth, T.Follow{state})

def use_representative(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +future: Nat, +depth: Nat,
  +board: G.Board, +bag: U32, +piece: G.Piece, +chosen: P.AtlasMove, +next: G.State, +lines: Nat,
  found: Coverage.Success(C.actions(piece), G.Turn{board, bag, piece}, next, lines),
  checked: {S.verify_turn(~D, ~admit, future, ctx, G.Turn{board, bag, piece}, chosen) == True{} : Bool},
  available: {S.survives(~D, ~admit, depth, ctx, next) == True{} : Bool}) ->
  {S.move_survives(~D, ~admit, depth, ctx, G.Turn{board, bag, piece}, chosen) == True{} : Bool}:
  (+representative, evidence) = found
  (member, played) = evidence
  +turn = {G.Turn{board, bag, piece} : G.Turn}
  Laws.safety_verified_best(~D, ~admit, ctx, turn, chosen, representative, C.actions(piece), future, depth, checked, member,
    PrefixFacts.truth_from_equal(S.move_survives(~D, ~admit, depth, ctx, turn, representative),
      S.survives(~D, ~admit, depth, ctx, next),
      Equal.cong(G.Outcome, Bool, outcome => S.evaluate(~D, ~admit, depth, T.outcome_choice(outcome), ctx),
        P.play_move(turn, representative), G.Played{next, lines}, played), available))

def verify_against_outcome(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +future: Nat, +depth: Nat,
  +board: G.Board, +bag: U32, +piece: G.Piece, +chosen: P.AtlasMove, +rotation: G.Rotation, +column: Nat,
  outcome: G.Outcome, played: {G.play(G.Turn{board, bag, piece}, rotation, column) == outcome : G.Outcome},
  checked: {S.verify_turn(~D, ~admit, future, ctx, G.Turn{board, bag, piece}, chosen) == True{} : Bool},
  available: {S.evaluate(~D, ~admit, depth, T.outcome_choice(outcome), ctx) == True{} : Bool}) ->
  {S.move_survives(~D, ~admit, depth, ctx, G.Turn{board, bag, piece}, chosen) == True{} : Bool}:
  match outcome:
    case G.Invalid{}:
      Empty.absurd({S.move_survives(~D, ~admit, depth, ctx, G.Turn{board, bag, piece}, chosen) == True{} : Bool},
        A.false_true(PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, depth, T.Known{False{}}, ctx),
          False{}, known(~D, ~admit, depth, False{}, ctx), available)))
    case G.TopOut{}:
      Empty.absurd({S.move_survives(~D, ~admit, depth, ctx, G.Turn{board, bag, piece}, chosen) == True{} : Bool},
        A.false_true(PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, depth, T.Known{False{}}, ctx),
          False{}, known(~D, ~admit, depth, False{}, ctx), available)))
    case G.Played{+next, +lines}:
      use_representative(~D, ~admit, ctx, future, depth, board, bag, piece, chosen, next, lines,
        Coverage.action_coverage_reduce(board, bag, piece, rotation, column, next, lines, played), checked, available)

def Laws.safety_verified_turn(D, admit, context, board, bag, piece, chosen, rival, future, depth, checked, available):
  match rival:
    case P.AtlasMove{+rotation, +column}:
      verify_against_outcome(~D, ~admit, context, future, depth, board, bag, piece, chosen, rotation, column,
        G.play(G.Turn{board, bag, piece}, rotation, column), {==}, checked, available)
