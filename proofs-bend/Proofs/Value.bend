import Base
import ./Bag.bend as Bag
import ../Tetris/Equality.bend as Keys
import ./ValueLaws.bend as Laws
import ../Tetris/Predecessor.bend as Actions
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./Equality.bend as E
import ./Policy.bend as Policy

# Numeric thresholds

def indicator(bit: Bool) -> {Nat.is_le(1n, V.Mark(bit)) == bit : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def or_false(+bit: Bool) -> {bit == Bool.or(bit, False{}) : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def max_threshold(+level: Nat, +a: Nat, +b: Nat) ->
  {Nat.is_le(level, Nat.max(a, b)) == Bool.or(Nat.is_le(level, a), Nat.is_le(level, b)) : Bool}:
  match level a b:
    case 0n x y:
      +either = Bool.or(Nat.is_le(0n, x), Nat.is_le(0n, y))
      Equal.trans(Bool, Nat.is_le(0n, Nat.max(x, y)), True{}, either, A.zero_le(Nat.max(x, y)),
        Equal.sym(Bool, either, True{}, Equal.cong(Bool, Bool, bit => Bool.or(bit, Nat.is_le(0n, y)), Nat.is_le(0n, x), True{}, A.zero_le(x))))
    case 1n+n 0n _: {==}
    case 1n+n 1n+x 0n: or_false(Nat.is_le(n, x))
    case 1n+n 1n+x 1n+y: max_threshold(n, x, y)

def or_pick(+a: Bool, +b: Bool, checked: {Bool.or(a, b) == True{} : Bool}) ->
  Either<&2, &2, {a == True{} : Bool}, {b == True{} : Bool}>:
  match a:
    case False{}: Inr{checked}
    case True{}: Inl{{==}}

def or_intro(+a: Bool, +b: Bool, proof: Either<&2, &2, {a == True{} : Bool}, {b == True{} : Bool}>) ->
  {Bool.or(a, b) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}:
      match proof:
        case Inl{bad}: Empty.absurd({b == True{} : Bool}, A.false_true(bad))
        case Inr{yes}: yes

# Worst-draw ratings, placement choice, and their witnesses

def draw_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +level: Nat,
  +drawn: Maybe<&2, G.Turn>, checked: V.AtLeast(level, V.draw_rating(~D, ~score, context, level, drawn))) ->
  V.DrawOK(score(context), level, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: checked

def draw_complete(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +level: Nat,
  +drawn: Maybe<&2, G.Turn>, ok: V.DrawOK(score(context), level, drawn)) ->
  V.AtLeast(level, V.draw_rating(~D, ~score, context, level, drawn)):
  match drawn:
    case None{}: A.le_refl(level)
    case Some{turn}: ok

def floor_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +level: Nat,
  +pieces: +List<G.Piece>, +state: G.State, checked: V.AtLeast(level, V.floor(~D, ~score, context, level, pieces, state))) ->
  V.FloorOK(score(context), level, pieces, state):
  match pieces:
    case Nil{}: Unit{}
    case Con{+piece, +rest}:
      +drawn = G.draw(state, piece)
      +head = V.draw_rating(~D, ~score, context, level, drawn)
      +tail = V.floor(~D, ~score, context, level, rest, state)
      +both = Equal.trans(Bool, Bool.and(Nat.is_le(level, head), Nat.is_le(level, tail)),
        Nat.is_le(level, Nat.min(head, tail)), True{},
        Equal.sym(Bool, Nat.is_le(level, Nat.min(head, tail)), Bool.and(Nat.is_le(level, head), Nat.is_le(level, tail)), A.min_threshold(level, head, tail)), checked)
      (draw_sound(~D, ~score, context, level, drawn, E.and_left(Nat.is_le(level, head), Nat.is_le(level, tail), both)),
       floor_sound(~D, ~score, context, level, rest, state, E.and_right(Nat.is_le(level, head), Nat.is_le(level, tail), both)))

def floor_complete(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +level: Nat,
  +pieces: +List<G.Piece>, +state: G.State, ok: V.FloorOK(score(context), level, pieces, state)) ->
  V.AtLeast(level, V.floor(~D, ~score, context, level, pieces, state)):
  match pieces:
    case Nil{}: A.le_refl(level)
    case Con{+piece, +rest}:
      (first, later) = ok
      +drawn = G.draw(state, piece)
      A.min_lower(level, V.draw_rating(~D, ~score, context, level, drawn), V.floor(~D, ~score, context, level, rest, state),
        draw_complete(~D, ~score, context, level, drawn, first), floor_complete(~D, ~score, context, level, rest, state, later))

def played_rating_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +next: G.State, +lines: Nat, +valid: Bool, same: {P.node_valid(next) == valid : Bool},
  passing: V.AtLeast(1n+lower, V.legal_rating(valid, unit => V.floor(~D, ~score, context, 1n+lower, G.pieces(), next)))) ->
  V.OutcomeOK(score(context), 1n+lower, G.Played{next, lines}):
  match valid:
    case False{}: Empty.absurd(V.OutcomeOK(score(context), 1n+lower, G.Played{next, lines}), A.false_true(passing))
    case True{}: (same, floor_sound(~D, ~score, context, 1n+lower, G.pieces(), next, passing))

def rating_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +outcome: G.Outcome, checked: V.AtLeast(1n+lower, V.rating(~D, ~score, context, 1n+lower, outcome))) ->
  V.OutcomeOK(score(context), 1n+lower, outcome):
  match outcome:
    case G.Invalid{}: A.false_true(checked)
    case G.TopOut{}: A.false_true(checked)
    case G.Played{+next, lines}: played_rating_sound(~D, ~score, context, lower, next, lines, P.node_valid(next), {==}, checked)

def rating_complete(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +outcome: G.Outcome, ok: V.OutcomeOK(score(context), 1n+lower, outcome)) ->
  V.AtLeast(1n+lower, V.rating(~D, ~score, context, 1n+lower, outcome)):
  match outcome:
    case G.Invalid{}: Empty.absurd(V.AtLeast(1n+lower, 0n), ok)
    case G.TopOut{}: Empty.absurd(V.AtLeast(1n+lower, 0n), ok)
    case G.Played{+next, lines}:
      (valid, all) = ok
      %Equal.sym(Bool, P.node_valid(next), True{}, valid) :
        V.AtLeast(1n+lower, V.legal_rating(_, unit => V.floor(~D, ~score, context, 1n+lower, G.pieces(), next)))
      floor_complete(~D, ~score, context, 1n+lower, G.pieces(), next, all)

def best_choice(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +move: P.AtlasMove, +rest: +List<P.AtlasMove>, +turn: G.Turn,
  pick: Either<&2, &2,
    V.AtLeast(1n+lower, V.rating(~D, ~score, context, 1n+lower, P.play_move(turn, move))),
    V.AtLeast(1n+lower, V.best(~D, ~score, context, 1n+lower, rest, turn))>,
  tail: V.AtLeast(1n+lower, V.best(~D, ~score, context, 1n+lower, rest, turn)) ->
    V.HasPreservingMove(score(context), 1n+lower, rest, turn)) ->
  V.HasPreservingMove(score(context), 1n+lower, Con{move, rest}, turn):
  match pick:
    case Inl{first}: Inl{rating_sound(~D, ~score, context, lower, P.play_move(turn, move), first)}
    case Inr{later}: Inr{tail(later)}

def best_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +moves: +List<P.AtlasMove>, +turn: G.Turn, checked: V.AtLeast(1n+lower, V.best(~D, ~score, context, 1n+lower, moves, turn))) ->
  V.HasPreservingMove(score(context), 1n+lower, moves, turn):
  match moves:
    case Nil{}: A.false_true(checked)
    case Con{+move, +rest}:
      +outcome = P.play_move(turn, move)
      +head = V.rating(~D, ~score, context, 1n+lower, outcome)
      +tail = V.best(~D, ~score, context, 1n+lower, rest, turn)
      +either = Equal.trans(Bool, Bool.or(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail)),
        Nat.is_le(1n+lower, Nat.max(head, tail)), True{},
        Equal.sym(Bool, Nat.is_le(1n+lower, Nat.max(head, tail)), Bool.or(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail)), max_threshold(1n+lower, head, tail)), checked)
      best_choice(~D, ~score, context, lower, move, rest, turn,
        or_pick(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail), either),
        later => best_sound(~D, ~score, context, lower, rest, turn, later))

def best_complete(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +moves: +List<P.AtlasMove>, +turn: G.Turn, ok: V.HasPreservingMove(score(context), 1n+lower, moves, turn)) ->
  V.AtLeast(1n+lower, V.best(~D, ~score, context, 1n+lower, moves, turn)):
  match moves:
    case Nil{}: Empty.absurd(V.AtLeast(1n+lower, 0n), ok)
    case Con{+move, +rest}:
      match ok:
        case Inl{first}:
          +outcome = P.play_move(turn, move)
          +head = V.rating(~D, ~score, context, 1n+lower, outcome)
          +tail = V.best(~D, ~score, context, 1n+lower, rest, turn)
          %Equal.sym(Bool, Nat.is_le(1n+lower, Nat.max(head, tail)), Bool.or(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail)), max_threshold(1n+lower, head, tail)) : {_ == True{} : Bool}
          or_intro(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail), Inl{rating_complete(~D, ~score, context, lower, outcome, first)})
        case Inr{later}:
          +head = V.rating(~D, ~score, context, 1n+lower, P.play_move(turn, move))
          +tail = V.best(~D, ~score, context, 1n+lower, rest, turn)
          %Equal.sym(Bool, Nat.is_le(1n+lower, Nat.max(head, tail)), Bool.or(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail)), max_threshold(1n+lower, head, tail)) : {_ == True{} : Bool}
          or_intro(Nat.is_le(1n+lower, head), Nat.is_le(1n+lower, tail), Inr{best_complete(~D, ~score, context, lower, rest, turn, later)})

# Safety by induction on legal draw prefixes

def floor_draw(-score: G.Turn -> Nat, +level: Nat, +pieces: +List<G.Piece>,
  +state: G.State, +piece: G.Piece, belongs: Keys.Member(G.Piece, piece, pieces),
  ok: V.FloorOK(score, level, pieces, state)) -> V.DrawOK(score, level, G.draw(state, piece)):
  match pieces:
    case Nil{}: Empty.absurd(V.DrawOK(score, level, G.draw(state, piece)), belongs)
    case Con{+head, +rest}:
      match belongs:
        case Inl{same}:
          (first, later) = ok
          %Equal.sym(G.Piece, piece, head, same) : V.DrawOK(score, level, G.draw(state, _))
          first
        case Inr{there}:
          (first, later) = ok
          floor_draw(score, level, rest, state, piece, there, later)

def safe_draw(~D: Data, ~score: D -> G.Turn -> Nat, ~choose: D -> G.Turn -> P.AtlasMove,
  ~Certificate: D -> Nat -> Data,
  ~closed: @+ctx: D -> @+level: Nat -> @+turn: G.Turn -> Certificate(ctx, level) ->
    V.AtLeast(level, score(ctx, turn)) -> V.SafeOutcome(score(ctx), level, P.play_move(turn, choose(ctx, turn))),
  +context: D, +level: Nat, +drawn: Maybe<&2, G.Turn>, cert: Certificate(context, level),
  ok: V.DrawOK(score(context), level, drawn)) ->
  V.SafeStep(score(context), level, V.step(~D, ~choose, context, drawn)):
  match drawn:
    case None{}: Unit{}
    case Some{turn}: closed(context, level, turn, cert, ok)

def resume_safe(-score: G.Turn -> Nat, +level: Nat, +result: Maybe<&2, G.Outcome>,
  -run: G.State -> Bool, ok: V.SafeStep(score, level, result),
  child: @next: G.State -> V.region(score, level, next) -> {run(next) == True{} : Bool}) ->
  {P.resume(run, result) == True{} : Bool}:
  match result:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool}, ok)
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool}, ok)
    case Some{G.Played{next, lines}}: child(next, ok)

# The model supplies a reusable proof of its local closure. The induction is
# independent of the choice of score or policy and enumerates no board states.
def prefix(~D: Data, ~score: D -> G.Turn -> Nat, ~choose: D -> G.Turn -> P.AtlasMove,
  ~Certificate: D -> Nat -> Data,
  ~closed: @+ctx: D -> @+level: Nat -> @+turn: G.Turn -> Certificate(ctx, level) ->
    V.AtLeast(level, score(ctx, turn)) -> V.SafeOutcome(score(ctx), level, P.play_move(turn, choose(ctx, turn))),
  +context: D, +level: Nat, +pieces: +List<G.Piece>, +state: G.State,
  +cert: Certificate(context, level), start: V.region(score(context), level, state)) ->
  {V.run(~D, ~choose, context, pieces)(state) == True{} : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      (admitted, all) = start
      +drawn = G.draw(state, piece)
      ok = floor_draw(score(context), level, G.pieces(), state, piece, Bag.piece_member(piece), all)
      resume_safe(score(context), level, V.step(~D, ~choose, context, drawn), V.run(~D, ~choose, context, rest),
        safe_draw(~D, ~score, ~choose, ~Certificate, ~closed, context, level, drawn, cert, ok),
        next => good => prefix(~D, ~score, ~choose, ~Certificate, ~closed, context, level, rest, next, cert, good))

# Translation of finite verified policy tables

def atlas_draw(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +drawn: Maybe<&2, G.Turn>,
  good: P.GoodDraw(policy, nodes, drawn)) ->
  V.DrawOK(V.score_atlas(V.Atlas{policy, nodes}), 1n, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{+turn}:
      +bit = P.good_outcome(nodes, P.respond(policy, turn))
      Equal.trans(Bool, Nat.is_le(1n, V.Mark(bit)), bit, True{}, indicator(bit),
        Policy.outcome_complete(nodes, P.respond(policy, turn), good))

def atlas_floor(+policy: +List<P.AtlasRule>, +nodes: +List<G.State>, +state: G.State, pieces: +List<G.Piece>,
  +checked: {P.closed_check(policy, nodes) == True{} : Bool},
  +member: {P.member(state, nodes) == True{} : Bool}) ->
  V.FloorOK(V.score_atlas(V.Atlas{policy, nodes}), 1n, pieces, state):
  match pieces:
    case Nil{}: Unit{}
    case Con{+piece, rest}:
      (atlas_draw(policy, nodes, G.draw(state, piece), Policy.closed_piece(policy, nodes, state, piece, checked, member)),
       atlas_floor(policy, nodes, state, rest, checked, member))

def atlas_region(+atlas: V.Atlas, +state: G.State, +checked: V.Checked(atlas),
  +member: {P.member(state, V.atlas_nodes(atlas)) == True{} : Bool}) ->
  V.region(V.score_atlas(atlas), 1n, state):
  match atlas:
    case V.Atlas{+policy, +nodes}:
      (Policy.closed_admitted(policy, nodes, state, checked, member),
       atlas_floor(policy, nodes, state, G.pieces(), checked, member))

def atlas_outcome(+atlas: V.Atlas, +outcome: G.Outcome, checked: V.Checked(atlas),
  good: P.GoodOutcome(V.atlas_nodes(atlas), outcome)) -> V.SafeOutcome(V.score_atlas(atlas), 1n, outcome):
  match outcome:
    case G.Invalid{}: good
    case G.TopOut{}: good
    case G.Played{next, lines}: atlas_region(atlas, next, checked, good)

def atlas_step(+atlas: V.Atlas, +turn: G.Turn, checked: V.Checked(atlas),
  scored: V.AtLeast(1n, V.score_atlas(atlas, turn))) ->
  V.SafeOutcome(V.score_atlas(atlas), 1n, P.play_move(turn, V.choose_atlas(atlas, turn))):
  match atlas:
    case V.Atlas{+policy, +nodes}:
      +outcome = P.respond(policy, turn)
      +bit = P.good_outcome(nodes, outcome)
      +limit = Nat.is_le(1n, V.Mark(bit))
      accepted = Equal.trans(Bool, bit, limit, True{}, Equal.sym(Bool, limit, bit, indicator(bit)), scored)
      atlas_outcome(V.Atlas{policy, nodes}, outcome, checked, Policy.outcome_sound(nodes, outcome, accepted))

def AtlasAt(atlas: V.Atlas, level: Nat) -> Data:
  Sigma<&2, &2, {level == 1n : Nat}, _ => V.Checked(atlas)>

def atlas_closed(+atlas: V.Atlas, +level: Nat, +turn: G.Turn, certified: AtlasAt(atlas, level),
  scored: V.AtLeast(level, V.score_atlas(atlas, turn))) ->
  V.SafeOutcome(V.score_atlas(atlas), level, P.play_move(turn, V.choose_atlas(atlas, turn))):
  (+same, checked) = certified
  %Equal.sym(Nat, level, 1n, same) : V.SafeOutcome(V.score_atlas(atlas), _, P.play_move(turn, V.choose_atlas(atlas, turn)))
  atlas_step(atlas, turn, checked, A.le_left(level, 1n, V.score_atlas(atlas, turn), same, scored))

# Descent outside a target

def lt_succ_le(+lower: Nat, +upper: Nat, lt: {Nat.is_lt(lower, upper) == True{} : Bool}) ->
  V.AtLeast(1n+lower, upper):
  match lower upper:
    case 0n 0n: lt
    case 0n 1n+r: A.zero_le(r)
    case 1n+n 0n: lt
    case 1n+n 1n+r: lt_succ_le(n, r, lt)

def rank_bound(+ranks: +List<Nat>, +start: Nat, decreases: V.Drops(start, ranks)) ->
  V.AtLeast(V.rank_steps(ranks), start):
  match ranks:
    case Nil{}: A.zero_le(start)
    case Con{+next, +rest}:
      (strict, after) = decreases
      A.le_trans(1n+V.rank_steps(rest), 1n+next, start, rank_bound(rest, next, after), lt_succ_le(next, start, strict))

# Soundness of the first passing placement

def rejected_head(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +move: P.AtlasMove, +rest: +List<P.AtlasMove>, +turn: G.Turn,
  rejected: {Nat.is_le(1n+lower, V.rating(~D, ~score, context, 1n+lower, P.play_move(turn, move))) == False{} : Bool},
  known: V.HasPreservingMove(score(context), 1n+lower, Con{move, rest}, turn)) ->
  V.HasPreservingMove(score(context), 1n+lower, rest, turn):
  match known:
    case Inr{later}: later
    case Inl{first}:
      +outcome = P.play_move(turn, move)
      +passes = Nat.is_le(1n+lower, V.rating(~D, ~score, context, 1n+lower, outcome))
      Empty.absurd(V.HasPreservingMove(score(context), 1n+lower, rest, turn),
        A.false_true(Equal.trans(Bool, False{}, passes, True{}, Equal.sym(Bool, passes, False{}, rejected),
          rating_complete(~D, ~score, context, lower, outcome, first))))

def select_if_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +move: P.AtlasMove, +rest: +List<P.AtlasMove>, +turn: G.Turn, +fits: Bool,
  +aligned: {Nat.is_le(1n+lower, V.rating(~D, ~score, context, 1n+lower, P.play_move(turn, move))) == fits : Bool},
  known: V.HasPreservingMove(score(context), 1n+lower, Con{move, rest}, turn),
  later: V.HasPreservingMove(score(context), 1n+lower, rest, turn) ->
    V.OutcomeOK(score(context), 1n+lower, P.play_move(turn, V.select(~D, ~score, context, 1n+lower, rest, turn)))) ->
  V.OutcomeOK(score(context), 1n+lower,
    P.play_move(turn, P.choose_if(move, unit => V.select(~D, ~score, context, 1n+lower, rest, turn), fits))):
  match fits:
    case True{}: rating_sound(~D, ~score, context, lower, P.play_move(turn, move), aligned)
    case False{}: later(rejected_head(~D, ~score, context, lower, move, rest, turn, aligned, known))

def select_sound(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +moves: +List<P.AtlasMove>, +turn: G.Turn, known: V.HasPreservingMove(score(context), 1n+lower, moves, turn)) ->
  V.OutcomeOK(score(context), 1n+lower, P.play_move(turn, V.select(~D, ~score, context, 1n+lower, moves, turn))):
  match moves:
    case Nil{}: Empty.absurd(V.OutcomeOK(score(context), 1n+lower, P.play_move(turn, V.select(~D, ~score, context, 1n+lower, Nil{}, turn))), known)
    case Con{+move, +rest}:
      +fits = Nat.is_le(1n+lower, V.rating(~D, ~score, context, 1n+lower, P.play_move(turn, move)))
      select_if_sound(~D, ~score, context, lower, move, rest, turn, fits, {==}, known,
        later => select_sound(~D, ~score, context, lower, rest, turn, later))

def outcome_region(-score: G.Turn -> Nat, +level: Nat, +outcome: G.Outcome,
  good: V.OutcomeOK(score, level, outcome)) -> V.SafeOutcome(score, level, outcome):
  match outcome:
    case G.Invalid{}: good
    case G.TopOut{}: good
    case G.Played{+next, lines}:
      (valid, all) = good
      (Policy.node_valid_sound(next, valid), all)

def score_choice(~D: Data, ~score: D -> G.Turn -> Nat, +context: D, +lower: Nat,
  +turn: G.Turn, passing: V.AtLeast(1n+lower, V.continuation(~D, ~score, context, 1n+lower, turn))) ->
  V.SafeOutcome(score(context), 1n+lower, P.play_move(turn, V.choose_scored(~D, ~score, context, 1n+lower, turn))):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      +visible = {G.Turn{board, remaining, piece} : G.Turn}
      +moves = Actions.actions(piece)
      outcome_region(score(context), 1n+lower, P.play_move(visible, V.choose_scored(~D, ~score, context, 1n+lower, visible)),
        select_sound(~D, ~score, context, lower, moves, visible, best_sound(~D, ~score, context, lower, moves, visible, passing)))

# Exact finite value support and score-only closure

def key_branch(+turn: G.Turn, +key: G.Turn, +rest: V.Keys(),
  found: Either<&2, &2, V.AtLeast(1n, V.exact_turn(turn, key)), V.AtLeast(1n, V.indicators(rest, turn))>,
  tail: V.AtLeast(1n, V.indicators(rest, turn)) -> Keys.Member(G.Turn, turn, rest)) ->
  Keys.Member(G.Turn, turn, Con{key, rest}):
  match found:
    case Inl{hit}:
      +same = P.turn_same(turn, key)
      +at_one = Nat.is_le(1n, V.Mark(same))
      Inl{Policy.turn_sound(turn, key, Equal.trans(Bool, same, at_one, True{}, Equal.sym(Bool, at_one, same, indicator(same)), hit))}
    case Inr{later}: Inr{tail(later)}

def key_member(+keys: V.Keys(), +turn: G.Turn, passing: V.AtLeast(1n, V.indicators(keys, turn))) ->
  Keys.Member(G.Turn, turn, keys):
  match keys:
    case Nil{}: A.false_true(passing)
    case Con{+key, +rest}:
      +head = V.exact_turn(turn, key)
      +tail = V.indicators(rest, turn)
      +test = Bool.or(Nat.is_le(1n, head), Nat.is_le(1n, tail))
      +rating = Nat.is_le(1n, Nat.max(head, tail))
      either = Equal.trans(Bool, test, rating, True{}, Equal.sym(Bool, rating, test, max_threshold(1n, head, tail)), passing)
      key_branch(turn, key, rest, or_pick(Nat.is_le(1n, head), Nat.is_le(1n, tail), either),
        good => key_member(rest, turn, good))

def checked_key(~D: Data, ~accept: D -> G.Turn -> Bool, +todo: V.Keys(), +context: D, +turn: G.Turn,
  +checked: {V.check_keys(~D, ~accept, context, todo) == True{} : Bool}, member: Keys.Member(G.Turn, turn, todo)) ->
  {accept(context, turn) == True{} : Bool}:
  match todo:
    case Nil{}: Empty.absurd({accept(context, turn) == True{} : Bool}, member)
    case Con{+key, +rest}:
      match member:
        case Inl{same}:
          %Equal.sym(G.Turn, turn, key, same) : {accept(context, _) == True{} : Bool}
          E.and_left(accept(context, key), V.check_keys(~D, ~accept, context, rest), checked)
        case Inr{later}:
          checked_key(~D, ~accept, rest, context, turn,
            E.and_right(accept(context, key), V.check_keys(~D, ~accept, context, rest), checked), later)

def KeysChecked(keys: V.Keys(), level: Nat) -> Data:
  +support = keys
  Sigma<&2, &2, {level == 1n : Nat}, _ => {V.keys_closed(support, support) == True{} : Bool}>

def keys_invariant(+keys: V.Keys(), +level: Nat, +turn: G.Turn,
  verified: KeysChecked(keys, level), scored: V.AtLeast(level, V.score_keys(keys, turn))) ->
  V.SafeOutcome(V.score_keys(keys), level, P.play_move(turn, V.choose_key(keys, turn))):
  (+same, closed) = verified
  +score = V.score_keys(keys, turn)
  %Equal.sym(Nat, level, 1n, same) : V.SafeOutcome(V.score_keys(keys), _, P.play_move(turn, V.choose_key(keys, turn)))
  score_choice(~V.Keys(), ~V.score_keys, keys, 0n, turn,
    checked_key(~V.Keys(), ~V.key_can_continue, keys, keys, turn, closed, key_member(keys, turn, A.le_left(level, 1n, score, same, scored))))

def append_checked_keys(+left: V.Keys(), +right: V.Keys(), +support: V.Keys(),
  +left_checked: {V.keys_closed(support, left) == True{} : Bool},
  right_checked: {V.keys_closed(support, right) == True{} : Bool}) ->
  {V.keys_closed(support, V.keys_union(left, right)) == True{} : Bool}:
  match left:
    case Nil{}: right_checked
    case Con{+head, +rest}:
      +head_passes = V.key_can_continue(support, head)
      +rest_passes = V.keys_closed(support, rest)
      Policy.and_intro(head_passes, V.keys_closed(support, V.keys_union(rest, right)),
        E.and_left(head_passes, rest_passes, left_checked),
        append_checked_keys(rest, right, support,
          E.and_right(head_passes, rest_passes, left_checked), right_checked))

# Public law bodies

def Laws.value_indicator_exact(bit):
  indicator(bit)

def Laws.value_min_threshold(level, a, b):
  A.min_threshold(level, a, b)

def Laws.value_max_threshold(level, a, b):
  max_threshold(level, a, b)

def Laws.value_next_draw_floor_exact(atlas, level, state):
  (checked => floor_sound(~V.Atlas, ~V.score_atlas, atlas, level, G.pieces(), state, checked),
   ok => floor_complete(~V.Atlas, ~V.score_atlas, atlas, level, G.pieces(), state, ok))

def Laws.value_continuation_exact(atlas, lower, board, remaining, piece):
  +turn = {G.Turn{board, remaining, piece} : G.Turn}
  (checked => best_sound(~V.Atlas, ~V.score_atlas, atlas, lower, Actions.actions(piece), turn, checked),
   ok => best_complete(~V.Atlas, ~V.score_atlas, atlas, lower, Actions.actions(piece), turn, ok))

def Laws.value_atlas_region(atlas, state, checked, member):
  atlas_region(atlas, state, checked, member)

def Laws.value_atlas_step(atlas, turn, checked, scored):
  atlas_step(atlas, turn, checked, scored)

def Laws.value_atlas_all_prefixes(atlas, pieces, checked, start):
  prefix(~V.Atlas, ~V.score_atlas, ~V.choose_atlas, ~AtlasAt, ~atlas_closed,
    atlas, 1n, pieces, G.init(), ({==}, checked), start)

def Laws.value_polynomial_union(a, b):
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def Laws.value_rank_bounds_outside_steps(start, ranks, decreases):
  rank_bound(ranks, start, decreases)

def Laws.value_piece_changes_one_step_survival():
  ({==}, {==})

def Laws.value_score_selects_safe_successor(atlas, lower, board, remaining, piece, passing):
  score_choice(~V.Atlas, ~V.score_atlas, atlas, lower, G.Turn{board, remaining, piece}, passing)

def Laws.value_keys_append_closure(support, left, right, left_checked, right_checked):
  append_checked_keys(left, right, support, left_checked, right_checked)

def Laws.value_keys_verified_new_game(keys, pieces, closed, entry):
  +initial = G.init()
  prefix(~V.Keys(), ~V.score_keys, ~V.choose_key, ~KeysChecked, ~keys_invariant, keys, 1n, pieces, initial, ({==}, closed),
    (Policy.node_valid_sound(initial, {==}), floor_sound(~V.Keys(), ~V.score_keys, keys, 1n, G.pieces(), initial, entry)))

def Laws.value_empty_support_rejects_entry():
  ({==}, {==})
