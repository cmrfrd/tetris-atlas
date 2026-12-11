import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Reflection.bend as R
import ../Tetris/ReflectionPolicy.bend as RPolicy
import ../Tetris/SafetyOrbit.bend as Orbits
import ../Tetris/Equality.bend as Keys
import ../Tetris/Safety.bend as S
import ../LAWS.bend as GameLaws
import ../PROOF.bend as GameProof
import ./SafetySymmetryLaws.bend as Laws
import ./ActionCoverageLaws.bend as Coverage
import ./ActionCoverage.bend as CoverageProof
import ./ReflectionPolicy.bend as RProof
import ./Safety.bend as H
import ./SafetySimulation.bend as Sim
import ./ChoicePrefix.bend as Choice
import ./Equality.bend as Eq
import ./Arithmetic.bend as A
import ./Bag.bend as Bag
import ./ReflectionBag.bend as RBag
import ./ReflectionGame.bend as RGame
import ./Reflection.bend as Geometry
import ./Policy.bend as Policy
import ./Process.bend as Logic

def mirror_move(+board: G.Board, +mask: U32, +piece: G.Piece, move: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(R.turn(G.Turn{board, mask, piece}), move) == G.Played{R.state(next), lines} : G.Outcome}) ->
  Coverage.Success(C.actions(R.piece(piece)), R.turn(G.Turn{board, mask, piece}), R.state(next), lines):
  match move:
    case P.AtlasMove{rotation, column}:
      Coverage.action_coverage_reduce(R.board(board), R.mask(mask), R.piece(piece), rotation, column, R.state(next), lines, played)

def mirror_representative(+board: G.Board, +mask: U32, +piece: G.Piece, +move: P.AtlasMove, +next: G.State, +lines: Nat,
  played: {P.play_move(G.Turn{board, mask, piece}, move) == G.Played{next, lines} : G.Outcome}) ->
  Coverage.Success(C.actions(R.piece(piece)), R.turn(G.Turn{board, mask, piece}), R.state(next), lines):
  +turn = {G.Turn{board, mask, piece} : G.Turn}
  mirror_move(board, mask, piece, RPolicy.move(turn, move), next, lines,
    RProof.reflected_play(turn, move, next, lines, played))

def Laws.safety_reflect_reply(turn, move, next, lines, played):
  match turn:
    case G.Turn{+board, +mask, +piece}:
      mirror_representative(board, mask, piece, move, next, lines, played)

def same_choices(pieces: +List<G.Piece>, +board: G.Board) ->
  {S.choices(pieces, G.State{board, 0}) == S.choices(pieces, G.State{board, 127}) : T.Choice}:
  match pieces:
    case Nil{}: {==}
    case Con{+piece, +rest}:
      %GameLaws.draw_refills(board, piece) :
        {S.draw_tree(G.draw(G.State{board, 0}, piece), S.choices(rest, G.State{board, 0})) ==
         S.draw_tree(_, S.choices(rest, G.State{board, 127})) : T.Choice}
      %same_choices(rest, board) :
        {S.draw_tree(G.draw(G.State{board, 0}, piece), S.choices(rest, G.State{board, 0})) ==
         S.draw_tree(G.draw(G.State{board, 0}, piece), _) : T.Choice}
      {==}

def Laws.safety_refill_equivalent(D, admit, context, board, depth, admitted):
  match depth:
    case 0n: admitted
    case 1n+rest:
      %admitted :
        {S.both(admit(context, G.State{board, 0}),
          unit => S.evaluate(~D, ~admit, rest, S.choices(G.pieces(), G.State{board, 0}), context)) ==
         S.both(_, unit => S.evaluate(~D, ~admit, rest, S.choices(G.pieces(), G.State{board, 127}), context)) : Bool}
      %same_choices(G.pieces(), board) :
        {S.both(admit(context, G.State{board, 0}),
          unit => S.evaluate(~D, ~admit, rest, S.choices(G.pieces(), G.State{board, 0}), context)) ==
         S.both(admit(context, G.State{board, 0}), unit => S.evaluate(~D, ~admit, rest, _, context)) : Bool}
      {==}

type Query<-D: Data> is Data:
  Query{depth: Nat, context: D}

def target(~D: Data, ~admit: D -> G.State -> Bool, query: Query<D>, state: G.State) -> Bool:
  Query{depth, ctx} = query
  S.survives(~D, ~admit, depth, ctx, state)

def outcome_exact(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, outcome: G.Outcome) ->
  {S.evaluate(~D, ~admit, n, T.outcome_choice(outcome), ctx) == T.reaches(~Query<D>, ~target(~D, ~admit), Query{n, ctx}, outcome) : Bool}:
  match outcome:
    case G.Invalid{}: H.known(~D, ~admit, n, False{}, ctx)
    case G.TopOut{}: H.known(~D, ~admit, n, False{}, ctx)
    case G.Played{next, lines}: {==}

def row_exact(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +turn: G.Turn, moves: +List<P.AtlasMove>) ->
  {S.evaluate(~D, ~admit, n, T.reply_choices(moves, turn), ctx) ==
    CoverageProof.any(~Query<D>, ~target(~D, ~admit), Query{n, ctx}, moves, turn) : Bool}:
  match moves:
    case Nil{}: H.known(~D, ~admit, n, False{}, ctx)
    case Con{+move, +rest}:
      +head = T.outcome_choice(P.play_move(turn, move))
      +tail = T.reply_choices(rest, turn)
      +a = S.evaluate(~D, ~admit, n, head, ctx)
      +b = S.evaluate(~D, ~admit, n, tail, ctx)
      +c = T.reaches(~Query<D>, ~target(~D, ~admit), Query{n, ctx}, P.play_move(turn, move))
      +d = CoverageProof.any(~Query<D>, ~target(~D, ~admit), Query{n, ctx}, rest, turn)
      Equal.trans(Bool, S.evaluate(~D, ~admit, n, T.Any{head, tail}, ctx), S.either(a, unit => b), Bool.or(c, d),
        H.eval_any(~D, ~admit, n, head, tail, ctx),
        Equal.trans(Bool, S.either(a, unit => b), Bool.or(a, b), Bool.or(c, d), H.either_exact(a, b),
          Logic.combine(Bool.or, a, b, c, d, outcome_exact(~D, ~admit, n, ctx, P.play_move(turn, move)),
            row_exact(~D, ~admit, n, ctx, turn, rest))))

def row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +turn: G.Turn) -> Bool:
  S.evaluate(~D, ~admit, n, T.reply_choices(C.actions(S.current(turn)), turn), ctx)

def HasRow(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2, G.Turn>) -> Data:
  match draw:
    case None{}: Unit
    case Some{turn}: {row(~D, ~admit, n, ctx, turn) == True{} : Bool}

def read_head(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2, G.Turn>, +tail: T.Choice,
  live: {S.evaluate(~D, ~admit, n, S.draw_tree(draw, tail), ctx) == True{} : Bool}) ->
  HasRow(~D, ~admit, n, ctx, draw):
  match draw:
    case None{}: Unit{}
    case Some{G.Turn{+board, +mask, +piece}}:
      Sim.all_head(~D, ~admit, ctx, n, T.reply_choices(C.actions(piece), G.Turn{board, mask, piece}), tail, live)

def read_tail(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2, G.Turn>, +tail: T.Choice,
  live: {S.evaluate(~D, ~admit, n, S.draw_tree(draw, tail), ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, n, tail, ctx) == True{} : Bool}:
  match draw:
    case None{}: live
    case Some{G.Turn{+board, +mask, +piece}}:
      Sim.all_tail(~D, ~admit, ctx, n, T.reply_choices(C.actions(piece), G.Turn{board, mask, piece}), tail, live)

def at_draw(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +state: G.State, +piece: G.Piece,
  pieces: +List<G.Piece>, member: Keys.Member(G.Piece, piece, pieces),
  live: {S.evaluate(~D, ~admit, n, S.choices(pieces, state), ctx) == True{} : Bool}) ->
  HasRow(~D, ~admit, n, ctx, G.draw(state, piece)):
  match pieces:
    case Nil{}: Empty.absurd(HasRow(~D, ~admit, n, ctx, G.draw(state, piece)), member)
    case Con{+head, +rest}:
      match member:
        case Inl{same}:
          %Equal.sym(G.Piece, piece, head, same) : HasRow(~D, ~admit, n, ctx, G.draw(state, _))
          read_head(~D, ~admit, n, ctx, G.draw(state, head), S.choices(rest, state), live)
        case Inr{later}:
          at_draw(~D, ~admit, n, ctx, state, piece, rest, later,
            read_tail(~D, ~admit, n, ctx, G.draw(state, head), S.choices(rest, state), live))

def write_draw(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2, G.Turn>, +tail: T.Choice,
  head: HasRow(~D, ~admit, n, ctx, draw),
  live: {S.evaluate(~D, ~admit, n, tail, ctx) == True{} : Bool}) ->
  {S.evaluate(~D, ~admit, n, S.draw_tree(draw, tail), ctx) == True{} : Bool}:
  match draw:
    case None{}: live
    case Some{G.Turn{+board, +mask, +piece}}:
      Sim.all_intro(~D, ~admit, ctx, n, T.reply_choices(C.actions(piece), G.Turn{board, mask, piece}), tail, head, live)

def current_reflect(turn: G.Turn) -> {S.current(R.turn(turn)) == R.piece(S.current(turn)) : G.Piece}:
  match turn:
    case G.Turn{board, bag, piece}: {==}

def mirror_member(+turn: G.Turn, +move: P.AtlasMove, member: C.ActionMember(move, C.actions(R.piece(S.current(turn))))) ->
  C.ActionMember(move, C.actions(S.current(R.turn(turn)))):
  %Equal.sym(G.Piece, S.current(R.turn(turn)), R.piece(S.current(turn)), current_reflect(turn)) :
    C.ActionMember(move, C.actions(_))
  member

def mirrored_hit(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +turn: G.Turn, +next: G.State, +lines: Nat,
  mirrored: Coverage.Success(C.actions(R.piece(S.current(turn))), R.turn(turn), R.state(next), lines),
  good: {S.survives(~D, ~admit, n, ctx, R.state(next)) == True{} : Bool}) ->
  {row(~D, ~admit, n, ctx, R.turn(turn)) == True{} : Bool}:
  (+move, evidence) = mirrored
  (member, played) = evidence
  +target_turn = R.turn(turn)
  +moves = C.actions(S.current(target_turn))
  +depth = {Query{n, ctx} : Query<D>}
  +hit = T.reaches(~Query<D>, ~target(~D, ~admit), depth, P.play_move(target_turn, move))
  +truth = Choice.truth_from_equal(hit, S.survives(~D, ~admit, n, ctx, R.state(next)),
    Equal.cong(G.Outcome, Bool, T.reaches(~Query<D>, ~target(~D, ~admit), depth),
      P.play_move(target_turn, move), G.Played{R.state(next), lines}, played), good)
  Choice.truth_from_equal(row(~D, ~admit, n, ctx, target_turn),
    CoverageProof.any(~Query<D>, ~target(~D, ~admit), depth, moves, target_turn),
    row_exact(~D, ~admit, n, ctx, target_turn, moves),
    CoverageProof.use_hit(~Query<D>, ~target(~D, ~admit), depth, moves, target_turn, move, mirror_member(turn, move, member), truth))

def Onward(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D) -> Type:
  @+next: G.State -> {S.survives(~D, ~admit, n, ctx, next) == True{} : Bool} ->
    {S.survives(~D, ~admit, n, ctx, R.state(next)) == True{} : Bool}

def mirror_outcome(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +turn: G.Turn, +move: P.AtlasMove,
  outcome: G.Outcome, exact: {P.play_move(turn, move) == outcome : G.Outcome},
  yes: {T.reaches(~Query<D>, ~target(~D, ~admit), Query{n, ctx}, outcome) == True{} : Bool},
  onward: Onward(~D, ~admit, n, ctx)) ->
  {row(~D, ~admit, n, ctx, R.turn(turn)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}: Empty.absurd({row(~D, ~admit, n, ctx, R.turn(turn)) == True{} : Bool}, A.false_true(yes))
    case G.TopOut{}: Empty.absurd({row(~D, ~admit, n, ctx, R.turn(turn)) == True{} : Bool}, A.false_true(yes))
    case G.Played{+next, +lines}:
      mirrored_hit(~D, ~admit, n, ctx, turn, next, lines,
        Laws.safety_reflect_reply(turn, move, next, lines, exact), onward(next, yes))

def mirror_found(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +turn: G.Turn,
  found: CoverageProof.Hit(~Query<D>, ~target(~D, ~admit), Query{n, ctx}, C.actions(S.current(turn)), turn),
  onward: Onward(~D, ~admit, n, ctx)) ->
  {row(~D, ~admit, n, ctx, R.turn(turn)) == True{} : Bool}:
  (+move, evidence) = found
  (member, yes) = evidence
  mirror_outcome(~D, ~admit, n, ctx, turn, move, P.play_move(turn, move), {==}, yes, onward)

def mirror_row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +turn: G.Turn,
  live: {row(~D, ~admit, n, ctx, turn) == True{} : Bool},
  onward: Onward(~D, ~admit, n, ctx)) ->
  {row(~D, ~admit, n, ctx, R.turn(turn)) == True{} : Bool}:
  +moves = C.actions(S.current(turn))
  +q = {Query{n, ctx} : Query<D>}
  mirror_found(~D, ~admit, n, ctx, turn,
    CoverageProof.find_hit(~Query<D>, ~target(~D, ~admit), q, moves, turn,
      Choice.truth_to_equal(row(~D, ~admit, n, ctx, turn), CoverageProof.any(~Query<D>, ~target(~D, ~admit), q, moves, turn),
        row_exact(~D, ~admit, n, ctx, turn, moves), live)), onward)

def mirror_draw(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2, G.Turn>,
  live: HasRow(~D, ~admit, n, ctx, draw),
  onward: Onward(~D, ~admit, n, ctx)) ->
  HasRow(~D, ~admit, n, ctx, R.drawn(draw)):
  match draw:
    case None{}: Unit{}
    case Some{turn}: mirror_row(~D, ~admit, n, ctx, turn, live, onward)

def back_pieces(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +state: G.State, +piece: G.Piece,
  live: {S.evaluate(~D, ~admit, n, S.choices(G.pieces(), state), ctx) == True{} : Bool},
  onward: Onward(~D, ~admit, n, ctx)) ->
  HasRow(~D, ~admit, n, ctx, G.draw(R.state(state), piece)):
  +source = R.piece(piece)
  +drawing = G.draw(state, source)
  %RBag.piece_involution(piece) : HasRow(~D, ~admit, n, ctx, G.draw(R.state(state), _))
  %RBag.draw(state, source) : HasRow(~D, ~admit, n, ctx, _)
  mirror_draw(~D, ~admit, n, ctx, drawing,
    at_draw(~D, ~admit, n, ctx, state, source, G.pieces(), Bag.piece_member(source), live), onward)

def Rows(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +state: G.State, pieces: +List<G.Piece>) -> Type:
  match pieces:
    case Nil{}: Unit
    case Con{piece, rest}:
      HasRow(~D, ~admit, n, ctx, G.draw(R.state(state), piece)) & Rows(~D, ~admit, n, ctx, state, rest)

# Extract and reassemble the seven legal-reveal obligations by reflected
# labels. The recursive call needs only the single witnessed successor.
def seven(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +state: G.State,
  o: Onward(~D, ~admit, n, ctx),
  i: Onward(~D, ~admit, n, ctx),
  s: Onward(~D, ~admit, n, ctx),
  z: Onward(~D, ~admit, n, ctx),
  t: Onward(~D, ~admit, n, ctx),
  l: Onward(~D, ~admit, n, ctx),
  j: Onward(~D, ~admit, n, ctx),
  +live: {S.evaluate(~D, ~admit, n, S.choices(G.pieces(), state), ctx) == True{} : Bool}) ->
  Rows(~D, ~admit, n, ctx, state, G.pieces()):
  (back_pieces(~D, ~admit, n, ctx, state, G.O{}, live, o),
    (back_pieces(~D, ~admit, n, ctx, state, G.I{}, live, i),
      (back_pieces(~D, ~admit, n, ctx, state, G.S{}, live, s),
        (back_pieces(~D, ~admit, n, ctx, state, G.Z{}, live, z),
          (back_pieces(~D, ~admit, n, ctx, state, G.T{}, live, t),
            (back_pieces(~D, ~admit, n, ctx, state, G.L{}, live, l),
              (back_pieces(~D, ~admit, n, ctx, state, G.J{}, live, j), Unit{})))))))

def mirror_choices(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +state: G.State, pieces: +List<G.Piece>,
  rows: Rows(~D, ~admit, n, ctx, state, pieces)) ->
  {S.evaluate(~D, ~admit, n, S.choices(pieces, R.state(state)), ctx) == True{} : Bool}:
  match pieces:
    case Nil{}: Choice.truth_from_equal(S.evaluate(~D, ~admit, n, T.Known{True{}}, ctx), True{},
      H.known(~D, ~admit, n, True{}, ctx), {==})
    case Con{piece, +rest}:
      (head, tail) = rows
      write_draw(~D, ~admit, n, ctx, G.draw(R.state(state), piece), S.choices(rest, R.state(state)),
        head, mirror_choices(~D, ~admit, n, ctx, state, rest, tail))

def mirror_survival(~D: Data, ~admit: D -> G.State -> Bool, ~symmetric: Laws.Symmetric(~D, ~admit),
  +depth: Nat, +ctx: D, +state: G.State, live: {S.survives(~D, ~admit, depth, ctx, state) == True{} : Bool}) ->
  {S.survives(~D, ~admit, depth, ctx, R.state(state)) == True{} : Bool}:
  match depth:
    case 0n: Choice.truth_to_equal(admit(ctx, state), admit(ctx, R.state(state)), symmetric(ctx, state), live)
    case 1n+n:
      +a = admit(ctx, state)
      +b = S.evaluate(~D, ~admit, n, S.choices(G.pieces(), state), ctx)
      +c = admit(ctx, R.state(state))
      +d = S.evaluate(~D, ~admit, n, S.choices(G.pieces(), R.state(state)), ctx)
      +holds = H.both_to_and(a, b, live)
      H.both_from_and(c, d, Policy.and_intro(c, d,
        Choice.truth_to_equal(a, c, symmetric(ctx, state), Eq.and_left(a, b, holds)),
        mirror_choices(~D, ~admit, n, ctx, state, G.pieces(),
          seven(~D, ~admit, n, ctx, state,
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            +next => yes => mirror_survival(~D, ~admit, ~symmetric, n, ctx, next, yes),
            Eq.and_right(a, b, holds)))))

def Laws.safety_reflection_equivalent(D, admit, symmetric, context, state, depth):
  +left = S.survives(~D, ~admit, depth, context, state)
  +right = S.survives(~D, ~admit, depth, context, R.state(state))
  CoverageProof.bool_equiv(left, right,
    yes => mirror_survival(~D, ~admit, ~symmetric, depth, context, state, yes),
    yes => Choice.truth_to_equal(S.survives(~D, ~admit, depth, context, R.state(R.state(state))), left,
      Equal.cong(G.State, Bool, next => S.survives(~D, ~admit, depth, context, next),
        R.state(R.state(state)), state, RGame.state_involution(state)),
      mirror_survival(~D, ~admit, ~symmetric, depth, context, R.state(state), yes)))


def high_mask(mask: U32) -> {U32.shrn(mask, 7n) == U32.shrn(R.mask(mask), 7n) : U32}:
  match mask:
    case U32{WCon{o, WCon{i, WCon{s, WCon{z, WCon{t, WCon{l, WCon{j, rest}}}}}}}}: {==}

def canonical_symmetric(unit: Unit, +state: G.State) ->
  {P.node_valid(state) == P.node_valid(R.state(state)) : Bool}:
  match state:
    case G.State{+board, +mask}:
      %Geometry.full_rows(board) :
        {P.node_valid(G.State{board, mask}) == Bool.and(U32.is_zero(_),
          Bool.and(Bool.not(G.is_lost(R.board(board))), U32.is_zero(U32.shrn(R.mask(mask), 7n)))) : Bool}
      %Geometry.loss(board) :
        {P.node_valid(G.State{board, mask}) == Bool.and(U32.is_zero(G.full_rows(board)),
          Bool.and(Bool.not(_), U32.is_zero(U32.shrn(R.mask(mask), 7n)))) : Bool}
      %high_mask(mask) :
        {P.node_valid(G.State{board, mask}) == Bool.and(U32.is_zero(G.full_rows(board)),
          Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(_))) : Bool}
      {==}

def orbit_value(~D: Data, ~admit: D -> G.State -> Bool, ~symmetric: Laws.Symmetric(~D, ~admit),
  +ctx: D, +depth: Nat, +candidate: G.State, +retained: G.State, direct: Bool,
  observed: {Keys.state_same(candidate, retained) == direct : Bool},
  covered: {Bool.or(direct, Keys.state_same(R.state(candidate), retained)) == True{} : Bool}) ->
  {S.survives(~D, ~admit, depth, ctx, candidate) == S.survives(~D, ~admit, depth, ctx, retained) : Bool}:
  match direct:
    case True{}:
      Equal.cong(G.State, Bool, after => S.survives(~D, ~admit, depth, ctx, after),
        candidate, retained, Eq.state_sound(candidate, retained, observed))
    case False{}:
      +one = S.survives(~D, ~admit, depth, ctx, candidate)
      +mirror = S.survives(~D, ~admit, depth, ctx, R.state(candidate))
      +kept = S.survives(~D, ~admit, depth, ctx, retained)
      Equal.trans(Bool, one, mirror, kept, Laws.safety_reflection_equivalent(~D, ~admit, ~symmetric, ctx, candidate, depth),
        Equal.cong(G.State, Bool, after => S.survives(~D, ~admit, depth, ctx, after),
          R.state(candidate), retained, Eq.state_sound(R.state(candidate), retained, covered)))

def Laws.safety_orbit_reuse(D, admit, symmetric, context, depth, candidate, retained, same):
  orbit_value(~D, ~admit, ~symmetric, context, depth, candidate, retained, Keys.state_same(candidate, retained), {==}, same)


def SeenValue(~D: Data, ~admit: D -> G.State -> Bool, +context: D, +depth: Nat, +candidate: G.State, +states: +List<G.State>) -> Type:
  Exists(G.State, retained => Keys.Member(G.State, retained, states) &
    {S.survives(~D, ~admit, depth, context, candidate) == S.survives(~D, ~admit, depth, context, retained) : Bool})

def lift_seen(~D: Data, ~admit: D -> G.State -> Bool, +ctx: D, +depth: Nat, +candidate: G.State, +head: G.State,
  +rest: +List<G.State>, found: SeenValue(~D, ~admit, ctx, depth, candidate, rest)) ->
  SeenValue(~D, ~admit, ctx, depth, candidate, Con{head, rest}):
  (retained, evidence) = found
  (member, related) = evidence
  (retained, (Inr{member}, related))

def inspect_seen(~D: Data, ~admit: D -> G.State -> Bool, ~symmetric: Laws.Symmetric(~D, ~admit),
  +ctx: D, +depth: Nat, +candidate: G.State, +head: G.State, +rest: +List<G.State>, bit: Bool,
  observed: {Orbits.same(candidate, head) == bit : Bool},
  live: {Bool.or(bit, Orbits.seen(candidate, rest)) == True{} : Bool},
  later: {Orbits.seen(candidate, rest) == True{} : Bool} -> SeenValue(~D, ~admit, ctx, depth, candidate, rest)) ->
  SeenValue(~D, ~admit, ctx, depth, candidate, Con{head, rest}):
  match bit:
    case False{}: lift_seen(~D, ~admit, ctx, depth, candidate, head, rest, later(live))
    case True{}:
      (head, (Inl{{==}}, Laws.safety_orbit_reuse(~D, ~admit, ~symmetric, ctx, depth, candidate, head, observed)))

def Laws.safety_orbit_seen(D, admit, symmetric, context, depth, candidate, states, hit):
  match states:
    case Nil{}: Empty.absurd(SeenValue(~D, ~admit, context, depth, candidate, []), A.false_true(hit))
    case Con{+head, +rest}:
      inspect_seen(~D, ~admit, ~symmetric, context, depth, candidate, head, rest, Orbits.same(candidate, head), {==}, hit,
        yes => Laws.safety_orbit_seen(~D, ~admit, ~symmetric, context, depth, candidate, rest, yes))
