# One exact Bellman step between Boolean horizon scores and Process.survives.
#
# Exact question: does one capped value-iteration update preserve the
# draw-before-placement quantifiers of Process.survives, and if so under
# which explicit hypotheses?
#
# Scope: a single update of an arbitrary previous-layer turn score at a
# positive cap. `horizonTurn` keeps exactly the turns with one successful
# placement whose every legal next draw still passes the previous layer.
# The pre-draw region is `V.region(score(context), level, state)`: admission
# plus the threshold on every legal next draw, with complete board,
# remaining bag and current piece kept at every stage. Draws are universal,
# placements existential, and the placement sees the drawn piece.
#
# The full and reduced reply catalogs agree by action_coverage_replies.
# The bridge retains only the per-move equations that identify the input
# score's continuation with the reference depth.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Value.bend as V
import ../Tetris/Process.bend as T
import ../Tetris/Equality.bend as Keys
import ./Value.bend as VProof
import ./Policy.bend as Policy
import ./Equality.bend as E
import ./Arithmetic.bend as A
import ./ActionCoverage.bend as CatalogProof
import ./ActionCoverageLaws.bend as Catalog
import ./Choice.bend as ChoiceProof

# One Boolean horizon update: the capped continuation of any previous layer.
def horizonTurn(~A: Data, ~score: A -> G.Turn -> Nat, context: A, lower: Nat, turn: G.Turn) -> Nat:
  V.continuation(~A, ~score, context, 1n+lower, turn)

def actsOf(turn: G.Turn) -> +List<P.AtlasMove>:
  match turn:
    case G.Turn{board, remaining, piece}: C.actions(piece)

# The Bellman step is exact: passing the updated threshold is holding a
# preserving move over the drawn piece's representative actions, and back.

def bellman_sound(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +turn: G.Turn,
  checked: V.AtLeast(1n+lower, horizonTurn(~A, ~score, context, lower, turn))) ->
  V.HasPreservingMove(score(context), 1n+lower, actsOf(turn), turn):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      VProof.best_sound(~A, ~score, context, lower, C.actions(piece), G.Turn{board, remaining, piece}, checked)

def bellman_complete(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +turn: G.Turn,
  ok: V.HasPreservingMove(score(context), 1n+lower, actsOf(turn), turn)) ->
  V.AtLeast(1n+lower, horizonTurn(~A, ~score, context, lower, turn)):
  match turn:
    case G.Turn{+board, +remaining, +piece}:
      VProof.best_complete(~A, ~score, context, lower, C.actions(piece), G.Turn{board, remaining, piece}, ok)

# The updated pre-draw region answers every legal draw.

def region_draw(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat,
  +pieces: +List<G.Piece>, +state: G.State, +piece: G.Piece,
  member: Keys.Member(G.Piece, piece, pieces),
  ok: V.FloorOK(horizonTurn(~A, ~score, context, lower), 1n+lower, pieces, state)) ->
  V.DrawOK(horizonTurn(~A, ~score, context, lower), 1n+lower, G.draw(state, piece)):
  VProof.floor_draw(horizonTurn(~A, ~score, context, lower), 1n+lower, pieces, state, piece, member, ok)

# Admission implies a valid node, so the region can meet `survives`.

def u32zero_true(x: U32, eq: {x == 0 : U32}) -> {U32.is_zero(x) == True{} : Bool}:
  %Equal.cong(U32, Bool, U32.is_zero, x, 0, eq) : {U32.is_zero(x) == _ : Bool}
  {==}

def notFalse_true(b: Bool, eq: {b == False{} : Bool}) -> {Bool.not(b) == True{} : Bool}:
  %Equal.cong(Bool, Bool, Bool.not, b, False{}, eq) : {Bool.not(b) == _ : Bool}
  {==}

def admitted_valid(+state: G.State, admitted: P.Admitted(state)) ->
  {P.node_valid(state) == True{} : Bool}:
  match state:
    case G.State{+board, +remaining}:
      (clean, bag) = admitted
      (rows, lost) = clean
      +inner = Policy.and_intro(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(remaining, 7n)),
        notFalse_true(G.is_lost(board), lost), u32zero_true(U32.shrn(remaining, 7n), bag))
      Policy.and_intro(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(G.is_lost(board)), U32.is_zero(U32.shrn(remaining, 7n))),
        u32zero_true(G.full_rows(board), rows), inner)

# Finite bridge obligations, mirroring the recursion skeleton so each is
# consumed linearly: one rating equation per representative move, one
# reply-equivalence equation per drawn turn, one bundle per draw, one per
# draw list.

def MoveAgree(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +n: Nat,
  moves: +List<P.AtlasMove>, +turn: G.Turn) -> Data:
  match moves:
    case Nil{}: Unit
    case Con{move, rest}:
      Sigma<&2, &2, {Nat.is_le(1n+lower, V.rating(~A, ~score, context, 1n+lower, P.play_move(turn, move))) == T.evaluate(n, T.outcome_choice(P.play_move(turn, move))) : Bool},
        _ => MoveAgree(~A, ~score, context, lower, n, rest, turn)>

def DrawAgree(~A: Data, ~score: A -> G.Turn -> Nat, context: A, lower: Nat, n: Nat, drawn: Maybe<&2, G.Turn>) -> Data:
  match drawn:
    case None{}: Unit
    case Some{+turn}: MoveAgree(~A, ~score, context, lower, n, actsOf(turn), turn)

def PiecesAgree(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +n: Nat,
  pieces: +List<G.Piece>, +state: G.State) -> Data:
  match pieces:
    case Nil{}: Unit
    case Con{piece, rest}:
      Sigma<&2, &2, DrawAgree(~A, ~score, context, lower, n, G.draw(state, piece)),
        _ => PiecesAgree(~A, ~score, context, lower, n, rest, state)>

# Conditional bridge to the process layer. Each witness from the Bellman
# step travels through the per-move equations and the checked action catalog
# equivalence into `survives`.

def eval_known(+n: Nat, +value: Bool) -> {T.evaluate(n, T.Known{value}) == value : Bool}:
  match n:
    case 0n: {==}
    case 1n+rest: {==}

def eval_any(+n: Nat, +left: T.Choice, +right: T.Choice) ->
  {T.evaluate(n, T.Any{left, right}) == Bool.or(T.evaluate(n, left), T.evaluate(n, right)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+rest: {==}

def eval_all(+n: Nat, +left: T.Choice, +right: T.Choice) ->
  {T.evaluate(n, T.All{left, right}) == Bool.and(T.evaluate(n, left), T.evaluate(n, right)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+rest: {==}

def orL(+a: Bool, b: Bool, yes: {a == True{} : Bool}) -> {Bool.or(a, b) == True{} : Bool}:
  match a:
    case False{}: Empty.absurd({Bool.or(False{}, b) == True{} : Bool}, A.false_true(yes))
    case True{}: {==}

def orR(a: Bool, +b: Bool, yes: {b == True{} : Bool}) -> {Bool.or(a, b) == True{} : Bool}:
  match a:
    case False{}: yes
    case True{}: {==}

def reply_true(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +n: Nat,
  +moves: +List<P.AtlasMove>, +turn: G.Turn,
  ok: V.HasPreservingMove(score(context), 1n+lower, moves, turn),
  agree: MoveAgree(~A, ~score, context, lower, n, moves, turn)) ->
  {T.evaluate(n, T.reply_choices(moves, turn)) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({T.evaluate(n, T.reply_choices([], turn)) == True{} : Bool}, ok)
    case Con{+move, +rest}:
      match ok:
        case Inl{first}:
          (eq, tail) = agree
          +outcome = P.play_move(turn, move)
          +test = Nat.is_le(1n+lower, V.rating(~A, ~score, context, 1n+lower, outcome))
          +ev = T.evaluate(n, T.outcome_choice(outcome))
          +live = Equal.trans(Bool, ev, test, True{}, Equal.sym(Bool, test, ev, eq), VProof.rating_complete(~A, ~score, context, lower, outcome, first))
          +orLive = orL(ev, T.evaluate(n, T.reply_choices(rest, turn)), live)
          Equal.trans(Bool, T.evaluate(n, T.Any{T.outcome_choice(outcome), T.reply_choices(rest, turn)}),
            Bool.or(ev, T.evaluate(n, T.reply_choices(rest, turn))), True{},
            eval_any(n, T.outcome_choice(outcome), T.reply_choices(rest, turn)), orLive)
        case Inr{later}:
          (eq, tail) = agree
          +orLive = orR(T.evaluate(n, T.outcome_choice(P.play_move(turn, move))), T.evaluate(n, T.reply_choices(rest, turn)),
            reply_true(~A, ~score, context, lower, n, rest, turn, later, tail))
          Equal.trans(Bool, T.evaluate(n, T.Any{T.outcome_choice(P.play_move(turn, move)), T.reply_choices(rest, turn)}),
            Bool.or(T.evaluate(n, T.outcome_choice(P.play_move(turn, move))), T.evaluate(n, T.reply_choices(rest, turn))), True{},
            eval_any(n, T.outcome_choice(P.play_move(turn, move)), T.reply_choices(rest, turn)), orLive)

def same_replies(+n: Nat, +board: G.Board, +mask: U32, +piece: G.Piece) ->
  {T.evaluate(n, T.reply_choices(C.candidates(), G.Turn{board, mask, piece})) ==
    T.evaluate(n, T.reply_choices(C.actions(piece), G.Turn{board, mask, piece})) : Bool}:
  +turn = {G.Turn{board, mask, piece} : G.Turn}
  +a = T.evaluate(n, T.reply_choices(C.candidates(), turn))
  +b = T.some_reply(T.replies(~Nat, ~T.survives, C.candidates(), n, turn))
  +c = T.some_reply(T.replies(~Nat, ~T.survives, C.actions(piece), n, turn))
  +d = T.evaluate(n, T.reply_choices(C.actions(piece), turn))
  Equal.trans(Bool, a, b, d, ChoiceProof.replies_exact(n, C.candidates(), turn),
    Equal.trans(Bool, b, c, d, Catalog.action_coverage_replies(~Nat, ~T.survives, n, board, mask, piece),
      Equal.sym(Bool, d, c, ChoiceProof.replies_exact(n, C.actions(piece), turn))))

def draw_true(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +n: Nat,
  +drawn: Maybe<&2, G.Turn>, +tail: T.Choice,
  +tailLive: {T.evaluate(n, tail) == True{} : Bool},
  wit: V.DrawOK(horizonTurn(~A, ~score, context, lower), 1n+lower, drawn),
  agree: DrawAgree(~A, ~score, context, lower, n, drawn)) ->
  {T.evaluate(n, T.draw_choice(drawn, tail)) == True{} : Bool}:
  match drawn agree:
    case None{} Unit{}: tailLive
    case Some{+turn} turnAgree:
      match turn:
        case G.Turn{+board, +remaining, +piece}:
          +visible = {G.Turn{board, remaining, piece} : G.Turn}
          +ok = bellman_sound(~A, ~score, context, lower, visible, wit)
          +acts = reply_true(~A, ~score, context, lower, n, C.actions(piece), visible, ok, turnAgree)
          +cand = Equal.trans(Bool, T.evaluate(n, T.reply_choices(C.candidates(), visible)),
            T.evaluate(n, T.reply_choices(C.actions(piece), visible)), True{}, same_replies(n, board, remaining, piece), acts)
          +andLive = Policy.and_intro(T.evaluate(n, T.reply_choices(C.candidates(), visible)), T.evaluate(n, tail), cand, tailLive)
          Equal.trans(Bool, T.evaluate(n, T.All{T.reply_choices(C.candidates(), visible), tail}),
            Bool.and(T.evaluate(n, T.reply_choices(C.candidates(), visible)), T.evaluate(n, tail)), True{},
            eval_all(n, T.reply_choices(C.candidates(), visible), tail), andLive)

def choices_true(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +n: Nat,
  +pieces: +List<G.Piece>, +state: G.State,
  ok: V.FloorOK(horizonTurn(~A, ~score, context, lower), 1n+lower, pieces, state),
  agree: PiecesAgree(~A, ~score, context, lower, n, pieces, state)) ->
  {T.evaluate(n, T.draw_choices(pieces, state)) == True{} : Bool}:
  match pieces:
    case Nil{}: Equal.trans(Bool, T.evaluate(n, T.Known{True{}}), True{}, True{}, eval_known(n, True{}), {==})
    case Con{+piece, +rest}:
      (first, later) = ok
      (headAgree, tailAgree) = agree
      draw_true(~A, ~score, context, lower, n, G.draw(state, piece), T.draw_choices(rest, state),
        choices_true(~A, ~score, context, lower, n, rest, state, later, tailAgree), first, headAgree)

def horizon_bridge(~A: Data, ~score: A -> G.Turn -> Nat, +context: A, +lower: Nat, +n: Nat, +state: G.State,
  start: V.region(horizonTurn(~A, ~score, context, lower), 1n+lower, state),
  agree: PiecesAgree(~A, ~score, context, lower, n, G.pieces(), state)) ->
  {T.survives(1n+n, state) == True{} : Bool}:
  (admitted, all) = start
  Policy.and_intro(P.node_valid(state), T.evaluate(n, T.draw_choices(G.pieces(), state)),
    admitted_valid(state, admitted), choices_true(~A, ~score, context, lower, n, G.pieces(), state, all, agree))
