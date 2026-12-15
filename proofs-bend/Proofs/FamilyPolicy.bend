import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as S
import ../Tetris/Cells.bend as C
import ../Tetris/BagPrefixes.bend as Bag
import ../Tetris/Policy.bend as P
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/Value.bend as V
import ../Tetris/Invariant.bend as Inv
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/Mirror.bend as M
import ./MirrorLayers.bend as Mirror
import ./FamilyReturn.bend as Return
import ./FamilyRepresentative.bend as Reps
import ./Arithmetic.bend as A
import ./Equality.bend as Eq
import ./FamilyEntry.bend as Entry
import ./FirstLossSafety.bend as Safety
import ./FirstLossWords.bend as Words
import ./BagPhase.bend as Phase
import ./BoundaryFamily.bend as Family
import ./FirstLossTable.bend as Table

# 08. Online policies and entry
#
# Each visible turn already contains the bag after the draw. The number
# of pieces left fixes how far the chosen move must be able to continue.
# Search candidates in a fixed order. Two winning records may disagree
# at the same turn, but the first move meeting this test is unambiguous.

def good(~mem: G.Board -> Bool, +n: Nat, turn: G.Turn, move: P.AtlasMove) -> Bool:
  F.evaluate(~F.every_move, ~mem, n, F.outcome_goal(P.play_move(turn, move)))

def first(~mem: G.Board -> Bool, +n: Nat, +turn: G.Turn, moves: +List<P.AtlasMove>) -> P.AtlasMove:
  match moves:
    case Nil{}: P.AtlasMove{G.R0{}, 10n}
    case Con{+move, rest}:
      P.choose_if(move, unit => first(~mem, n, turn, rest), good(~mem, n, turn, move))

def choose(~mem: G.Board -> Bool) -> Unit -> G.Turn -> P.AtlasMove:
  unit => +turn => first(~mem, C.column_count(S.turn_bag(turn)), turn, F.every_move(turn))

def select(~mem: G.Board -> Bool, +n: Nat, +turn: G.Turn, +move: P.AtlasMove, +rest: +List<P.AtlasMove>,
  flag: Bool, read: {good(~mem, n, turn, move) == flag : Bool},
  options: Or({flag == True{} : Bool}, {F.evaluate(~F.every_move, ~mem, n, F.reply_goal(rest, turn)) == True{} : Bool}),
  later: {F.evaluate(~F.every_move, ~mem, n, F.reply_goal(rest, turn)) == True{} : Bool} ->
    {good(~mem, n, turn, first(~mem, n, turn, rest)) == True{} : Bool}) ->
  {good(~mem, n, turn, P.choose_if(move, u => first(~mem, n, turn, rest), flag)) == True{} : Bool}:
  match flag:
    case True{}: read
    case False{}:
      match options:
        case Inl{bad}:
          Empty.absurd({good(~mem, n, turn, first(~mem, n, turn, rest)) == True{} : Bool}, A.false_true(bad))
        case Inr{tail}: later(tail)

def first_good(~mem: G.Board -> Bool, +n: Nat, +turn: G.Turn, +moves: +List<P.AtlasMove>,
  win: {F.evaluate(~F.every_move, ~mem, n, F.reply_goal(moves, turn)) == True{} : Bool}) ->
  {good(~mem, n, turn, first(~mem, n, turn, moves)) == True{} : Bool}:
  match moves:
    case Nil{}:
      Empty.absurd({good(~mem, n, turn, first(~mem, n, turn, [])) == True{} : Bool},
        Family.known_false(~F.every_move, ~mem, n, win))
    case Con{+move, +rest}:
      select(~mem, n, turn, move, rest, good(~mem, n, turn, move), {==},
        Family.any_cases(~F.every_move, ~mem, n, F.outcome_goal(P.play_move(turn, move)), F.reply_goal(rest, turn), win),
        tail => first_good(~mem, n, turn, rest, tail))

# Width is the number of draws left after the next reveal. The exhausted
# mask refills before drawing, so at both kinds of fresh start it is six.
def width(state: G.State) -> Nat:
  Bag.next_phase(C.column_count(S.state_bag(state)))

def Ready(~mem: G.Board -> Bool, +state: G.State) -> Data:
  Table.Wins(~F.every_move, ~mem, 1n+width(state), state)

def reveal(~mem: G.Board -> Bool, +n: Nat, +drawn: Maybe<&2, G.Turn>, phase: Phase.AfterDraw(n, drawn),
  win: {F.evaluate(~F.every_move, ~mem, n, F.draw_goal(~F.every_move, drawn)) == True{} : Bool}) ->
  Table.step_ok(~F.every_move, ~mem, n, V.step(~Unit, ~choose(~mem), Unit{}, drawn)):
  match drawn:
    case None{}: Unit{}
    case Some{+turn}:
      %Equal.sym(Nat, C.column_count(S.turn_bag(turn)), n, phase) :
        Table.step_ok(~F.every_move, ~mem, n, Some{P.play_move(turn, first(~mem, _, turn, F.every_move(turn)))})
      Table.outcome(~F.every_move, ~mem, n, P.play_move(turn, first(~mem, n, turn, F.every_move(turn))),
        first_good(~mem, n, turn, F.every_move(turn), win))

# Guarantees: the same visible-turn rule always makes a winning move on a certified suffix.
# Why it matters: neither the starting record nor the order of earlier pieces is needed to play.
law family_policy_step:
  for ~mem: G.Board -> Bool
  for +state: G.State
  for +piece: G.Piece
  for ready: Ready(~mem, state)
  Table.step_ok(~F.every_move, ~mem, width(state), V.step(~Unit, ~choose(~mem), Unit{}, G.draw(state, piece)))
def family_policy_step(mem, state, piece, ready):
  reveal(~mem, width(state), G.draw(state, piece), Phase.after_draw(state, piece),
    Table.at_piece(~F.every_move, ~mem, width(state), state, piece,
      Table.split(~F.every_move, ~mem, width(state), state, ready)))

# Rewrite the depth while the state is abstract. Reducing a closed
# equality between two wins here would execute a seven-ply search.
def ready_at(~mem: G.Board -> Bool, +state: G.State, +n: Nat,
  depth: {n == width(state) : Nat}, win: {F.wins(~F.every_move, ~mem, 1n+n, state) == True{} : Bool}) -> Ready(~mem, state):
  %depth : {F.wins(~F.every_move, ~mem, 1n+_, state) == True{} : Bool}
  win

# A loss along a finite word must cross a bag boundary where the next
# seven-draw win is false. All shorter suffixes stay ready by construction.
def Lost(~mem: G.Board -> Bool, +word: +List<G.Piece>, +x: G.State) -> Data:
  {V.run(~Unit, ~choose(~mem), Unit{}, word)(x) == False{} : Bool}

def TraceTail(~mem: G.Board -> Bool, +word: +List<G.Piece>) -> Type:
  @+x: G.State -> Ready(~mem, x) -> Lost(~mem, word, x) -> Return.FailedReturn(~mem)

def boundary(~mem: G.Board -> Bool, +word: +List<G.Piece>, +board: G.Board,
  member: {mem(board) == True{} : Bool}, bit: Bool,
  result: {F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}) == bit : Bool},
  lost: Lost(~mem, word, G.State{board, 0}), later: TraceTail(~mem, word)) -> Return.FailedReturn(~mem):
  match bit:
    case False{}: (board, member, result)
    case True{}: later(G.State{board, 0}, result, lost)

def landing(~mem: G.Board -> Bool, +word: +List<G.Piece>, +board: G.Board, +mask: U32,
  win: {F.landing(~mem, G.State{board, mask}) == True{} : Bool},
  lost: Lost(~mem, word, G.State{board, mask}), later: TraceTail(~mem, word)) -> Return.FailedReturn(~mem):
  +settled = Eq.and_right(P.node_valid(G.State{board, mask}), F.settled(~mem, G.State{board, mask}), win)
  +zero = Eq.and_left(U32.is_zero(mask), mem(board), settled)
  +member = Eq.and_right(U32.is_zero(mask), mem(board), settled)
  boundary(~mem, word, board, member, F.wins(~F.every_move, ~mem, 7n, G.State{board, 0}), {==},
    %Eq.column_sound(mask, 0, zero) : Lost(~mem, word, G.State{board, _})
    lost, later)

def played(~mem: G.Board -> Bool, +word: +List<G.Piece>, +n: Nat, +next: G.State,
  count: {C.column_count(S.state_bag(next)) == n : Nat}, win: Table.Wins(~F.every_move, ~mem, n, next),
  lost: Lost(~mem, word, next), later: TraceTail(~mem, word)) -> Return.FailedReturn(~mem):
  match n:
    case 0n:
      G.State{+board, +mask} = next
      landing(~mem, word, board, mask, win, lost, later)
    case 1n++rest:
      later(next,
        %Equal.sym(Nat, C.column_count(S.state_bag(next)), 1n+rest, count) :
          Table.Wins(~F.every_move, ~mem, 1n+Bag.next_phase(_), next)
        win, lost)

def follow(~mem: G.Board -> Bool, +word: +List<G.Piece>, +n: Nat, +out: Maybe<&2, G.Outcome>,
  step: Table.step_ok(~F.every_move, ~mem, n, out), phase: Phase.AfterPlay(n, out),
  lost: {P.resume(V.run(~Unit, ~choose(~mem), Unit{}, word), out) == False{} : Bool},
  later: TraceTail(~mem, word)) -> Return.FailedReturn(~mem):
  match out:
    case None{}: Empty.absurd(Return.FailedReturn(~mem), A.false_true(Equal.sym(Bool, True{}, False{}, lost)))
    case Some{G.Invalid{}}: Empty.absurd(Return.FailedReturn(~mem), step)
    case Some{G.TopOut{}}: Empty.absurd(Return.FailedReturn(~mem), step)
    case Some{G.Played{+next, lines}}: played(~mem, word, n, next, phase, step, lost, later)

def trace(~mem: G.Board -> Bool, word: +List<G.Piece>, +x: G.State, ready: Ready(~mem, x),
  lost: Lost(~mem, word, x)) -> Return.FailedReturn(~mem):
  match word:
    case Nil{}: Empty.absurd(Return.FailedReturn(~mem), A.false_true(Equal.sym(Bool, True{}, False{}, lost)))
    case Con{+p, +tail}:
      follow(~mem, tail, width(x), V.step(~Unit, ~choose(~mem), Unit{}, G.draw(x, p)),
        family_policy_step(~mem, x, p, ready),
        Phase.step_phase(~Unit, ~choose(~mem), Unit{}, width(x), G.draw(x, p), Phase.after_draw(x, p)),
        lost, +y => won => failure => trace(~mem, tail, y, won, failure))

# Unpack the failing word before specializing the runner to the empty board.
def failed_word(~mem: G.Board -> Bool, +state: G.State, ready: Ready(~mem, state),
  counter: Safety.Counterexample(~Unit, ~choose(~mem), Unit{}, state)) -> Return.FailedReturn(~mem):
  (+word, lost) = counter
  trace(~mem, word, state, ready, lost)

# Guarantees: a nonzero first-loss count from a winning opening identifies an admitted board that cannot renew.
# Why it matters: the word that breaks a fixed policy supplies a counterexample to the whole family.
law first_loss_failed_return:
  for ~mem: G.Board -> Bool
  for entry: {F.wins(~F.every_move, ~mem, 7n, G.init()) == True{} : Bool}
  for +offset: Nat
  for nonzero: {Nat.is_eq(0n, Words.mass(~Unit, ~choose(~mem), Unit{}, offset, G.pieces(), G.init())) == False{} : Bool}
  Return.FailedReturn(~mem)
def first_loss_failed_return(mem, entry, offset, nonzero):
  failed_word(~mem, G.init(), ready_at(~mem, G.init(), 6n, {==}, entry),
    Safety.witness(~Unit, ~choose(~mem), Unit{}, offset, G.pieces(), G.init(), nonzero))

# Guarantees: the same premise that suffices for infinite play gives a fixed selector with zero first losses.
# Why it matters: every coefficient uses one concrete rule of the visible turn and the family predicate.
law representatives_zero:
  for ~rep: G.Board -> Bool
  for entry: {F.wins(~F.every_move, ~Reps.family(~rep), 7n, G.init()) == True{} : Bool}
  for refute: Reps.FailedRepresentative(~rep) -> Empty
  for +offset: Nat
  {Words.mass(~Unit, ~choose(~Reps.family(~rep)), Unit{}, offset, G.pieces(), G.init()) == 0n : Nat}
def representatives_zero(rep, entry, refute, offset):
  Safety.forced_zero(Words.mass(~Unit, ~choose(~Reps.family(~rep)), Unit{}, offset, G.pieces(), G.init()),
    nonzero => refute(Reps.failed_representative(~rep,
      first_loss_failed_return(~Reps.family(~rep), entry, offset, nonzero))))

# The same selector can be used on both sides of a reflected family.
def Closed(~layers: +List<Boards.BoardSet>) -> Data:
  {F.closed(~F.every_move, ~(b => ML.either_side(layers, b)), ML.all_boards(layers)) == True{} : Bool}

def renew_layers(~layers: +List<Boards.BoardSet>) ->
  Closed(~layers) -> Inv.Step(~F.every_move, ~(b => ML.either_side(layers, b))):
  closed => +b => found =>
    Entry.closed_member_wins(~F.every_move, ~(v => ML.either_side(layers, v)), ML.all_boards(layers), b, closed,
      Mirror.side_member(layers, b,
        Family.either_cases(L.any_has(layers, b), u => L.any_has(layers, M.board(b)), found)))

# Guarantees: one fixed selector for both orientations has zero first-loss count at every offset.
# Why it matters: the selector needs only the boundary predicate and current turn, even on a shared suffix.
law mirrored_policy_zero:
  for ~layers: +List<Boards.BoardSet>
  for +closed: Closed(~layers)
  for start: {ML.either_side(layers, G.empty()) == True{} : Bool}
  for +offset: Nat
  {Words.mass(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, offset, G.pieces(), G.init()) == 0n : Nat}
def mirrored_policy_zero(layers, closed, start, offset):
  entry = Entry.entry_from_boundary(~F.every_move, ~(b => ML.either_side(layers, b)),
    renew_layers(~layers)(closed)(G.empty(), start))
  Safety.forced_zero(Words.mass(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, offset, G.pieces(), G.init()),
    nonzero => Return.reject(~(b => ML.either_side(layers, b)), renew_layers(~layers)(closed),
      first_loss_failed_return(~(b => ML.either_side(layers, b)), entry, offset, nonzero)))
