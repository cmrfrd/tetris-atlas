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

# A final move establishes both membership and an exhausted bag. Switch
# back to seven draws at exactly this point. A shorter suffix continues
# using the number of bits proved by the draw and play rules.
def restart(~mem: G.Board -> Bool, +board: G.Board, +m: U32, again: Inv.Step(~F.every_move, ~mem),
  landing: {F.landing(~mem, G.State{board, m}) == True{} : Bool}) ->
  Ready(~mem, G.State{board, m}):
  +settled = Eq.and_right(P.node_valid(G.State{board, m}), F.settled(~mem, G.State{board, m}), landing)
  +zero = Eq.and_left(U32.is_zero(m), mem(board), settled)
  %Equal.sym(U32, m, 0, Eq.column_sound(m, 0, zero)) : Ready(~mem, G.State{board, _})
  again(board, Eq.and_right(U32.is_zero(m), mem(board), settled))

def continue_play(~mem: G.Board -> Bool, +n: Nat, +next: G.State, again: Inv.Step(~F.every_move, ~mem),
  count: {C.column_count(S.state_bag(next)) == n : Nat}, win: Table.Wins(~F.every_move, ~mem, n, next)) ->
  Ready(~mem, next):
  match n:
    case 0n:
      G.State{+board, +m} = next
      restart(~mem, board, m, again, win)
    case 1n++rest:
      %Equal.sym(Nat, C.column_count(S.state_bag(next)), 1n+rest, count) :
        Table.Wins(~F.every_move, ~mem, 1n+Bag.next_phase(_), next)
      win

def resume(~mem: G.Board -> Bool, +n: Nat, +pieces: +List<G.Piece>, +out: Maybe<&2, G.Outcome>,
  step: Table.step_ok(~F.every_move, ~mem, n, out), phase: Phase.AfterPlay(n, out), again: Inv.Step(~F.every_move, ~mem),
  run: @+y: G.State -> Ready(~mem, y) -> {V.run(~Unit, ~choose(~mem), Unit{}, pieces)(y) == True{} : Bool}) ->
  {P.resume(V.run(~Unit, ~choose(~mem), Unit{}, pieces), out) == True{} : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool}, step)
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool}, step)
    case Some{G.Played{+next, lines}}: run(next, continue_play(~mem, n, next, again, phase, step))

# The same selector can be used on both sides of a reflected family.
def Closed(~layers: +List<Boards.BoardSet>) -> Data:
  {F.closed(~F.every_move, ~(b => ML.either_side(layers, b)), ML.all_boards(layers)) == True{} : Bool}

def renew_layers(~layers: +List<Boards.BoardSet>) ->
  Closed(~layers) -> Inv.Step(~F.every_move, ~(b => ML.either_side(layers, b))):
  closed => +b => found =>
    Entry.closed_member_wins(~F.every_move, ~(v => ML.either_side(layers, v)), ML.all_boards(layers), b, closed,
      Mirror.side_member(layers, b,
        Family.either_cases(L.any_has(layers, b), u => L.any_has(layers, M.board(b)), found)))

# Rewrite the depth while the state is abstract. Reducing a closed
# equality between two wins here would execute a seven-ply search.
def ready_at(~mem: G.Board -> Bool, +state: G.State, +n: Nat,
  depth: {n == width(state) : Nat}, win: {F.wins(~F.every_move, ~mem, 1n+n, state) == True{} : Bool}) -> Ready(~mem, state):
  %depth : {F.wins(~F.every_move, ~mem, 1n+_, state) == True{} : Bool}
  win

def run(~layers: +List<Boards.BoardSet>, +closed: Closed(~layers),
  pieces: +List<G.Piece>, +state: G.State, ready: Ready(~(b => ML.either_side(layers, b)), state)) ->
  {V.run(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, pieces)(state) == True{} : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{+p, +tail}:
      resume(~(b => ML.either_side(layers, b)), width(state), tail,
        V.step(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, G.draw(state, p)),
        family_policy_step(~(b => ML.either_side(layers, b)), state, p, ready),
        Phase.step_phase(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, width(state),
          G.draw(state, p), Phase.after_draw(state, p)),
        renew_layers(~layers)(closed), +y => won => run(~layers, closed, tail, y, won))

# Guarantees: one fixed selector for both orientations has zero first-loss count at every offset.
# Why it matters: the selector needs only the boundary predicate and current turn, even on a shared suffix.
law mirrored_policy_zero:
  for ~layers: +List<Boards.BoardSet>
  for +closed: Closed(~layers)
  for start: {ML.either_side(layers, G.empty()) == True{} : Bool}
  for +offset: Nat
  {Words.mass(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, offset, G.pieces(), G.init()) == 0n : Nat}
def mirrored_policy_zero(layers, closed, start, offset):
  +ready = ready_at(~(b => ML.either_side(layers, b)), G.init(), 6n, {==},
    Entry.entry_from_boundary(~F.every_move, ~(b => ML.either_side(layers, b)), renew_layers(~layers)(closed)(G.empty(), start)))
  Safety.first_loss_kernel_zero(~Unit, ~choose(~(b => ML.either_side(layers, b))), Unit{}, offset, G.init(),
    +pieces => run(~layers, closed, pieces, G.init(), ready))
