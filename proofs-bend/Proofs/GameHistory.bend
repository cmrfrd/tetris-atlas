import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as R
import ../Tetris/History.bend as H
import ./Bag.bend as Bag
import ./Preservation.bend as Preservation
import ./Conservation.bend as Conservation
import ./Arithmetic.bend as A

def played(outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{state, lines}: True{}

def transfer(+board: G.Board, +outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next, lines} : G.Outcome},
  preserved: R.BoardPreserved(outcome), conserved: R.PlayBalance(board, outcome)) ->
  R.BoardValid(R.state_board(next)) &
  {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(board), 4n) : Nat}:
  match next:
    case G.State{next_board, next_remaining}:
      %accepted : R.BoardPreserved(_) & R.PlayBalance(board, _)
      (preserved, conserved)

def DrawBoard(+board: G.Board, drawn: Maybe<&2, G.Turn>) -> Type:
  match drawn:
    case None{}: Unit
    case Some{G.Turn{actual, remaining, piece}}: {actual == board : G.Board}

def draw_board(+board: G.Board, +piece: G.Piece, +drawn: Maybe<&2, G.Turn>, effect: R.DrawEffect(board, piece, drawn)) -> DrawBoard(board, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{G.Turn{actual, remaining, current}}:
      (same, current_same, removed) = effect
      same

def on_draw(+board: G.Board, +drawn: Maybe<&2, G.Turn>, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  valid: R.BoardValid(board), effect: DrawBoard(board, drawn),
  accepted: {R.play_draw(drawn, rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  R.BoardValid(R.state_board(next)) &
  {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(board), 4n) : Nat}:
  match drawn:
    case None{}:
      Empty.absurd(R.BoardValid(R.state_board(next)) & {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(board), 4n) : Nat},
        A.false_true(Equal.cong(G.Outcome, Bool, value => played(value), G.Invalid{}, G.Played{next, lines}, accepted)))
    case Some{G.Turn{+actual, +remaining, +piece}}:
      (+normal, +live) = valid
      +same = {effect : {actual == board : G.Board}}
      +actual_normal = Equal.trans(U32, G.full_rows(actual), G.full_rows(board), 0,
        Equal.cong(G.Board, U32, value => G.full_rows(value), actual, board, same), normal)
      +actual_live = Equal.trans(Bool, G.is_lost(actual), G.is_lost(board), False{},
        Equal.cong(G.Board, Bool, value => G.is_lost(value), actual, board, same), live)
      %same : R.BoardValid(R.state_board(next)) &
        {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(_), 4n) : Nat}
      transfer(actual, G.play(G.Turn{actual, remaining, piece}, rotation, column), next, lines, accepted,
        Preservation.play(G.Turn{actual, remaining, piece}, rotation, column, actual_normal),
        Conservation.play(G.Turn{actual, remaining, piece}, rotation, column, (actual_normal, actual_live)))

def step(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  valid: R.BoardValid(R.state_board(start)),
  accepted: {R.play_draw(G.draw(start, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  R.BoardValid(R.state_board(next)) &
  {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(R.state_board(start)), 4n) : Nat}:
  match start:
    case G.State{+board, +remaining}:
      on_draw(board, G.draw(G.State{board, remaining}, piece), rotation, column, next, lines, valid,
        draw_board(board, piece, G.draw(G.State{board, remaining}, piece), Bag.draw_effect(board, remaining, piece)), accepted)

def mul_add(+a: Nat, +b: Nat, +c: Nat) -> {Nat.mul(Nat.add(a, b), c) == Nat.add(Nat.mul(a, c), Nat.mul(b, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Nat, Nat.add(c, Nat.mul(Nat.add(p, b), c)), Nat.add(c, Nat.add(Nat.mul(p, c), Nat.mul(b, c))),
        Nat.add(Nat.add(c, Nat.mul(p, c)), Nat.mul(b, c)),
        Equal.cong(Nat, Nat, value => Nat.add(c, value), Nat.mul(Nat.add(p, b), c), Nat.add(Nat.mul(p, c), Nat.mul(b, c)), mul_add(p, b, c)),
        Equal.sym(Nat, Nat.add(Nat.add(c, Nat.mul(p, c)), Nat.mul(b, c)), Nat.add(c, Nat.add(Nat.mul(p, c), Nat.mul(b, c))), A.add_assoc(c, Nat.mul(p, c), Nat.mul(b, c))))

def rotate(+a: Nat, +b: Nat, +c: Nat) -> {Nat.add(a, Nat.add(b, c)) == Nat.add(Nat.add(a, c), b) : Nat}:
  Equal.trans(Nat, Nat.add(a, Nat.add(b, c)), Nat.add(a, Nat.add(c, b)), Nat.add(Nat.add(a, c), b),
    Equal.cong(Nat, Nat, value => Nat.add(a, value), Nat.add(b, c), Nat.add(c, b), A.add_comm(b, c)),
    Equal.sym(Nat, Nat.add(Nat.add(a, c), b), Nat.add(a, Nat.add(c, b)), A.add_assoc(a, c, b)))

def accumulate(+before: Nat, +next: Nat, +end: Nat, +lines: Nat, +later: Nat, +pieces: Nat,
  step: {Nat.add(next, Nat.mul(lines, 10n)) == Nat.add(before, 4n) : Nat},
  child: {Nat.add(end, Nat.mul(later, 10n)) == Nat.add(next, Nat.mul(pieces, 4n)) : Nat}) ->
  {Nat.add(end, Nat.mul(Nat.add(lines, later), 10n)) == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}:
  %Equal.sym(Nat, Nat.mul(Nat.add(lines, later), 10n), Nat.add(Nat.mul(lines, 10n), Nat.mul(later, 10n)), mul_add(lines, later, 10n)) :
    {Nat.add(end, _) == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}
  %Equal.sym(Nat, Nat.add(end, Nat.add(Nat.mul(lines, 10n), Nat.mul(later, 10n))), Nat.add(Nat.add(end, Nat.mul(later, 10n)), Nat.mul(lines, 10n)), rotate(end, Nat.mul(lines, 10n), Nat.mul(later, 10n))) :
    {_ == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}
  %Equal.sym(Nat, Nat.add(end, Nat.mul(later, 10n)), Nat.add(next, Nat.mul(pieces, 4n)), child) :
    {Nat.add(_, Nat.mul(lines, 10n)) == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(next, Nat.mul(pieces, 4n)), Nat.mul(lines, 10n)), Nat.add(next, Nat.add(Nat.mul(pieces, 4n), Nat.mul(lines, 10n))), A.add_assoc(next, Nat.mul(pieces, 4n), Nat.mul(lines, 10n))) :
    {_ == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}
  %Equal.sym(Nat, Nat.add(next, Nat.add(Nat.mul(pieces, 4n), Nat.mul(lines, 10n))), Nat.add(Nat.add(next, Nat.mul(lines, 10n)), Nat.mul(pieces, 4n)), rotate(next, Nat.mul(pieces, 4n), Nat.mul(lines, 10n))) :
    {_ == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}
  %Equal.sym(Nat, Nat.add(next, Nat.mul(lines, 10n)), Nat.add(before, 4n), step) :
    {Nat.add(_, Nat.mul(pieces, 4n)) == Nat.add(before, Nat.mul(1n+pieces, 4n)) : Nat}
  A.add_assoc(before, 4n, Nat.mul(pieces, 4n))

def combine(+tail: +List<H.PlayRecord>, +start: G.State, +next: G.State, +end: G.State, +lines: Nat,
  first: {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(R.state_board(start)), 4n) : Nat}, child: R.BoardValid(R.state_board(end)) &
    {Nat.add(C.total(R.state_board(end)), Nat.mul(H.cleared(tail), 10n)) ==
      Nat.add(C.total(R.state_board(next)), Nat.mul(H.plays(tail), 4n)) : Nat}) -> R.BoardValid(R.state_board(end)) &
  {Nat.add(C.total(R.state_board(end)), Nat.mul(Nat.add(lines, H.cleared(tail)), 10n)) ==
    Nat.add(C.total(R.state_board(start)), Nat.mul(1n+H.plays(tail), 4n)) : Nat}:
  match child:
    case (end_valid, later):
      (end_valid, accumulate(C.total(R.state_board(start)), C.total(R.state_board(next)), C.total(R.state_board(end)), lines, H.cleared(tail), H.plays(tail), first, later))

def continue(+tail: +List<H.PlayRecord>, +start: G.State, +next: G.State, +end: G.State, +lines: Nat,
  first_result: R.BoardValid(R.state_board(next)) & {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(R.state_board(start)), 4n) : Nat},
  recurse: R.BoardValid(R.state_board(next)) -> (R.BoardValid(R.state_board(end)) &
    {Nat.add(C.total(R.state_board(end)), Nat.mul(H.cleared(tail), 10n)) ==
      Nat.add(C.total(R.state_board(next)), Nat.mul(H.plays(tail), 4n)) : Nat})) -> R.BoardValid(R.state_board(end)) &
  {Nat.add(C.total(R.state_board(end)), Nat.mul(Nat.add(lines, H.cleared(tail)), 10n)) ==
    Nat.add(C.total(R.state_board(start)), Nat.mul(1n+H.plays(tail), 4n)) : Nat}:
  match first_result:
    case (next_valid, first): combine(tail, start, next, end, lines, first, recurse(next_valid))

def result(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  initial: R.BoardValid(R.state_board(start)), history: H.GameHistory(records, start, end)) ->
  R.BoardValid(R.state_board(end)) &
  {Nat.add(C.total(R.state_board(end)), Nat.mul(H.cleared(records), 10n)) ==
    Nat.add(C.total(R.state_board(start)), Nat.mul(H.plays(records), 4n)) : Nat}:
  match records:
    case Nil{}:
      %history : R.BoardValid(R.state_board(_)) &
        {Nat.add(C.total(R.state_board(_)), 0n) == Nat.add(C.total(R.state_board(start)), 0n) : Nat}
      (initial, {==})
    case Con{H.PlayRecord{+piece, +rotation, +column, +next, +lines}, +tail}:
      (accepted, rest) = history
      continue(tail, start, next, end, lines, step(start, piece, rotation, column, next, lines, initial, accepted),
        next_valid => result(tail, next, end, next_valid, rest))
