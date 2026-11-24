import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as C
import ../Tetris/History.bend as H
import ./BagValid.bend as BagValid
import ./GameHistory.bend as GameHistory
import ./Arithmetic.bend as A

def transfer(+outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next, lines} : G.Outcome}, valid: R.PlayBagValid(outcome)) -> R.BagValid(R.state_bag(next)):
  match next:
    case G.State{board, mask}:
      %accepted : R.PlayBagValid(_)
      valid

def on_draw(+drawn: Maybe<&2, G.Turn>, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  valid: R.DrawBagValid(drawn), accepted: {R.play_draw(drawn, rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  R.BagValid(R.state_bag(next)):
  match drawn:
    case None{}:
      Empty.absurd(R.BagValid(R.state_bag(next)), A.false_true(Equal.cong(G.Outcome, Bool, value => GameHistory.played(value), G.Invalid{}, G.Played{next, lines}, accepted)))
    case Some{G.Turn{+board, +mask, +piece}}:
      transfer(G.play(G.Turn{board, mask, piece}, rotation, column), next, lines, accepted, BagValid.play(G.Turn{board, mask, piece}, rotation, column, valid))

def bag_step(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  valid: R.BagValid(R.state_bag(start)),
  accepted: {R.play_draw(G.draw(start, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) -> R.BagValid(R.state_bag(next)):
  on_draw(G.draw(start, piece), rotation, column, next, lines, BagValid.draw(start, piece, valid), accepted)

def join(+next: G.State, +lines: Nat, +before: G.Board,
  board: R.BoardValid(R.state_board(next)) & {Nat.add(C.total(R.state_board(next)), Nat.mul(lines, 10n)) == Nat.add(C.total(before), 4n) : Nat},
  bag: R.BagValid(R.state_bag(next))) -> R.StateValid(next):
  match next:
    case G.State{next_board, next_bag}:
      match board:
        case (valid, balance): (valid, bag)

def step(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  valid: R.StateValid(start),
  +accepted: {R.play_draw(G.draw(start, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) -> R.StateValid(next):
  match start:
    case G.State{+board, +mask}:
      (board_valid, bag_valid) = valid
      join(next, lines, board, GameHistory.step(G.State{board, mask}, piece, rotation, column, next, lines, board_valid, accepted),
        bag_step(G.State{board, mask}, piece, rotation, column, next, lines, bag_valid, accepted))

def preserve(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State, initial: R.StateValid(start), history: H.GameHistory(records, start, end)) -> R.StateValid(end):
  match records:
    case Nil{}:
      %history : R.StateValid(_)
      initial
    case Con{H.PlayRecord{+piece, +rotation, +column, +next, +lines}, +tail}:
      (accepted, rest) = history
      preserve(tail, next, end, step(start, piece, rotation, column, next, lines, initial, accepted), rest)
