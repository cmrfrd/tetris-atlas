import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/History.bend as H
import ../Tetris/BagRun.bend as B
import ./GameHistory.bend as GameHistory
import ./Arithmetic.bend as A

def finish_if(board: G.Board, +remaining: U32, count: Nat, lost: Bool) -> R.PlayMask(remaining, G.finish_if(board, remaining, count, lost)):
  match lost:
    case True{}: Unit{}
    case False{}: {==}

def finish(+remaining: U32, cleared: G.Board & Nat) -> R.PlayMask(remaining, G.finish(remaining, cleared)):
  match cleared:
    case (+board, count): finish_if(board, remaining, count, G.is_lost(board))

def play_if(board: G.Board, +remaining: U32, shape: G.Shape, column: Nat, valid: Bool) -> R.PlayMask(remaining, G.play_if(board, remaining, shape, column, valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      +placed = G.merge(board, shape, column)
      +mask = G.full_rows(placed)
      finish(remaining, G.clear(4n, mask, placed, 0n, U32.is_zero(mask)))

def play_shape(board: G.Board, +remaining: U32, shape: G.Shape, +column: Nat) -> R.PlayMask(remaining, G.play_shape(board, remaining, shape, column)):
  match shape:
    case G.Shape{a, b, c, d, +width}:
      play_if(board, remaining, G.Shape{a, b, c, d, width}, column, Nat.is_le(column, Nat.sub(10n, width)))

def play(+turn: G.Turn, rotation: G.Rotation, column: Nat) -> R.PlayMask(R.turn_bag(turn), G.play(turn, rotation, column)):
  match turn:
    case G.Turn{board, remaining, current}: play_shape(board, remaining, G.shape(current, rotation), column)

def played_mask(+remaining: U32, +outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next, lines} : G.Outcome}, mask: R.PlayMask(remaining, outcome)) -> {R.state_bag(next) == remaining : U32}:
  match next:
    case G.State{board, bag}:
      %accepted : R.PlayMask(remaining, _)
      mask

def draw_flags(+board: G.Board, +effective: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  allowed: Bool, accepted: {R.play_draw(G.draw_if(board, effective, piece, allowed), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {G.draw_if(G.empty(), effective, piece, allowed) == Some{G.Turn{G.empty(), R.state_bag(next), piece}} : Maybe<&2, G.Turn>}:
  match allowed:
    case False{}:
      Empty.absurd({None{} == Some{G.Turn{G.empty(), R.state_bag(next), piece}} : Maybe<&2, G.Turn>},
        A.false_true(Equal.cong(G.Outcome, Bool, value => GameHistory.played(value), G.Invalid{}, G.Played{next, lines}, accepted)))
    case True{}:
      +remaining = U32.and(effective, U32.not(G.piece_mask(piece)))
      +turn = {G.Turn{board, remaining, piece} : G.Turn}
      Equal.cong(U32, Maybe<&2, G.Turn>, value => Some{G.Turn{G.empty(), value, piece}}, remaining, R.state_bag(next),
        Equal.sym(U32, R.state_bag(next), remaining, played_mask(remaining, G.play(turn, rotation, column), next, lines, accepted, play(turn, rotation, column))))

def draw_step(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  accepted: {R.play_draw(G.draw(start, piece), rotation, column) == G.Played{next, lines} : G.Outcome}) ->
  {G.draw(G.State{G.empty(), R.state_bag(start)}, piece) == Some{G.Turn{G.empty(), R.state_bag(next), piece}} : Maybe<&2, G.Turn>}:
  match start:
    case G.State{+board, +mask}:
      +effective = G.refill(mask, U32.is_zero(mask))
      draw_flags(board, effective, piece, rotation, column, next, lines, G.available(effective, piece), accepted)

def extract(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State, history: H.GameHistory(records, start, end)) ->
  B.Run(B.project(records), R.state_bag(start), R.state_bag(end)):
  match records:
    case Nil{}: Equal.cong(G.State, U32, value => R.state_bag(value), start, end, history)
    case Con{H.PlayRecord{+piece, +rotation, +column, +next, +lines}, +tail}:
      (accepted, rest) = history
      (draw_step(start, piece, rotation, column, next, lines, accepted), extract(tail, next, end, rest))
