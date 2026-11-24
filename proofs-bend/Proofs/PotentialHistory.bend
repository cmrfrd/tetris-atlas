import Base
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as C
import ../Tetris/History.bend as H
import ../Tetris/Solid.bend as Solid
import ../Tetris/Potential.bend as V
import ./Potential.bend as Potential
import ./PotentialStep.bend as Step
import ./PotentialCount.bend as Count
import ./GameHistory.bend as GameHistory
import ./Bag.bend as Bag
import ./Arithmetic.bend as A

def transfer(+before: G.Board, +outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next,lines} : G.Outcome}, bound: V.PlayBound(before,outcome)) ->
  {Nat.is_le(V.value(before),Nat.add(V.value(R.state_board(next)),4n)) == True{} : Bool}:
  match next:
    case G.State{board,remaining}:
      %accepted : V.PlayBound(before,_)
      bound

def on_draw(+board: G.Board, +drawn: Maybe<&2,G.Turn>, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(board) == False{} : Bool}, effect: GameHistory.DrawBoard(board,drawn),
  accepted: {R.play_draw(drawn,rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {Nat.is_le(V.value(board),Nat.add(V.value(R.state_board(next)),4n)) == True{} : Bool}:
  match drawn:
    case None{}:
      Empty.absurd({Nat.is_le(V.value(board),Nat.add(V.value(R.state_board(next)),4n)) == True{} : Bool},
        A.false_true(Equal.cong(G.Outcome,Bool,value => GameHistory.played(value),G.Invalid{},G.Played{next,lines},accepted)))
    case Some{G.Turn{+actual,+remaining,+piece}}:
      +same = {effect : {actual == board : G.Board}}
      +actual_live = Equal.trans(Bool,G.is_lost(actual),G.is_lost(board),False{},
        Equal.cong(G.Board,Bool,value => G.is_lost(value),actual,board,same),live)
      %same : {Nat.is_le(V.value(_),Nat.add(V.value(R.state_board(next)),4n)) == True{} : Bool}
      transfer(actual,G.play(G.Turn{actual,remaining,piece},rotation,column),next,lines,accepted,
        Step.play_live(G.Turn{actual,remaining,piece},rotation,column,actual_live))

def step_live(+start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  live: {G.is_lost(R.state_board(start)) == False{} : Bool},
  accepted: {R.play_draw(G.draw(start,piece),rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {Nat.is_le(V.value(R.state_board(start)),Nat.add(V.value(R.state_board(next)),4n)) == True{} : Bool}:
  match start:
    case G.State{+board,+remaining}:
      on_draw(board,G.draw(G.State{board,remaining},piece),rotation,column,next,lines,live,
        GameHistory.draw_board(board,piece,G.draw(G.State{board,remaining},piece),Bag.draw_effect(board,remaining,piece)),accepted)

def next_valid(+next: G.State, +lines: Nat, +before: G.Board,
  evidence: R.BoardValid(R.state_board(next)) &
    {Nat.add(C.total(R.state_board(next)),Nat.mul(lines,10n)) == Nat.add(C.total(before),4n) : Nat}) ->
  R.BoardValid(R.state_board(next)):
  match evidence:
    case (valid,balance): valid

def four_after(+finish: Nat, +later: Nat) ->
  {Nat.add(Nat.add(finish,later),4n) == Nat.add(finish,Nat.add(4n,later)) : Nat}:
  Equal.trans(Nat,Nat.add(Nat.add(finish,later),4n),Nat.add(finish,Nat.add(later,4n)),Nat.add(finish,Nat.add(4n,later)),
    A.add_assoc(finish,later,4n),
    Equal.cong(Nat,Nat,value => Nat.add(finish,value),Nat.add(later,4n),Nat.add(4n,later),A.add_comm(later,4n)))

def continue(+before: Nat, +next: Nat, +end: Nat, +pieces: Nat,
  first: {Nat.is_le(before,Nat.add(next,4n)) == True{} : Bool},
  rest: {Nat.is_le(next,Nat.add(end,Nat.mul(pieces,4n))) == True{} : Bool}) ->
  {Nat.is_le(before,Nat.add(end,Nat.mul(1n+pieces,4n))) == True{} : Bool}:
  %four_after(end,Nat.mul(pieces,4n)) : {Nat.is_le(before,_) == True{} : Bool}
  A.le_trans(before,Nat.add(next,4n),Nat.add(Nat.add(end,Nat.mul(pieces,4n)),4n),first,
    Count.add_right(next,Nat.add(end,Nat.mul(pieces,4n)),4n,rest))

def bounded(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  valid: R.BoardValid(R.state_board(start)), history: H.GameHistory(records,start,end)) ->
  {Nat.is_le(V.value(R.state_board(start)),Nat.add(V.value(R.state_board(end)),Nat.mul(H.plays(records),4n))) == True{} : Bool}:
  match records:
    case Nil{}:
      %history : {Nat.is_le(V.value(R.state_board(start)),Nat.add(V.value(R.state_board(_)),0n)) == True{} : Bool}
      %Equal.sym(Nat,Nat.add(V.value(R.state_board(start)),0n),V.value(R.state_board(start)),A.add_zero(V.value(R.state_board(start)))) :
        {Nat.is_le(V.value(R.state_board(start)),_) == True{} : Bool}
      A.le_refl(V.value(R.state_board(start)))
    case Con{H.PlayRecord{+piece,+rotation,+column,+next,+lines},+tail}:
      (+normal,+live) = valid
      (+accepted,rest) = history
      continue(V.value(R.state_board(start)),V.value(R.state_board(next)),V.value(R.state_board(end)),H.plays(tail),
        step_live(start,piece,rotation,column,next,lines,live,accepted),
        bounded(tail,next,end,
          next_valid(next,lines,R.state_board(start),GameHistory.step(start,piece,rotation,column,next,lines,(normal,live),accepted)),rest))

def solid_bound(+records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  valid: R.BoardValid(R.state_board(start)), history: H.GameHistory(records,start,end),
  solid: {Solid.columns(R.state_board(end)) == True{} : Bool}) ->
  {Nat.is_le(V.value(R.state_board(start)),Nat.mul(H.plays(records),4n)) == True{} : Bool}:
  %Potential.solid_zero(R.state_board(end),solid) :
    {Nat.is_le(V.value(R.state_board(start)),Nat.add(_,Nat.mul(H.plays(records),4n))) == True{} : Bool}
  bounded(records,start,end,valid,history)
