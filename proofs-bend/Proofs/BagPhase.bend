import Base
import ../Tetris/BagPrefixes.bend as Radix
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as State
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./BagCount.bend as Count
import ./FullClear.bend as Clear
import ./MaskHistory.bend as Mask

# 08. Online policies and entry
#
# The number of remaining draws after the reveal is visible in the turn.
# A refill and a fresh seven-piece bag both leave six. The play preserves
# this count whenever it succeeds.

def nonempty_phase(+m: U32, +n: Nat, size: {Cells.column_count(m) == n : Nat}, nonempty: {U32.is_zero(m) == False{} : Bool}) ->
  {A.predecessor(n) == Radix.next_phase(n) : Nat}:
  match n:
    case 0n:
      Empty.absurd({0n == 6n : Nat},A.false_true(Equal.trans(Bool,False{},U32.is_zero(m),True{},
        Equal.sym(Bool,U32.is_zero(m),False{},nonempty),Equal.cong(U32,Bool,U32.is_zero,m,0,Clear.count_zero(m,size)))))
    case 1n+k: {==}

def mask_phase(+m: U32, empty: Bool, aligned: {U32.is_zero(m) == empty : Bool}) ->
  {A.predecessor(Cells.column_count(G.refill(m,empty))) == Radix.next_phase(Cells.column_count(m)) : Nat}:
  match empty:
    case True{}:
      %Equal.sym(U32,m,0,Clear.zero_true(m,aligned)) : {6n == Radix.next_phase(Cells.column_count(_)) : Nat}
      {==}
    case False{}: nonempty_phase(m,Cells.column_count(m),{==},aligned)

def AfterDraw(+k: Nat, drawn: Maybe<&2,G.Turn>) -> Data:
  match drawn:
    case None{}: Unit
    case Some{t}: {Cells.column_count(State.turn_bag(t)) == k : Nat}

def drawn_phase(+k: Nat, +effective: U32, +drawn: Maybe<&2,G.Turn>,
  exact: State.DrawCount(effective,drawn), phase: {A.predecessor(Cells.column_count(effective)) == k : Nat}) -> AfterDraw(k,drawn):
  match drawn:
    case None{}: Unit{}
    case Some{G.Turn{b,+m,p}}:
      Equal.trans(Nat,Cells.column_count(m),A.predecessor(Cells.column_count(effective)),k,
        Equal.cong(Nat,Nat,A.predecessor,1n+Cells.column_count(m),Cells.column_count(effective),exact),phase)

def after_draw(+x: G.State, +p: G.Piece) -> AfterDraw(Radix.next_phase(Cells.column_count(State.state_bag(x))),G.draw(x,p)):
  +m = State.state_bag(x)
  drawn_phase(Radix.next_phase(Cells.column_count(m)),G.refill(m,U32.is_zero(m)),G.draw(x,p),
    Count.draw(x,p),mask_phase(m,U32.is_zero(m),{==}))

def AfterPlay(+k: Nat, out: Maybe<&2,G.Outcome>) -> Data:
  match out:
    case None{}: Unit
    case Some{G.Invalid{}}: Unit
    case Some{G.TopOut{}}: Unit
    case Some{G.Played{y,lines}}: {Cells.column_count(State.state_bag(y)) == k : Nat}

def kept_phase(+k: Nat, +bag: U32, +out: G.Outcome, kept: State.PlayMask(bag,out),
  phase: {Cells.column_count(bag) == k : Nat}) -> AfterPlay(k,Some{out}):
  match out:
    case G.Invalid{}: Unit{}
    case G.TopOut{}: Unit{}
    case G.Played{G.State{board,+m},lines}:
      Equal.trans(Nat,Cells.column_count(m),Cells.column_count(bag),k,Equal.cong(U32,Nat,Cells.column_count,m,bag,kept),phase)

def moved_phase(+k: Nat, +t: G.Turn, move: P.AtlasMove, phase: {Cells.column_count(State.turn_bag(t)) == k : Nat}) ->
  AfterPlay(k,Some{P.play_move(t,move)}):
  match move:
    case P.AtlasMove{+r,+col}: kept_phase(k,State.turn_bag(t),G.play(t,r,col),Mask.play(t,r,col),phase)

def step_phase(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +k: Nat, +drawn: Maybe<&2,G.Turn>, phase: AfterDraw(k,drawn)) ->
  AfterPlay(k,V.step(~D,~choose,ctx,drawn)):
  match drawn:
    case None{}: Unit{}
    case Some{+t}: moved_phase(k,t,choose(ctx,t),phase)
