import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/StrategyTable.bend as T
import ../Tetris/BoundaryFamily.bend as F
import ./Arithmetic.bend as A
import ./BoundaryFamily.bend as Family
import ./FirstLossWords.bend as W

# 1. Read the moves of a finite bag certificate as a single online policy
#
# Each table entry supplies at most one move for the revealed piece. A turn
# absent from the table has a fixed fallback. A winning checked row proves
# that this fallback is never needed during the certified horizon.
def move(found: Maybe<&2,T.Reply>, p: G.Piece) -> P.AtlasMove:
  match found:
    case None{}: P.AtlasMove{G.R0{},0n}
    case Some{reply}: T.select(p,reply)

def choose_turn(table: T.Table, +turn: G.Turn) -> P.AtlasMove:
  move(T.find(table,T.turn_key(turn)),T.turn_piece(turn))

def choose(table: T.Table, turn: G.Turn) -> P.AtlasMove:
  choose_turn(table,turn)

def Wins(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +x: G.State) -> Data:
  {F.wins(~cands,~mem,n,x) == True{} : Bool}

def fields(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +x: G.State) -> Type:
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.O{}))) == True{} : Bool} &
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.I{}))) == True{} : Bool} &
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.S{}))) == True{} : Bool} &
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.Z{}))) == True{} : Bool} &
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.T{}))) == True{} : Bool} &
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.L{}))) == True{} : Bool} &
  {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,G.J{}))) == True{} : Bool}

def split(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +x: G.State,
  win: Wins(~cands,~mem,1n+n,x)) -> fields(~cands,~mem,n,x):
  +go = F.draw_goal(~cands,G.draw(x,G.O{}))
  +gi = F.draw_goal(~cands,G.draw(x,G.I{}))
  +gs = F.draw_goal(~cands,G.draw(x,G.S{}))
  +gz = F.draw_goal(~cands,G.draw(x,G.Z{}))
  +gt = F.draw_goal(~cands,G.draw(x,G.T{}))
  +gl = F.draw_goal(~cands,G.draw(x,G.L{}))
  +gj = F.draw_goal(~cands,G.draw(x,G.J{}))
  +r0 = Family.both_right(P.node_valid(x),unit => F.evaluate(~cands,~mem,n,F.expand(~cands,x)),win)
  +r1 = Family.all_right(~cands,~mem,n,go,F.All{gi,F.All{gs,F.All{gz,F.All{gt,F.All{gl,gj}}}}},r0)
  +r2 = Family.all_right(~cands,~mem,n,gi,F.All{gs,F.All{gz,F.All{gt,F.All{gl,gj}}}},r1)
  +r3 = Family.all_right(~cands,~mem,n,gs,F.All{gz,F.All{gt,F.All{gl,gj}}},r2)
  +r4 = Family.all_right(~cands,~mem,n,gz,F.All{gt,F.All{gl,gj}},r3)
  +r5 = Family.all_right(~cands,~mem,n,gt,F.All{gl,gj},r4)
  +r6 = Family.all_right(~cands,~mem,n,gl,gj,r5)
  (Family.all_left(~cands,~mem,n,go,F.All{gi,F.All{gs,F.All{gz,F.All{gt,F.All{gl,gj}}}}},r0),
   Family.all_left(~cands,~mem,n,gi,F.All{gs,F.All{gz,F.All{gt,F.All{gl,gj}}}},r1),
   Family.all_left(~cands,~mem,n,gs,F.All{gz,F.All{gt,F.All{gl,gj}}},r2),
   Family.all_left(~cands,~mem,n,gz,F.All{gt,F.All{gl,gj}},r3),
   Family.all_left(~cands,~mem,n,gt,F.All{gl,gj},r4),
   Family.all_left(~cands,~mem,n,gl,gj,r5),
   r6)

def at_piece(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +x: G.State, +p: G.Piece,
  parts: fields(~cands,~mem,n,x)) -> {F.evaluate(~cands,~mem,n,F.draw_goal(~cands,G.draw(x,p))) == True{} : Bool}:
  match p:
    case G.O{}:
      (yes,_,_,_,_,_,_) = parts
      yes
    case G.I{}:
      (_,yes,_,_,_,_,_) = parts
      yes
    case G.S{}:
      (_,_,yes,_,_,_,_) = parts
      yes
    case G.Z{}:
      (_,_,_,yes,_,_,_) = parts
      yes
    case G.T{}:
      (_,_,_,_,yes,_,_) = parts
      yes
    case G.L{}:
      (_,_,_,_,_,yes,_) = parts
      yes
    case G.J{}:
      (_,_,_,_,_,_,yes) = parts
      yes

def step_ok(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, out: Maybe<&2,G.Outcome>) -> Data:
  match out:
    case None{}: Unit
    case Some{G.Played{y,lines}}: Wins(~cands,~mem,n,y)
    case _: Empty

def outcome(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +o: G.Outcome,
  good: {F.evaluate(~cands,~mem,n,F.outcome_goal(o)) == True{} : Bool}) -> step_ok(~cands,~mem,n,Some{o}):
  match o:
    case G.Invalid{}: Family.known_false(~cands,~mem,n,good)
    case G.TopOut{}: Family.known_false(~cands,~mem,n,good)
    case G.Played{y,lines}: good

def singleton(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +o: G.Outcome,
  options: Or({F.evaluate(~cands,~mem,n,F.outcome_goal(o)) == True{} : Bool},
              {F.evaluate(~cands,~mem,n,F.Known{False{}}) == True{} : Bool})) -> step_ok(~cands,~mem,n,Some{o}):
  match options:
    case Inl{good}: outcome(~cands,~mem,n,o,good)
    case Inr{bad}: Empty.absurd(step_ok(~cands,~mem,n,Some{o}),Family.known_false(~cands,~mem,n,bad))

def selected(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +t: G.Turn, +p: G.Piece, +found: Maybe<&2,T.Reply>,
  good: {F.evaluate(~cands,~mem,n,F.reply_goal(T.pick(found,p),t)) == True{} : Bool}) ->
  step_ok(~cands,~mem,n,Some{P.play_move(t,move(found,p))}):
  match found:
    case None{}: Empty.absurd(step_ok(~cands,~mem,n,Some{P.play_move(t,move(None{},p))}),Family.known_false(~cands,~mem,n,good))
    case Some{reply}:
      +out = P.play_move(t,T.select(p,reply))
      singleton(~cands,~mem,n,out,Family.any_cases(~cands,~mem,n,F.outcome_goal(out),F.Known{False{}},good))

def revealed(~table: T.Table, ~mem: G.Board -> Bool, +n: Nat, +draw: Maybe<&2,G.Turn>,
  good: {F.evaluate(~T.moves(table),~mem,n,F.draw_goal(~T.moves(table),draw)) == True{} : Bool}) ->
  step_ok(~T.moves(table),~mem,n,V.step(~T.Table,~choose,table,draw)):
  match draw:
    case None{}: Unit{}
    case Some{+t}:
      selected(~T.moves(table),~mem,n,t,T.turn_piece(t),T.find(table,T.turn_key(t)),good)

def alive_now(~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, +n: Nat, +out: Maybe<&2,G.Outcome>,
  good: step_ok(~cands,~mem,n,out)) -> {W.branch(1n,y => 0n,out) == 0n : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Played{y,lines}}: {==}
    case Some{G.Invalid{}}: Empty.absurd({1n == 0n : Nat},good)
    case Some{G.TopOut{}}: Empty.absurd({1n == 0n : Nat},good)

def continue_zero(~table: T.Table, ~mem: G.Board -> Bool, +n: Nat, +i: Nat, +out: Maybe<&2,G.Outcome>,
  good: step_ok(~T.moves(table),~mem,n,out),
  onward: @+y: G.State -> Wins(~T.moves(table),~mem,n,y) -> {W.mass(~T.Table,~choose,table,i,G.pieces(),y) == 0n : Nat}) ->
  {W.branch(0n,y => W.mass(~T.Table,~choose,table,i,G.pieces(),y),out) == 0n : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{+y,lines}}: onward(y,good)

# Guarantees: every winning singleton-reply table has a zero first-loss
# coefficient at each offset strictly below its checked bag depth.
law first_loss_checked_table:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +i: Nat
  for +remain: Nat
  for +x: G.State
  for +pieces: +List<G.Piece>
  for +win: Wins(~T.moves(table),~mem,1n+Nat.add(i,remain),x)
  {W.mass(~T.Table,~choose,table,i,pieces,x) == 0n : Nat}
def first_loss_checked_table(table,mem,i,remain,x,pieces,win):
  match i pieces:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      +out = V.step(~T.Table,~choose,table,G.draw(x,p))
      A.add_equal(W.branch(1n,y => 0n,out),0n,W.mass(~T.Table,~choose,table,0n,rest,x),0n,
        alive_now(~T.moves(table),~mem,remain,out,revealed(~table,~mem,remain,G.draw(x,p),
          at_piece(~T.moves(table),~mem,remain,x,p,split(~T.moves(table),~mem,remain,x,win)))),
        first_loss_checked_table(~table,~mem,0n,remain,x,rest,win))
    case 1n++j Con{+p,+rest}:
      +n = {1n+Nat.add(j,remain) : Nat}
      +out = V.step(~T.Table,~choose,table,G.draw(x,p))
      A.add_equal(W.branch(0n,y => W.mass(~T.Table,~choose,table,j,G.pieces(),y),out),0n,W.mass(~T.Table,~choose,table,1n+j,rest,x),0n,
        continue_zero(~table,~mem,n,j,out,revealed(~table,~mem,n,G.draw(x,p),
          at_piece(~T.moves(table),~mem,n,x,p,split(~T.moves(table),~mem,n,x,win))),
          y => h => first_loss_checked_table(~table,~mem,j,remain,y,G.pieces(),h)),
        first_loss_checked_table(~table,~mem,1n+j,remain,x,rest,win))

# Guarantees: a checked table winning a positive horizon has a zero
# numerator at each smaller offset under that same visible-turn policy.
law first_loss_table_window:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for +last: Nat
  for +x: G.State
  for win: Wins(~T.moves(table),~mem,1n+last,x)
  for +i: Nat
  for within: {Nat.is_lt(i,1n+last) == True{} : Bool}
  {W.mass(~T.Table,~choose,table,i,G.pieces(),x) == 0n : Nat}
def first_loss_table_window(table,mem,last,x,win,i,within):
  +fit = A.sub_partition(last,i,A.lt_succ_le(i,1n+last,within))
  first_loss_checked_table(~table,~mem,i,Nat.sub(last,i),x,G.pieces(),
    %Equal.sym(Nat,Nat.add(i,Nat.sub(last,i)),last,fit) : Wins(~T.moves(table),~mem,1n+_,x)
    win)
