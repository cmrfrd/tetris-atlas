import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Process.bend as T
import ../Tetris/Predecessor.bend as C
import ../Tetris/Value.bend as V
import ./Arithmetic.bend as A
import ./Bag.bend as Bag
import ./Equality.bend as Eq
import ./ChoicePrefix.bend as Choice
import ./FirstLossWords.bend as W
import ./FirstLossViability.bend as H
import ./FirstLossCutoff.bend as Cut

# Choose the first placement winning the largest achievable horizon up to
# cap. The cap is fixed once. The policy sees no turn counter or future
# pieces, and makes one identical decision on repeated visible turns.
def possible(+d: Nat,+t: G.Turn) -> Bool:
  T.evaluate(d,T.reply_choices(C.candidates(),t))

def best(cap: Nat,+t: G.Turn) -> P.AtlasMove:
  match cap:
    case 0n: H.choose(0n,t)
    case 1n++k: P.choose_if(H.choose(1n+k,t),u => best(k,t),possible(1n+k,t))

def choose(cap: Nat,t: G.Turn) -> P.AtlasMove:
  best(cap,t)

def lower(+d: Nat,+cap: Nat,+t: G.Turn,+move: P.AtlasMove,
  le: {Nat.is_le(d,cap) == True{} : Bool}, yes: {H.good(cap,t,move) == True{} : Bool}) ->
  {H.good(d,t,move) == True{} : Bool}:
  Choice.evaluation_prefix(d,cap,T.outcome_choice(P.play_move(t,move)),le,yes)

def too_low(+d: Nat,+cap: Nat,+t: G.Turn, bounded: {Nat.is_le(d,1n+cap) == True{} : Bool},
  refused: {possible(1n+cap,t) == False{} : Bool}, yes: {possible(d,t) == True{} : Bool},
  le: A.RowCut(cap,d)) -> {Nat.is_le(d,cap) == True{} : Bool}:
  match le:
    case Inr{small}: small
    case Inl{lt}:
      +same = A.le_antisymm(d,1n+cap,bounded,A.lt_succ_le(cap,d,lt))
      Empty.absurd({Nat.is_le(d,cap) == True{} : Bool},A.false_true(Equal.trans(Bool,False{},possible(1n+cap,t),True{},
        Equal.sym(Bool,possible(1n+cap,t),False{},refused),%same : {possible(_,t) == True{} : Bool}
        yes)))

def best_step(+cap: Nat,+d: Nat,+t: G.Turn,+flag: Bool, observed: {possible(1n+cap,t) == flag : Bool},
  +bounded: {Nat.is_le(d,1n+cap) == True{} : Bool}, +yes: {possible(d,t) == True{} : Bool},
  ih: {Nat.is_le(d,cap) == True{} : Bool} -> {H.good(d,t,best(cap,t)) == True{} : Bool}) ->
  {H.good(d,t,P.choose_if(H.choose(1n+cap,t),u => best(cap,t),flag)) == True{} : Bool}:
  match flag:
    case True{}: lower(d,1n+cap,t,H.choose(1n+cap,t),bounded,H.first_good(1n+cap,t,C.candidates(),observed))
    case False{}: ih(too_low(d,cap,t,bounded,observed,yes,A.cut(cap,d)))

def best_good(+cap: Nat,+d: Nat,+t: G.Turn,+bound: {Nat.is_le(d,cap) == True{} : Bool},+yes: {possible(d,t) == True{} : Bool}) ->
  {H.good(d,t,best(cap,t)) == True{} : Bool}:
  match cap d:
    case 0n 0n: H.first_good(0n,t,C.candidates(),yes)
    case 0n 1n+k: Empty.absurd({H.good(1n+k,t,best(0n,t)) == True{} : Bool},A.false_true(bound))
    case 1n++k +j: best_step(k,j,t,possible(1n+k,t),{==},bound,yes,small => best_good(k,j,t,small,yes))

def revealed(+cap: Nat,+d: Nat,+draw: Maybe<&2,G.Turn>,bound: {Nat.is_le(d,cap) == True{} : Bool}, yes: H.Revealed(d,draw)) ->
  H.Ready(d,V.step(~Nat,~choose,cap,draw)):
  match draw:
    case None{}: Unit{}
    case Some{+t}: H.outcome(d,P.play_move(t,best(cap,t)),best_good(cap,d,t,bound,yes))

def step(+cap: Nat,+d: Nat,+x: G.State,+p: G.Piece,
  bound: {Nat.is_le(d,cap) == True{} : Bool}, win: {T.survives(1n+d,x) == True{} : Bool}) ->
  H.Ready(d,V.step(~Nat,~choose,cap,G.draw(x,p))):
  revealed(cap,d,G.draw(x,p),bound,H.at_draw(d,G.pieces(),x,p,Bag.piece_member(p),
    Eq.and_right(P.node_valid(x),T.evaluate(d,T.draw_choices(G.pieces(),x)),win)))

def last(+out: Maybe<&2,G.Outcome>, yes: H.Ready(0n,out)) -> {W.branch(1n,y => 0n,out) == 0n : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({1n == 0n : Nat},yes)
    case Some{G.TopOut{}}: Empty.absurd({1n == 0n : Nat},yes)
    case Some{G.Played{y,lines}}: {==}

def onward(+cap: Nat,+i: Nat,+out: Maybe<&2,G.Outcome>, yes: H.Ready(1n+i,out),
  ih: @+y: G.State -> {T.survives(1n+i,y) == True{} : Bool} -> Cut.Zero(~Nat,~choose,cap,y,i)) ->
  {W.branch(0n,y => W.mass(~Nat,~choose,cap,i,G.pieces(),y),out) == 0n : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: Empty.absurd({0n == 0n : Nat},yes)
    case Some{G.TopOut{}}: Empty.absurd({0n == 0n : Nat},yes)
    case Some{G.Played{+y,lines}}: ih(y,yes)

def counts(+cap: Nat,+i: Nat,+ps: +List<G.Piece>,+x: G.State,
  +bound: {Nat.is_le(i,cap) == True{} : Bool}, +win: {T.survives(1n+i,x) == True{} : Bool}) ->
  {W.mass(~Nat,~choose,cap,i,ps,x) == 0n : Nat}:
  match i ps:
    case _ Nil{}: {==}
    case 0n Con{+p,+rest}:
      +out = V.step(~Nat,~choose,cap,G.draw(x,p))
      A.add_equal(W.branch(1n,y => 0n,out),0n,W.mass(~Nat,~choose,cap,0n,rest,x),0n,
        last(out,step(cap,0n,x,p,bound,win)),counts(cap,0n,rest,x,bound,win))
    case 1n++j Con{+p,+rest}:
      +out = V.step(~Nat,~choose,cap,G.draw(x,p))
      A.add_equal(W.branch(0n,y => W.mass(~Nat,~choose,cap,j,G.pieces(),y),out),0n,W.mass(~Nat,~choose,cap,1n+j,rest,x),0n,
        onward(cap,j,out,step(cap,1n+j,x,p,bound,win),
          +y => good => counts(cap,j,G.pieces(),y,A.le_trans(j,1n+j,cap,A.le_step(j,j,A.le_refl(j)),bound),good)),
        counts(cap,1n+j,rest,x,bound,win))

# Guarantees: the same stationary online policy realizes the whole finite
# zero window on every state winning through cap+1 actual reveals. Its
# selection rule and fixed cap are universal over the input words.
law first_loss_horizon_policy_window:
  for +cap: Nat
  for +x: G.State
  for +win: {T.survives(1n+cap,x) == True{} : Bool}
  for +i: Nat
  for bound: {Nat.is_lt(i,1n+cap) == True{} : Bool}
  Cut.Zero(~Nat,~choose,cap,x,i)
def first_loss_horizon_policy_window(cap,x,win,i,bound):
  +le = A.lt_succ_le(i,1n+cap,bound)
  counts(cap,i,G.pieces(),x,le,Choice.evaluation_prefix(1n+i,1n+cap,T.Follow{x},le,win))
