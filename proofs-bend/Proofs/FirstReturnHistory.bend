# 18. Physical histories behind first-return coefficients
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/State.bend as S
import ../Tetris/History.bend as H
import ../Tetris/Equality.bend as E
import ./Equality.bend as Eq
import ./FirstReturnConvolution.bend as R
import ./Arithmetic.bend as A

def Trace(+x: G.State,+base: G.State,+n: Nat) -> Type:
  Exists(+List<H.PlayRecord>,rs => {H.plays(rs) == n : Nat} & H.GameHistory(rs,x,base))

# Retain the disjunction over the whole frontier. This lets a positive
# aggregate supply one physical history without selecting a parent by hand.
def From(+base: G.State,+n: Nat,xs: +List<G.State>) -> Type:
  match xs:
    case Nil{}: Empty
    case Con{x,rest}: Or(Trace(x,base,n),From(base,n,rest))

def Positive(+n: Nat) -> Data:
  {Nat.is_eq(0n,n) == False{} : Bool}

def Evidence(+base: G.State,n: Nat,+w: R.Wave) -> Type:
  match n:
    case 0n: Positive(R.returned(w))
    case 1n++k: From(base,1n+k,R.pending(w))

def origin(+base: G.State,+y: G.State,+n: Nat,+flag: Bool, eq: {E.state_same(y,base) == flag : Bool},
  +r: Nat,+xs: +List<G.State>, found: Evidence(base,n,R.put(y,flag,R.Wave{r,xs}))) ->
  Or(Trace(y,base,n),Evidence(base,n,R.Wave{r,xs})):
  match n flag:
    case 0n True{}: Inl{([], {==},Eq.state_sound(y,base,eq))}
    case 0n False{}: Inr{found}
    case 1n+k True{}: Inr{found}
    case 1n+k False{}: found

def at_played(+base: G.State,+y: G.State,+n: Nat,+w: R.Wave,found: Evidence(base,n,R.put(y,E.state_same(y,base),w))) ->
  Or(Trace(y,base,n),Evidence(base,n,w)):
  R.Wave{+r,+xs} = w
  origin(base,y,n,E.state_same(y,base),{==},r,xs,found)

def OutcomeTrace(+base: G.State,+n: Nat,out: Maybe<&2,G.Outcome>) -> Type:
  match out:
    case Some{G.Played{y,lines}}: Trace(y,base,n)
    case _: Empty

def at_push(~base: G.State,+n: Nat,+out: Maybe<&2,G.Outcome>,+rest: R.Wave,found: Evidence(base,n,R.push(~base,out,rest))) ->
  Or(OutcomeTrace(base,n,out),Evidence(base,n,rest)):
  match out:
    case None{}: Inr{found}
    case Some{G.Invalid{}}: Inr{found}
    case Some{G.TopOut{}}: Inr{found}
    case Some{G.Played{+y,lines}}: at_played(base,y,n,rest,found)

def add_move(+base: G.State,+n: Nat,+x: G.State,+p: G.Piece,+r: G.Rotation,+col: Nat,+out: G.Outcome,
  step: {S.play_draw(G.draw(x,p),r,col) == out : G.Outcome},found: OutcomeTrace(base,n,Some{out})) ->
  Trace(x,base,1n+n):
  match out:
    case G.Invalid{}: Empty.absurd(Trace(x,base,1n+n),found)
    case G.TopOut{}: Empty.absurd(Trace(x,base,1n+n),found)
    case G.Played{+y,+lines}:
      (+rs,len,path) = found
      (Con{H.PlayRecord{p,r,col,y,lines},rs},Equal.cong(Nat,Nat,h => 1n+h,H.plays(rs),n,len),step,path)

def chosen(+base: G.State,+n: Nat,+x: G.State,+p: G.Piece,+turn: G.Turn,+move: P.AtlasMove,
  seen: {G.draw(x,p) == Some{turn} : Maybe<&2,G.Turn>},found: OutcomeTrace(base,n,Some{P.play_move(turn,move)})) ->
  Trace(x,base,1n+n):
  P.AtlasMove{+r,+col} = move
  add_move(base,n,x,p,r,col,G.play(turn,r,col),
    Equal.cong(Maybe<&2,G.Turn>,G.Outcome,d => S.play_draw(d,r,col),G.draw(x,p),Some{turn},seen),found)

def prepend(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+base: G.State,+ctx: D,+n: Nat,+x: G.State,+p: G.Piece,
  +draw: Maybe<&2,G.Turn>,seen: {G.draw(x,p) == draw : Maybe<&2,G.Turn>},found: OutcomeTrace(base,n,V.step(~D,~choose,ctx,draw))) ->
  Trace(x,base,1n+n):
  match draw:
    case None{}: Empty.absurd(Trace(x,base,1n+n),found)
    case Some{+turn}: chosen(base,n,x,p,turn,choose(ctx,turn),seen,found)

def draw_or_tail(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+x: G.State,+p: G.Piece,
  +tail: R.Wave,+rest: R.Wave,parts: Or(OutcomeTrace(base,n,V.step(~D,~choose,ctx,G.draw(x,p))),Evidence(base,n,tail)),
  more: Evidence(base,n,tail) -> Or(Trace(x,base,1n+n),Evidence(base,n,rest))) ->
  Or(Trace(x,base,1n+n),Evidence(base,n,rest)):
  match parts:
    case Inl{found}: Inl{prepend(~D,~choose,base,ctx,n,x,p,G.draw(x,p),{==},found)}
    case Inr{later}: more(later)

def at_draws(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+x: G.State,
  +ps: +List<G.Piece>,+rest: R.Wave,found: Evidence(base,n,R.draws(~D,~choose,~base,ctx,x,ps,rest))) ->
  Or(Trace(x,base,1n+n),Evidence(base,n,rest)):
  match ps:
    case Nil{}: Inr{found}
    case Con{+p,+more}:
      +tail = R.draws(~D,~choose,~base,ctx,x,more,rest)
      draw_or_tail(~D,~choose,~base,ctx,n,x,p,tail,rest,at_push(~base,n,V.step(~D,~choose,ctx,G.draw(x,p)),tail,found),
        later => at_draws(~D,~choose,~base,ctx,n,x,more,rest,later))

def empty_evidence(+base: G.State,n: Nat,found: Evidence(base,n,R.Wave{0n,[]})) -> Empty:
  match n:
    case 0n: A.false_true(Equal.sym(Bool,True{},False{},found))
    case 1n+k: found

def from_parent(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+x: G.State,+rest: +List<G.State>,
  parts: Or(Trace(x,base,1n+n),Evidence(base,n,R.advance(~D,~choose,~base,ctx,rest))),
  parents: Evidence(base,n,R.advance(~D,~choose,~base,ctx,rest)) -> From(base,1n+n,rest)) ->
  From(base,1n+n,Con{x,rest}):
  match parts:
    case Inl{path}: Inl{path}
    case Inr{later}: Inr{parents(later)}

def at_frontier(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+xs: +List<G.State>,
  found: Evidence(base,n,R.advance(~D,~choose,~base,ctx,xs))) -> From(base,1n+n,xs):
  match xs:
    case Nil{}: empty_evidence(base,n,found)
    case Con{+x,+rest}:
      from_parent(~D,~choose,~base,ctx,n,x,rest,
        at_draws(~D,~choose,~base,ctx,n,x,G.pieces(),R.advance(~D,~choose,~base,ctx,rest),found),
        later => at_frontier(~D,~choose,~base,ctx,n,rest,later))

# Offset zero counts completed first returns on draw one.
def weight(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,k: Nat,xs: +List<G.State>) -> Nat:
  match k:
    case 0n: R.returned(R.advance(~D,~choose,~base,ctx,xs))
    case 1n+n: weight(~D,~choose,~base,ctx,n,R.pending(R.advance(~D,~choose,~base,ctx,xs)))

# Certify a positive return coefficient by replaying successive finite
# frontiers. Each intermediate wave must match exactly, including every
# pending prefix. The terminal wave contributes exactly the claimed count.
def Receipts(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,~layers: Nat -> +List<G.State>,+ctx: D,+r: Nat,n: Nat,+i: Nat) -> Data:
  match n:
    case 0n: {R.advance(~D,~choose,~base,ctx,layers(i)) == R.Wave{r,[]} : R.Wave}
    case 1n++k: Sigma<&2,&2,{R.advance(~D,~choose,~base,ctx,layers(i)) == R.Wave{0n,layers(1n+i)} : R.Wave},_ => Receipts(~D,~choose,~base,~layers,ctx,r,k,1n+i)>

def verified_weight(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,~layers: Nat -> +List<G.State>,+ctx: D,+r: Nat,+n: Nat,+i: Nat,
  receipts: Receipts(~D,~choose,~base,~layers,ctx,r,n,i)) -> {weight(~D,~choose,~base,ctx,n,layers(i)) == r : Nat}:
  match n:
    case 0n: Equal.cong(R.Wave,Nat,R.returned,R.advance(~D,~choose,~base,ctx,layers(i)),R.Wave{r,[]},receipts)
    case 1n++k:
      (step,rest) = receipts
      +wave = R.advance(~D,~choose,~base,ctx,layers(i))
      +expected = {R.Wave{0n,layers(1n+i)} : R.Wave}
      Equal.trans(Nat,weight(~D,~choose,~base,ctx,k,R.pending(wave)),weight(~D,~choose,~base,ctx,k,layers(1n+i)),r,
        Equal.cong(R.Wave,Nat,w => weight(~D,~choose,~base,ctx,k,R.pending(w)),wave,expected,step),
        verified_weight(~D,~choose,~base,~layers,ctx,r,k,1n+i,rest))

def trace_frontier(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+k: Nat,+xs: +List<G.State>,
  positive: Positive(weight(~D,~choose,~base,ctx,k,xs))) -> From(base,1n+k,xs):
  match k:
    case 0n: at_frontier(~D,~choose,~base,ctx,0n,xs,positive)
    case 1n++n:
      +wave = R.advance(~D,~choose,~base,ctx,xs)
      at_frontier(~D,~choose,~base,ctx,1n+n,xs,trace_frontier(~D,~choose,~base,ctx,n,R.pending(wave),positive))

def singleton(+x: G.State,+base: G.State,+n: Nat,found: From(base,n,[x])) -> Trace(x,base,n):
  match found:
    case Inl{history}: history
    case Inr{absurd}: Empty.absurd(Trace(x,base,n),absurd)

# Guarantees: every positive first-return coefficient has an actual
# accepted draw and hard-drop history of exactly the indexed length.
law first_return_physical_history:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +x: G.State
  for +k: Nat
  for positive: Positive(weight(~D,~choose,~base,ctx,k,[x]))
  Trace(x,base,1n+k)
def first_return_physical_history(D,choose,base,ctx,x,k,positive):
  singleton(x,base,1n+k,trace_frontier(~D,~choose,~base,ctx,k,[x],positive))

def slot(k: Nat,weights: +List<Nat>) -> Nat:
  match k weights:
    case _ Nil{}: 0n
    case 0n Con{r,rest}: r
    case 1n+n Con{r,rest}: slot(n,rest)

# Guarantees: the indexed physical return weight is exactly the entry
# in every convolution prefix long enough to include this return length.
law first_return_weight_slot:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +k: Nat
  for +extra: Nat
  for +xs: +List<G.State>
  {slot(k,R.counts(~D,~choose,~base,ctx,Nat.add(k,1n+extra),xs)) == weight(~D,~choose,~base,ctx,k,xs) : Nat}
def first_return_weight_slot(D,choose,base,ctx,k,extra,xs):
  match k:
    case 0n: {==}
    case 1n++n: first_return_weight_slot(~D,~choose,~base,ctx,n,extra,R.pending(R.advance(~D,~choose,~base,ctx,xs)))
