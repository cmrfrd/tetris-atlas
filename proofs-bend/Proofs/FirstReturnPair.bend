# 18. Delayed renewal at two complete states
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ./Arithmetic.bend as A
import ./FirstLossWords.bend as W
import ./FirstReturnConvolution.bend as R
import ./FirstReturnPeriodic.bend as Periodic

# R.advance already removes hits on a. Check b on the remaining children
# without taking another draw. If a == b every hit goes to a.
def second(~b: G.State,ys: +List<G.State>) -> R.Wave:
  match ys:
    case Nil{}: R.Wave{0n,[]}
    case Con{+y,rest}: R.put(y,E.state_same(y,b),second(~b,rest))

def put_value(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~b: G.State,+ctx: D,+n: Nat,+y: G.State,+w: R.Wave) ->
  {Periodic.value(~D,~choose,~b,ctx,n,R.put(y,E.state_same(y,b),w)) ==
    Nat.add(W.mass(~D,~choose,ctx,n,G.pieces(),y),Periodic.value(~D,~choose,~b,ctx,n,w)) : Nat}:
  R.Wave{+r,+xs} = w
  R.put_sum(~D,~(c => k => x => hit => W.mass(~D,~choose,c,k,G.pieces(),x)),~b,ctx,n,y,E.state_same(y,b),{==},r,xs)

def second_value(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~b: G.State,+ctx: D,+n: Nat,+ys: +List<G.State>) ->
  {Periodic.value(~D,~choose,~b,ctx,n,second(~b,ys)) == Periodic.total(~D,~choose,ctx,n,ys) : Nat}:
  match ys:
    case Nil{}: {==}
    case Con{+y,+rest}:
      %second_value(~D,~choose,~b,ctx,n,rest) :
        {Periodic.value(~D,~choose,~b,ctx,n,second(~b,Con{y,rest})) == Nat.add(W.mass(~D,~choose,ctx,n,G.pieces(),y),_) : Nat}
      put_value(~D,~choose,~b,ctx,n,y,second(~b,rest))

type Layer is Data:
  Layer{left: Nat, right: Nat, live: +List<G.State>}

def pack(left: Nat,w: R.Wave) -> Layer:
  R.Wave{right,live} = w
  Layer{left,right,live}

def split(~b: G.State,w: R.Wave) -> Layer:
  R.Wave{left,ys} = w
  pack(left,second(~b,ys))

def advance(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,xs: +List<G.State>) -> Layer:
  split(~b,R.advance(~D,~choose,~a,ctx,xs))

def charge(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+n: Nat,r: Nat,s: Nat) -> Nat:
  Nat.add(Nat.mul(r,R.loss(~D,~choose,~a,ctx,n)),Nat.mul(s,R.loss(~D,~choose,~b,ctx,n)))

def observe(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+n: Nat,layer: Layer) -> Nat:
  Layer{r,s,live} = layer
  Nat.add(charge(~D,~choose,~a,~b,ctx,n,r,s),Periodic.total(~D,~choose,ctx,n,live))

def pack_value(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+n: Nat,+r: Nat,+w: R.Wave) ->
  {observe(~D,~choose,~a,~b,ctx,n,pack(r,w)) ==
    Nat.add(Nat.mul(r,R.loss(~D,~choose,~a,ctx,n)),Periodic.value(~D,~choose,~b,ctx,n,w)) : Nat}:
  R.Wave{+s,+xs} = w
  A.add_assoc(Nat.mul(r,R.loss(~D,~choose,~a,ctx,n)),Nat.mul(s,R.loss(~D,~choose,~b,ctx,n)),Periodic.total(~D,~choose,ctx,n,xs))

def partition(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+n: Nat,+w: R.Wave) ->
  {observe(~D,~choose,~a,~b,ctx,n,split(~b,w)) == Periodic.value(~D,~choose,~a,ctx,n,w) : Nat}:
  R.Wave{+r,+ys} = w
  %second_value(~D,~choose,~b,ctx,n,ys) :
    {observe(~D,~choose,~a,~b,ctx,n,pack(r,second(~b,ys))) == Nat.add(Nat.mul(r,R.loss(~D,~choose,~a,ctx,n)),_) : Nat}
  pack_value(~D,~choose,~a,~b,ctx,n,r,second(~b,ys))

# Guarantees: one reveal partitions all later first losses among the
# two restart states and the complete list of unreturned live prefixes.
law first_return_pair_step:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~a: G.State
  for ~b: G.State
  for +ctx: D
  for +n: Nat
  for +xs: +List<G.State>
  {observe(~D,~choose,~a,~b,ctx,n,advance(~D,~choose,~a,~b,ctx,xs)) == Periodic.total(~D,~choose,ctx,1n+n,xs) : Nat}
def first_return_pair_step(D,choose,a,b,ctx,n,xs):
  %Periodic.advance_value(~D,~choose,~a,ctx,n,xs) :
    {observe(~D,~choose,~a,~b,ctx,n,advance(~D,~choose,~a,~b,ctx,xs)) == _ : Nat}
  partition(~D,~choose,~a,~b,ctx,n,R.advance(~D,~choose,~a,ctx,xs))

# The same first-hit counts and cutoff frontier serve every suffix offset.
type Flow is Data:
  End{live: +List<G.State>}
  Step{left: Nat, right: Nat, tail: Flow}

def depth(history: Flow) -> Nat:
  match history:
    case End{xs}: 0n
    case Step{r,s,tail}: 1n+depth(tail)

def pending(layer: Layer) -> +List<G.State>:
  Layer{r,s,live} = layer
  live

def prepend(layer: Layer,tail: Flow) -> Flow:
  Layer{r,s,live} = layer
  Step{r,s,tail}

def flow(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,d: Nat,xs: +List<G.State>) -> Flow:
  match d:
    case 0n: End{xs}
    case 1n+k:
      +layer = advance(~D,~choose,~a,~b,ctx,xs)
      prepend(layer,flow(~D,~choose,~a,~b,ctx,k,pending(layer)))

def flow_step(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+d: Nat,
  +xs: +List<G.State>,+r: Nat,+s: Nat,+ys: +List<G.State>,+tail: Flow,
  step: {advance(~D,~choose,~a,~b,ctx,xs) == Layer{r,s,ys} : Layer},
  rest: {flow(~D,~choose,~a,~b,ctx,d,ys) == tail : Flow}) ->
  {flow(~D,~choose,~a,~b,ctx,1n+d,xs) == Step{r,s,tail} : Flow}:
  %rest : {flow(~D,~choose,~a,~b,ctx,1n+d,xs) == Step{r,s,_} : Flow}
  Equal.cong(Layer,Flow,+l => prepend(l,flow(~D,~choose,~a,~b,ctx,d,pending(l))),
    advance(~D,~choose,~a,~b,ctx,xs),Layer{r,s,ys},step)

# Read a first-hit schedule with either policy counts or other observations.
# Keeping the continuation values abstract lets an explicit sparse schedule
# simplify without expanding a board's entire loss tree.
def read(~C: Data,~at: C -> Bool -> Nat -> Nat,~rest: C -> Nat -> +List<G.State> -> Nat,+ctx: C,+n: Nat,history: Flow) -> Nat:
  match history:
    case End{xs}: rest(ctx,n,xs)
    case Step{r,s,+tail}:
      +k = Nat.add(depth(tail),n)
      Nat.add(Nat.add(Nat.mul(r,at(ctx,False{},k)),Nat.mul(s,at(ctx,True{},k))),read(~C,~at,~rest,ctx,n,tail))

def evaluate(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+n: Nat,history: Flow) -> Nat:
  read(~D,~(c => side => k => Bool.pick(Nat,side,R.loss(~D,~choose,~b,c,k),R.loss(~D,~choose,~a,c,k))),
    ~(c => j => xs => Periodic.total(~D,~choose,c,j,xs)),ctx,n,history)

def read_layer(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+d: Nat,+n: Nat,+layer: Layer,+tail: Flow,
  checked: {depth(tail) == d : Nat} &
    {evaluate(~D,~choose,~a,~b,ctx,n,tail) == Periodic.total(~D,~choose,ctx,Nat.add(d,n),pending(layer)) : Nat}) ->
  {depth(prepend(layer,tail)) == 1n+d : Nat} &
    {evaluate(~D,~choose,~a,~b,ctx,n,prepend(layer,tail)) == observe(~D,~choose,~a,~b,ctx,Nat.add(d,n),layer) : Nat}:
  match layer:
    case Layer{+r,+s,+xs}:
      (+len,counts) = checked
      (Equal.cong(Nat,Nat,k => 1n+k,depth(tail),d,len),
        %counts : {evaluate(~D,~choose,~a,~b,ctx,n,Step{r,s,tail}) == Nat.add(charge(~D,~choose,~a,~b,ctx,Nat.add(d,n),r,s),_) : Nat}
        Equal.cong(Nat,Nat,k => Nat.add(charge(~D,~choose,~a,~b,ctx,Nat.add(k,n),r,s),evaluate(~D,~choose,~a,~b,ctx,n,tail)),depth(tail),d,len))

def read_flow(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~a: G.State,~b: G.State,+ctx: D,+d: Nat,+n: Nat,+xs: +List<G.State>) ->
  {depth(flow(~D,~choose,~a,~b,ctx,d,xs)) == d : Nat} &
    {evaluate(~D,~choose,~a,~b,ctx,n,flow(~D,~choose,~a,~b,ctx,d,xs)) == Periodic.total(~D,~choose,ctx,Nat.add(d,n),xs) : Nat}:
  match d:
    case 0n: ({==},{==})
    case 1n++k:
      +layer = advance(~D,~choose,~a,~b,ctx,xs)
      +tail = flow(~D,~choose,~a,~b,ctx,k,pending(layer))
      %first_return_pair_step(~D,~choose,~a,~b,ctx,Nat.add(k,n),xs) :
        {depth(prepend(layer,tail)) == 1n+k : Nat} & {evaluate(~D,~choose,~a,~b,ctx,n,prepend(layer,tail)) == _ : Nat}
      read_layer(~D,~choose,~a,~b,ctx,k,n,layer,tail,read_flow(~D,~choose,~a,~b,ctx,k,n,pending(layer)))

# Guarantees: for the first loss on draw d+n+1, a first hit at draw j
# through d contributes the restart count at offset d+n-j per hit.
# Every live prefix still outside both targets contributes its full
# count at offset n. No bound on the time to a return is required.
law first_return_pair_expansion:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~a: G.State
  for ~b: G.State
  for +ctx: D
  for +d: Nat
  for +n: Nat
  for +x: G.State
  {W.mass(~D,~choose,ctx,Nat.add(d,n),G.pieces(),x) ==
    evaluate(~D,~choose,~a,~b,ctx,n,flow(~D,~choose,~a,~b,ctx,d,[x])) : Nat}
def first_return_pair_expansion(D,choose,a,b,ctx,d,n,x):
  +v = W.mass(~D,~choose,ctx,Nat.add(d,n),G.pieces(),x)
  +history = flow(~D,~choose,~a,~b,ctx,d,[x])
  +result = evaluate(~D,~choose,~a,~b,ctx,n,history)
  %A.add_zero(v) : {_ == result : Nat}
  Equal.sym(Nat,result,Nat.add(v,0n),Pair.snd({depth(history) == d : Nat},{result == Nat.add(v,0n) : Nat},
    read_flow(~D,~choose,~a,~b,ctx,d,n,[x])))
