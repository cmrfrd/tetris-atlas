# 18. Renewal coefficients at a single restart state
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Equality.bend as E
import ./Equality.bend as Eq
import ./Arithmetic.bend as A
import ./FirstLossWords.bend as W
import ./FirstLossExcursionMass.bend as M

# One entry per live prefix that has not yet returned. Two orders that
# reach the same state retain both copies. A return contributes one to
# the current length and is removed before following the next reveal.
type Wave is Data:
  Wave{returns: Nat, pending: +List<G.State>}

def put(+y: G.State,hit: Bool,rest: Wave) -> Wave:
  match hit rest:
    case True{} Wave{r,xs}: Wave{1n+r,xs}
    case False{} Wave{r,xs}: Wave{r,Con{y,xs}}

def push(~base: G.State,out: Maybe<&2,G.Outcome>,rest: Wave) -> Wave:
  match out:
    case Some{G.Played{+y,lines}}: put(y,E.state_same(y,base),rest)
    case _: rest

def draws(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,
  +x: G.State,ps: +List<G.Piece>,rest: Wave) -> Wave:
  match ps:
    case Nil{}: rest
    case Con{p,more}: push(~base,V.step(~D,~choose,ctx,G.draw(x,p)),draws(~D,~choose,~base,ctx,x,more,rest))

def advance(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,xs: +List<G.State>) -> Wave:
  match xs:
    case Nil{}: Wave{0n,[]}
    case Con{x,rest}: draws(~D,~choose,~base,ctx,x,G.pieces(),advance(~D,~choose,~base,ctx,rest))

def loss(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,n: Nat) -> Nat:
  W.mass(~D,~choose,ctx,n,G.pieces(),base)

def later(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,
  +ctx: D,+n: Nat,ps: +List<G.Piece>,x: G.State) -> Nat:
  M.count(~D,~choose,~(y => E.state_same(y,base)),ctx,M.AfterReturn{},n,ps,x)

# A score gives each pending state its own continuation value (False)
# and each return the common value at the restart state (True).
def total(~D: Data,~score: D -> Nat -> G.State -> Bool -> Nat,+ctx: D,+n: Nat,xs: +List<G.State>) -> Nat:
  match xs:
    case Nil{}: 0n
    case Con{x,rest}: Nat.add(score(ctx,n,x,False{}),total(~D,~score,ctx,n,rest))

def value(~D: Data,~score: D -> Nat -> G.State -> Bool -> Nat,~base: G.State,+ctx: D,+n: Nat,w: Wave) -> Nat:
  Wave{r,xs} = w
  Nat.add(Nat.mul(r,score(ctx,n,base,True{})),total(~D,~score,ctx,n,xs))

def put_sum(~D: Data,~score: D -> Nat -> G.State -> Bool -> Nat,~base: G.State,+ctx: D,+n: Nat,+y: G.State,
  +flag: Bool,same: {E.state_same(y,base) == flag : Bool},+r: Nat,+xs: +List<G.State>) ->
  {value(~D,~score,~base,ctx,n,put(y,flag,Wave{r,xs})) ==
    Nat.add(score(ctx,n,y,flag),value(~D,~score,~base,ctx,n,Wave{r,xs})) : Nat}:
  match flag:
    case True{}:
      %Equal.sym(G.State,y,base,Eq.state_sound(y,base,same)) :
        {value(~D,~score,~base,ctx,n,Wave{1n+r,xs}) == Nat.add(score(ctx,n,_,True{}),value(~D,~score,~base,ctx,n,Wave{r,xs})) : Nat}
      +v = score(ctx,n,base,True{})
      A.add_assoc(v,Nat.mul(r,v),total(~D,~score,ctx,n,xs))
    case False{}:
      A.add_swap(Nat.mul(r,score(ctx,n,base,True{})),score(ctx,n,y,False{}),total(~D,~score,ctx,n,xs))

def term(~D: Data,~score: D -> Nat -> G.State -> Bool -> Nat,~base: G.State,+ctx: D,+n: Nat,out: Maybe<&2,G.Outcome>) -> Nat:
  W.branch(0n,+y => score(ctx,n,y,E.state_same(y,base)),out)

def push_sum(~D: Data,~score: D -> Nat -> G.State -> Bool -> Nat,~base: G.State,+ctx: D,+n: Nat,
  +out: Maybe<&2,G.Outcome>,+w: Wave) ->
  {value(~D,~score,~base,ctx,n,push(~base,out,w)) == Nat.add(term(~D,~score,~base,ctx,n,out),value(~D,~score,~base,ctx,n,w)) : Nat}:
  match out:
    case Some{G.Played{+y,lines}}:
      Wave{+r,+xs} = w
      put_sum(~D,~score,~base,ctx,n,y,E.state_same(y,base),{==},r,xs)
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

# Sum the rewards of the successful draws from one parent.
def rewards(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,~score: D -> Nat -> G.State -> Bool -> Nat,
  +ctx: D,+n: Nat,+x: G.State,ps: +List<G.Piece>) -> Nat:
  match ps:
    case Nil{}: 0n
    case Con{p,rest}: Nat.add(term(~D,~score,~base,ctx,n,V.step(~D,~choose,ctx,G.draw(x,p))),
      rewards(~D,~choose,~base,~score,ctx,n,x,rest))

def draws_sum(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,~score: D -> Nat -> G.State -> Bool -> Nat,
  +ctx: D,+n: Nat,+x: G.State,+ps: +List<G.Piece>,+w: Wave) ->
  {value(~D,~score,~base,ctx,n,draws(~D,~choose,~base,ctx,x,ps,w)) ==
    Nat.add(rewards(~D,~choose,~base,~score,ctx,n,x,ps),value(~D,~score,~base,ctx,n,w)) : Nat}:
  match ps:
    case Nil{}: {==}
    case Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      +head = term(~D,~score,~base,ctx,n,out)
      +more = rewards(~D,~choose,~base,~score,ctx,n,x,rest)
      +tail = value(~D,~score,~base,ctx,n,w)
      +wave = draws(~D,~choose,~base,ctx,x,rest,w)
      %Equal.sym(Nat,Nat.add(Nat.add(head,more),tail),Nat.add(head,Nat.add(more,tail)),A.add_assoc(head,more,tail)) :
        {value(~D,~score,~base,ctx,n,push(~base,out,wave)) == _ : Nat}
      %draws_sum(~D,~choose,~base,~score,ctx,n,x,rest,w) :
        {value(~D,~score,~base,ctx,n,push(~base,out,wave)) == Nat.add(head,_) : Nat}
      push_sum(~D,~score,~base,ctx,n,out,wave)

def after(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+x: G.State,hit: Bool) -> Nat:
  M.onward(M.AfterReturn{},hit,W.mass(~D,~choose,ctx,n,G.pieces(),x),later(~D,~choose,~base,ctx,n,G.pieces(),x))

def pending_loss(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,xs: +List<G.State>) -> Nat:
  total(~D,~(+c => +k => +x => hit => after(~D,~choose,~base,c,k,x,hit)),ctx,n,xs)

def observe(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,wave: Wave) -> Nat:
  value(~D,~(+c => +k => +x => hit => after(~D,~choose,~base,c,k,x,hit)),~base,ctx,n,wave)

def advance_sum(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+xs: +List<G.State>) ->
  {observe(~D,~choose,~base,ctx,n,advance(~D,~choose,~base,ctx,xs)) == pending_loss(~D,~choose,~base,ctx,1n+n,xs) : Nat}:
  match xs:
    case Nil{}: {==}
    case Con{+x,+rest}:
      %advance_sum(~D,~choose,~base,ctx,n,rest) :
        {observe(~D,~choose,~base,ctx,n,advance(~D,~choose,~base,ctx,Con{x,rest})) == Nat.add(later(~D,~choose,~base,ctx,1n+n,G.pieces(),x),_) : Nat}
      draws_sum(~D,~choose,~base,~(+c => +k => +y => hit => after(~D,~choose,~base,c,k,y,hit)),
        ctx,n,x,G.pieces(),advance(~D,~choose,~base,ctx,rest))

def returned(w: Wave) -> Nat:
  Wave{r,xs} = w
  r

def pending(w: Wave) -> +List<G.State>:
  Wave{r,xs} = w
  xs

# First-return prefixes of lengths 1 through n. No continuation value or
# loss horizon enters the wave update. Completed returns and failed moves
# cannot reappear as later first returns.
def counts(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,
  n: Nat,xs: +List<G.State>) -> +List<Nat>:
  match n:
    case 0n: []
    case 1n+k:
      +wave = advance(~D,~choose,~base,ctx,xs)
      Con{returned(wave),counts(~D,~choose,~base,ctx,k,pending(wave))}

# The coefficient product pairs the earliest return with the latest loss.
# Storing the loss window newest first also lets reconstruction extend it
# by prepending its next coefficient.
def product(previous: +List<Nat>,weights: +List<Nat>) -> Nat:
  match previous weights:
    case Nil{} _: 0n
    case Con{f,fs} Nil{}: 0n
    case Con{f,fs} Con{r,rs}: Nat.add(Nat.mul(r,f),product(fs,rs))

def losses(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,size: Nat) -> +List<Nat>:
  match size:
    case 0n: []
    case 1n++n: Con{loss(~D,~choose,~base,ctx,n),losses(~D,~choose,~base,ctx,n)}

def convolution(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,n: Nat,weights: +List<Nat>) -> Nat:
  product(losses(~D,~choose,~base,ctx,n),weights)

def zero_later(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+ps: +List<G.Piece>,+x: G.State) ->
  {later(~D,~choose,~base,ctx,0n,ps,x) == 0n : Nat}:
  match ps:
    case Nil{}: {==}
    case Con{+p,+rest}:
      +out = V.step(~D,~choose,ctx,G.draw(x,p))
      A.add_equal(W.branch(0n,y => 0n,out),0n,later(~D,~choose,~base,ctx,0n,rest,x),0n,W.branch_zero(~(y => 0n),~(+y => {==}),out),zero_later(~D,~choose,~base,ctx,rest,x))

def zero_pending(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+xs: +List<G.State>) ->
  {pending_loss(~D,~choose,~base,ctx,0n,xs) == 0n : Nat}:
  match xs:
    case Nil{}: {==}
    case Con{+x,+rest}: A.add_equal(later(~D,~choose,~base,ctx,0n,G.pieces(),x),0n,pending_loss(~D,~choose,~base,ctx,0n,rest),0n,
      zero_later(~D,~choose,~base,ctx,G.pieces(),x),zero_pending(~D,~choose,~base,ctx,rest))

def wave_product(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+wave: Wave,
  child: @+xs: +List<G.State> -> {convolution(~D,~choose,~base,ctx,n,counts(~D,~choose,~base,ctx,n,xs)) ==
    pending_loss(~D,~choose,~base,ctx,n,xs) : Nat}) ->
  {convolution(~D,~choose,~base,ctx,1n+n,Con{returned(wave),counts(~D,~choose,~base,ctx,n,pending(wave))}) == observe(~D,~choose,~base,ctx,n,wave) : Nat}:
  Wave{+r,+xs} = wave
  Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(r,loss(~D,~choose,~base,ctx,n)),k),
    convolution(~D,~choose,~base,ctx,n,counts(~D,~choose,~base,ctx,n,xs)),pending_loss(~D,~choose,~base,ctx,n,xs),child(xs))

def all_products(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+xs: +List<G.State>) ->
  {convolution(~D,~choose,~base,ctx,n,counts(~D,~choose,~base,ctx,n,xs)) == pending_loss(~D,~choose,~base,ctx,n,xs) : Nat}:
  match n:
    case 0n: Equal.sym(Nat,pending_loss(~D,~choose,~base,ctx,0n,xs),0n,zero_pending(~D,~choose,~base,ctx,xs))
    case 1n++k:
      +wave = advance(~D,~choose,~base,ctx,xs)
      Equal.trans(Nat,convolution(~D,~choose,~base,ctx,1n+k,Con{returned(wave),counts(~D,~choose,~base,ctx,k,pending(wave))}),observe(~D,~choose,~base,ctx,k,wave),
        pending_loss(~D,~choose,~base,ctx,1n+k,xs),wave_product(~D,~choose,~base,ctx,k,wave,+ys => all_products(~D,~choose,~base,ctx,k,ys)),
        advance_sum(~D,~choose,~base,ctx,k,xs))

# Guarantees: for every policy, restart state, start and loss draw n+1,
# the unrestricted count equals the before-return count plus the Cauchy
# product of first-return prefix counts and shorter loss counts from the
# restart. The start and restart may differ.
law first_loss_return_convolution:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +x: G.State
  for +n: Nat
  {W.mass(~D,~choose,ctx,n,G.pieces(),x) ==
    Nat.add(M.count(~D,~choose,~(y => E.state_same(y,base)),ctx,M.BeforeReturn{},n,G.pieces(),x),
      convolution(~D,~choose,~base,ctx,n,counts(~D,~choose,~base,ctx,n,[x]))) : Nat}
def first_loss_return_convolution(D,choose,base,ctx,x,n):
  +a = M.count(~D,~choose,~(y => E.state_same(y,base)),ctx,M.BeforeReturn{},n,G.pieces(),x)
  +b = later(~D,~choose,~base,ctx,n,G.pieces(),x)
  +product = convolution(~D,~choose,~base,ctx,n,counts(~D,~choose,~base,ctx,n,[x]))
  +same = Equal.trans(Nat,product,Nat.add(b,0n),b,all_products(~D,~choose,~base,ctx,n,[x]),A.add_zero(b))
  %Equal.sym(Nat,product,b,same) : {W.mass(~D,~choose,ctx,n,G.pieces(),x) == Nat.add(a,_) : Nat}
  M.first_loss_excursion_mass(~D,~choose,~(y => E.state_same(y,base)),ctx,n,G.pieces(),x)

# Guarantees: increasing the requested horizon preserves every earlier
# first-return count. The finite lists are truncations of one series.
law first_return_counts_prefix:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for +ctx: D
  for +n: Nat
  for +states: +List<G.State>
  {List.take(&2,Nat,counts(~D,~choose,~base,ctx,1n+n,states),n) == counts(~D,~choose,~base,ctx,n,states) : +List<Nat>}
def first_return_counts_prefix(D,choose,base,ctx,n,states):
  match n:
    case 0n: {==}
    case 1n++k:
      +wave = advance(~D,~choose,~base,ctx,states)
      +r = returned(wave)
      +xs = pending(wave)
      Equal.cong(+List<Nat>,+List<Nat>,tail => Con{r,tail},
        List.take(&2,Nat,counts(~D,~choose,~base,ctx,1n+k,xs),k),counts(~D,~choose,~base,ctx,k,xs),
        first_return_counts_prefix(~D,~choose,~base,ctx,k,xs))
