# 18. A single return time gives an exact loss recurrence
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ./Arithmetic.bend as A
import ./FirstLossWords.bend as W
import ./FirstReturnConvolution.bend as R
import ./FirstReturnHistory.bend as Hist
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstReturnEmpty.bend as Fresh

# For unrestricted counts both a return and a pending state contribute
# their full continuation count. R.put_sum identifies each hit with base.
def total(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+n: Nat,xs: +List<G.State>) -> Nat:
  R.total(~D,~(c => k => y => hit => W.mass(~D,~choose,c,k,G.pieces(),y)),ctx,n,xs)

def value(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,w: R.Wave) -> Nat:
  R.value(~D,~(c => k => y => hit => W.mass(~D,~choose,c,k,G.pieces(),y)),~base,ctx,n,w)

def advance_value(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+xs: +List<G.State>) ->
  {value(~D,~choose,~base,ctx,n,R.advance(~D,~choose,~base,ctx,xs)) == total(~D,~choose,ctx,1n+n,xs) : Nat}:
  match xs:
    case Nil{}: {==}
    case Con{+x,+rest}:
      %advance_value(~D,~choose,~base,ctx,n,rest) :
        {value(~D,~choose,~base,ctx,n,R.advance(~D,~choose,~base,ctx,Con{x,rest})) == Nat.add(W.mass(~D,~choose,ctx,1n+n,G.pieces(),x),_) : Nat}
      R.draws_sum(~D,~choose,~base,~(c => k => y => hit => W.mass(~D,~choose,c,k,G.pieces(),y)),
        ctx,n,x,G.pieces(),R.advance(~D,~choose,~base,ctx,rest))

def transfer(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,+ctx: D,+n: Nat,+xs: +List<G.State>,+wave: R.Wave,
  receipt: {R.advance(~D,~choose,~base,ctx,xs) == wave : R.Wave}) ->
  {total(~D,~choose,ctx,1n+n,xs) == value(~D,~choose,~base,ctx,n,wave) : Nat}:
  %receipt : {total(~D,~choose,ctx,1n+n,xs) == value(~D,~choose,~base,ctx,n,_) : Nat}
  Equal.sym(Nat,value(~D,~choose,~base,ctx,n,R.advance(~D,~choose,~base,ctx,xs)),total(~D,~choose,ctx,1n+n,xs),advance_value(~D,~choose,~base,ctx,n,xs))

def block(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~base: G.State,~layers: Nat -> +List<G.State>,
  +ctx: D,+d: Nat,+i: Nat,+r: Nat,+n: Nat,receipts: Hist.Receipts(~D,~choose,~base,~layers,ctx,r,d,i)) ->
  {total(~D,~choose,ctx,1n+Nat.add(d,n),layers(i)) == Nat.mul(r,R.loss(~D,~choose,~base,ctx,n)) : Nat}:
  match d:
    case 0n:
      +result = Nat.mul(r,R.loss(~D,~choose,~base,ctx,n))
      Equal.trans(Nat,total(~D,~choose,ctx,1n+n,layers(i)),Nat.add(result,0n),result,
        transfer(~D,~choose,~base,ctx,n,layers(i),R.Wave{r,[]},receipts),A.add_zero(result))
    case 1n++k:
      (step,rest) = receipts
      +offset = {1n+Nat.add(k,n) : Nat}
      Equal.trans(Nat,total(~D,~choose,ctx,1n+offset,layers(i)),total(~D,~choose,ctx,offset,layers(1n+i)),
        Nat.mul(r,R.loss(~D,~choose,~base,ctx,n)),
        transfer(~D,~choose,~base,ctx,offset,layers(i),R.Wave{0n,layers(1n+i)},step),
        block(~D,~choose,~base,~layers,ctx,k,1n+i,r,n,rest))

# Guarantees: if the only live prefixes after d+1 reveals are r first
# returns, every later first-loss count is exactly r copies of the suffix
# count from the restart state. Earlier failures need not be absent.
law first_return_periodic_loss:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~base: G.State
  for ~layers: Nat -> +List<G.State>
  for +ctx: D
  for +x: G.State
  for +d: Nat
  for +r: Nat
  for +n: Nat
  for initial: {layers(0n) == [x] : +List<G.State>}
  for receipts: Hist.Receipts(~D,~choose,~base,~layers,ctx,r,d,0n)
  {W.mass(~D,~choose,ctx,1n+Nat.add(d,n),G.pieces(),x) == Nat.mul(r,R.loss(~D,~choose,~base,ctx,n)) : Nat}
def first_return_periodic_loss(D,choose,base,layers,ctx,x,d,r,n,initial,receipts):
  +offset = {1n+Nat.add(d,n) : Nat}
  +v = W.mass(~D,~choose,ctx,offset,G.pieces(),x)
  +result = Nat.mul(r,R.loss(~D,~choose,~base,ctx,n))
  %A.add_zero(v) : {_ == result : Nat}
  %initial : {total(~D,~choose,ctx,offset,_) == result : Nat}
  block(~D,~choose,~base,~layers,ctx,d,0n,r,n,receipts)

# Guarantees: after k complete empty-refill blocks the coefficient at
# every offset n is multiplied by r^k. This includes k=0 and r=0.
law first_return_empty_power:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~layers: Nat -> +List<G.State>
  for +ctx: D
  for +d: Nat
  for +r: Nat
  for +k: Nat
  for +n: Nat
  for +initial: {layers(0n) == [G.init()] : +List<G.State>}
  for +receipts: Hist.Receipts(~D,~choose,~Start.refill(),~layers,ctx,r,d,0n)
  {R.loss(~D,~choose,~G.init(),ctx,Nat.add(Nat.mul(k,1n+d),n)) ==
    Nat.mul(Nat.pow(r,k),R.loss(~D,~choose,~G.init(),ctx,n)) : Nat}
def first_return_empty_power(D,choose,layers,ctx,d,r,k,n,initial,receipts):
  match k:
    case 0n:
      +v = R.loss(~D,~choose,~G.init(),ctx,n)
      Equal.sym(Nat,Nat.add(v,0n),v,A.add_zero(v))
    case 1n++j:
      +span = Nat.mul(j,1n+d)
      +offset = Nat.add(span,n)
      +v = R.loss(~D,~choose,~G.init(),ctx,n)
      +scaled = Nat.mul(Nat.pow(r,j),v)
      %Equal.sym(Nat,Nat.add(Nat.add(1n+d,span),n),Nat.add(1n+d,offset),A.add_assoc(1n+d,span,n)) :
        {R.loss(~D,~choose,~G.init(),ctx,_) == Nat.mul(Nat.pow(r,1n+j),v) : Nat}
      %Equal.sym(Nat,Nat.mul(Nat.mul(r,Nat.pow(r,j)),v),Nat.mul(r,scaled),A.mul_assoc(r,Nat.pow(r,j),v)) :
        {R.loss(~D,~choose,~G.init(),ctx,Nat.add(1n+d,offset)) == _ : Nat}
      Equal.trans(Nat,R.loss(~D,~choose,~G.init(),ctx,Nat.add(1n+d,offset)),
        Nat.mul(r,R.loss(~D,~choose,~Start.refill(),ctx,offset)),Nat.mul(r,scaled),
        first_return_periodic_loss(~D,~choose,~Start.refill(),~layers,ctx,G.init(),d,r,offset,initial,receipts),
        Equal.cong(Nat,Nat,t => Nat.mul(r,t),R.loss(~D,~choose,~Start.refill(),ctx,offset),scaled,
          Equal.trans(Nat,R.loss(~D,~choose,~Start.refill(),ctx,offset),R.loss(~D,~choose,~G.init(),ctx,offset),scaled,
            Fresh.loss_fresh(~D,~choose,ctx,offset,G.pieces()),
            first_return_empty_power(~D,~choose,~layers,ctx,d,r,j,n,initial,receipts))))
