# 18. Vanishing first-excursion coefficients
import Base
import ./Arithmetic.bend as NatProof
import ../Tetris/Game.bend as G
import ../Tetris/Equality.bend as E
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ./FirstLossExcursionMass.bend as M
import ./FirstLossExcursion.bend as X
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstLossWords.bend as W
import ./FirstLossSafety.bend as S
import ./ReturnBranches.bend as Root
import ./Bag.bend as Bag

def pre(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,
  +ctx: D,n: Nat,ps: +List<G.Piece>,x: G.State) -> Nat:
  M.count(~D,~choose,~hit,ctx,M.BeforeReturn{},n,ps,x)

def branch(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,
  +ctx: D,n: Nat,out: Maybe<&2,G.Outcome>) -> Nat:
  match n:
    case 0n: W.branch(1n,y => 0n,out)
    case 1n++k: W.branch(0n,y => M.remainder(~D,~choose,~hit,ctx,M.BeforeReturn{},k,y),out)

def sum_at_head(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,
  +n: Nat,+p: G.Piece,+ps: +List<G.Piece>,+x: G.State) ->
  {pre(~D,~choose,~hit,ctx,n,Con{p,ps},x) == Nat.add(branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,p))),
     pre(~D,~choose,~hit,ctx,n,ps,x)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def choose_member(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+n: Nat,
  +p: G.Piece,+q: G.Piece,+rest: +List<G.Piece>,+x: G.State, member: E.Member(G.Piece,p,Con{q,rest}),
  +head: Nat,+tail: Nat, eq: {branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,q))) == head : Nat},
  zero: {Nat.add(head,tail) == 0n : Nat}, later: E.Member(G.Piece,p,rest) -> {tail == 0n : Nat} ->
    {branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,p))) == 0n : Nat}) ->
  {branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,p))) == 0n : Nat}:
  match member:
    case Inl{same}:
      %Equal.sym(G.Piece,p,q,same) : {branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,_))) == 0n : Nat}
      Equal.trans(Nat,branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,q))),head,0n,eq,NatProof.left_of_add_eq_zero(head,tail,zero))
    case Inr{member_tail}: later(member_tail,NatProof.right_of_add_eq_zero(head,tail,zero))

def select_zero(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+n: Nat,
  +p: G.Piece,+pieces: +List<G.Piece>,+x: G.State, member: E.Member(G.Piece,p,pieces),
  zero: {pre(~D,~choose,~hit,ctx,n,pieces,x) == 0n : Nat}) ->
  {branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,p))) == 0n : Nat}:
  match pieces:
    case Nil{}: Empty.absurd({branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,p))) == 0n : Nat},member)
    case Con{+q,+rest}:
      +head = branch(~D,~choose,~hit,ctx,n,V.step(~D,~choose,ctx,G.draw(x,q)))
      +tail = pre(~D,~choose,~hit,ctx,n,rest,x)
      +total = pre(~D,~choose,~hit,ctx,n,Con{q,rest},x)
      +empty = Equal.trans(Nat,Nat.add(head,tail),total,0n,Equal.sym(Nat,total,Nat.add(head,tail),
        sum_at_head(~D,~choose,~hit,ctx,n,q,rest,x)),zero)
      choose_member(~D,~choose,~hit,ctx,n,p,q,rest,x,member,head,tail,{==},empty,
        later => z => select_zero(~D,~choose,~hit,ctx,n,p,rest,x,later,z))

def Zeros(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,+x: G.State) -> Type:
  @+n: Nat -> {pre(~D,~choose,~hit,ctx,n,G.pieces(),x) == 0n : Nat}

def after_play(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,
  +word: +List<G.Piece>, +y: G.State,+flag: Bool, same: {hit(y) == flag : Bool},
  zeros: @+k: Nat -> {M.remainder(~D,~choose,~hit,ctx,M.BeforeReturn{},k,y) == 0n : Nat},
  go: Zeros(~D,~choose,~hit,ctx,y) -> {X.excursion(~D,~choose,~hit,ctx,word,y) == True{} : Bool}) ->
  {Bool.or(flag,X.excursion(~D,~choose,~hit,ctx,word,y)) == True{} : Bool}:
  match flag:
    case True{}: {==}
    case False{}: go(+k => %same : {M.onward(M.BeforeReturn{},_,W.mass(~D,~choose,ctx,k,G.pieces(),y),
      pre(~D,~choose,~hit,ctx,k,G.pieces(),y)) == 0n : Nat}
      zeros(k))

def one_draw(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,~hit: G.State -> Bool,+ctx: D,
  +word: +List<G.Piece>,+out: Maybe<&2,G.Outcome>, zeros: @+n: Nat -> {branch(~D,~choose,~hit,ctx,n,out) == 0n : Nat},
  go: @+y: G.State -> Zeros(~D,~choose,~hit,ctx,y) -> {X.excursion(~D,~choose,~hit,ctx,word,y) == True{} : Bool}) ->
  {X.stopped(~hit,out,y => X.excursion(~D,~choose,~hit,ctx,word,y)) == True{} : Bool}:
  match out:
    case None{}: {==}
    case Some{G.TopOut{}}: Empty.absurd({False{} == True{} : Bool},NatProof.succ_ne_zero(0n,zeros(0n)))
    case Some{G.Invalid{}}: Empty.absurd({False{} == True{} : Bool},NatProof.succ_ne_zero(0n,zeros(0n)))
    case Some{G.Played{+y,lines}}: after_play(~D,~choose,~hit,ctx,word,y,hit(y),{==},+k => zeros(1n+k),z => go(y,z))

# Guarantees: zero before-return counts at every offset imply first-excursion
# safety for any word. Only legal selected branches contribute to the count.
law first_loss_pre_return_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +word: +List<G.Piece>
  for +x: G.State
  for zeros: Zeros(~D,~choose,~hit,ctx,x)
  {X.excursion(~D,~choose,~hit,ctx,word,x) == True{} : Bool}
def first_loss_pre_return_zero(D,choose,hit,ctx,word,x,zeros):
  match word:
    case Nil{}: {==}
    case Con{+p,+ps}: one_draw(~D,~choose,~hit,ctx,ps,V.step(~D,~choose,ctx,G.draw(x,p)),
      +n => select_zero(~D,~choose,~hit,ctx,n,p,G.pieces(),x,Bag.piece_member(p),zeros(n)),
      +y => z => first_loss_pre_return_zero(~D,~choose,~hit,ctx,ps,y,z))

# Guarantees: vanishing of just the empty-refill first-excursion coefficients
# at the new game suffices to establish the root infinite-play proposition.
law first_loss_empty_excursion_series:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for zeros: Zeros(~D,~choose,~Start.hit,ctx,G.init())
  Root.InfinitePlay()
def first_loss_empty_excursion_series(D,choose,ctx,zeros):
  Start.first_loss_empty_excursion_play(~D,~choose,ctx,+word =>
    first_loss_pre_return_zero(~D,~choose,~Start.hit,ctx,word,G.init(),zeros))

# Guarantees: a zero full coefficient gives a zero before-return
# coefficient at the same index, even if later draws can lose.
law first_loss_zero_before_return:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +x: G.State
  for +n: Nat
  for zero: {W.mass(~D,~choose,ctx,n,G.pieces(),x) == 0n : Nat}
  {pre(~D,~choose,~hit,ctx,n,G.pieces(),x) == 0n : Nat}
def first_loss_zero_before_return(D,choose,hit,ctx,x,n,zero):
  +a = pre(~D,~choose,~hit,ctx,n,G.pieces(),x)
  +b = M.count(~D,~choose,~hit,ctx,M.AfterReturn{},n,G.pieces(),x)
  +all = W.mass(~D,~choose,ctx,n,G.pieces(),x)
  NatProof.left_of_add_eq_zero(a,b,Equal.trans(Nat,Nat.add(a,b),all,0n,Equal.sym(Nat,all,Nat.add(a,b),
    M.first_loss_excursion_mass(~D,~choose,~hit,ctx,n,G.pieces(),x)),zero))

# Guarantees: if a policy survives every word, all its pre-return
# coefficients vanish for any target, including empty at a refill.
law first_loss_safe_pre_return_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for ~hit: G.State -> Bool
  for +ctx: D
  for +x: G.State
  for safe: S.safe(~D,~choose,ctx,x)
  Zeros(~D,~choose,~hit,ctx,x)
def first_loss_safe_pre_return_zero(D,choose,hit,ctx,x,safe):
  +n => first_loss_zero_before_return(~D,~choose,~hit,ctx,x,n,S.first_loss_kernel_zero(~D,~choose,ctx,n,x,safe))
