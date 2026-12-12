# 18. Restricting renewal coefficients by physical return histories
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Equality.bend as E
import ./FirstLossWords.bend as W
import ./FirstLossExcursionMass.bend as M
import ./FirstReturnEmpty.bend as EmptyReturn
import ./Arithmetic.bend as A
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstLossSafety.bend as Safety
import ./FirstReturnConvolution.bend as R
import ./FirstReturnHistory.bend as Hist

def fresh_draws(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+ps: +List<G.Piece>,+rest: R.Wave) ->
  {R.draws(~D,~choose,~Start.refill(),ctx,G.init(),ps,rest) == R.draws(~D,~choose,~Start.refill(),ctx,Start.refill(),ps,rest) : R.Wave}:
  match ps:
    case Nil{}: {==}
    case Con{+p,+more}:
      Equal.cong(R.Wave,R.Wave,w => R.push(~Start.refill(),V.step(~D,~choose,ctx,G.draw(G.init(),p)),w),
        R.draws(~D,~choose,~Start.refill(),ctx,G.init(),more,rest),R.draws(~D,~choose,~Start.refill(),ctx,Start.refill(),more,rest),
        fresh_draws(~D,~choose,ctx,more,rest))

def fresh_weight(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+k: Nat) ->
  {Hist.weight(~D,~choose,~Start.refill(),ctx,k,[G.init()]) == Hist.weight(~D,~choose,~Start.refill(),ctx,k,[Start.refill()]) : Nat}:
  match k:
    case 0n: Equal.cong(R.Wave,Nat,R.returned,R.advance(~D,~choose,~Start.refill(),ctx,[G.init()]),
      R.advance(~D,~choose,~Start.refill(),ctx,[Start.refill()]),fresh_draws(~D,~choose,ctx,G.pieces(),R.Wave{0n,[]}))
    case 1n++n: Equal.cong(R.Wave,Nat,w => Hist.weight(~D,~choose,~Start.refill(),ctx,n,R.pending(w)),
      R.advance(~D,~choose,~Start.refill(),ctx,[G.init()]),R.advance(~D,~choose,~Start.refill(),ctx,[Start.refill()]),
      fresh_draws(~D,~choose,ctx,G.pieces(),R.Wave{0n,[]}))

# Guarantees: an impossible physical return length has zero weight in
# every renewal prefix containing its coefficient.
law first_return_absent_slot:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +k: Nat
  for +extra: Nat
  for absent: Hist.Trace(Start.refill(),Start.refill(),1n+k) -> Empty
  {Hist.slot(k,R.counts(~D,~choose,~Start.refill(),ctx,Nat.add(k,1n+extra),[G.init()])) == 0n : Nat}
def first_return_absent_slot(D,choose,ctx,k,extra,absent):
  +r = Hist.weight(~D,~choose,~Start.refill(),ctx,k,[G.init()])
  +v = Hist.slot(k,R.counts(~D,~choose,~Start.refill(),ctx,Nat.add(k,1n+extra),[G.init()]))
  Equal.trans(Nat,v,r,0n,Hist.first_return_weight_slot(~D,~choose,~Start.refill(),ctx,k,extra,[G.init()]),
    Safety.forced_zero(r,pos => absent(Hist.first_return_physical_history(~D,~choose,~Start.refill(),ctx,Start.refill(),k,
      %fresh_weight(~D,~choose,ctx,k) : Hist.Positive(_)
      pos))))

def slots_zero(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+n: Nat,+weights: +List<Nat>,
  empty: @+i: Nat -> {Nat.is_lt(i,n) == True{} : Bool} -> {Hist.slot(i,weights) == 0n : Nat}) ->
  {R.convolution(~D,~choose,~G.init(),ctx,n,weights) == 0n : Nat}:
  match n weights:
    case 0n _: {==}
    case 1n+k Nil{}: {==}
    case 1n++k Con{0n,+rest}:
      slots_zero(~D,~choose,ctx,k,rest,+i => before => empty(1n+i,before))
    case 1n++k Con{1n++r,+rest}:
      Empty.absurd({R.convolution(~D,~choose,~G.init(),ctx,1n+k,Con{1n+r,rest}) == 0n : Nat},
        A.false_true(Equal.cong(Nat,Bool,v => Nat.is_eq(v,0n),1n+r,0n,empty(0n,{==}))))

def short_slot(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+k: Nat,+i: Nat,
  before: {Nat.is_lt(i,1n+k) == True{} : Bool},absent: @+j: Nat -> {Nat.is_lt(j,1n+k) == True{} : Bool} -> Hist.Trace(Start.refill(),Start.refill(),1n+j) -> Empty) ->
  {Hist.slot(i,R.counts(~D,~choose,~Start.refill(),ctx,1n+k,[G.init()])) == 0n : Nat}:
  +diff = Nat.sub(k,i)
  +fit = {A.lt_succ_le(i,1n+k,before) : {Nat.is_le(i,k) == True{} : Bool}}
  +same = Equal.trans(Nat,Nat.add(i,1n+diff),1n+Nat.add(i,diff),1n+k,A.add_succ(i,diff),
    Equal.cong(Nat,Nat,v => 1n+v,Nat.add(i,diff),k,A.sub_partition(k,i,fit)))
  %same : {Hist.slot(i,R.counts(~D,~choose,~Start.refill(),ctx,_,[G.init()])) == 0n : Nat}
  first_return_absent_slot(~D,~choose,ctx,i,diff,absent(i,A.le_lt(i,k,fit)))

def short_product(~D: Data,~choose: D -> G.Turn -> P.AtlasMove,+ctx: D,+n: Nat,absent: @+j: Nat -> {Nat.is_lt(j,n) == True{} : Bool} -> Hist.Trace(Start.refill(),Start.refill(),1n+j) -> Empty) ->
  {R.convolution(~D,~choose,~G.init(),ctx,n,R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()])) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k: slots_zero(~D,~choose,ctx,1n+k,R.counts(~D,~choose,~Start.refill(),ctx,1n+k,[G.init()]),
      +i => before => short_slot(~D,~choose,ctx,k,i,before,absent))

# Guarantees: if every shorter physical return length is impossible, the
# first-loss count on this draw is exactly the initial-excursion count.
law first_loss_before_possible_return:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for absent: @+j: Nat -> {Nat.is_lt(j,n) == True{} : Bool} -> Hist.Trace(Start.refill(),Start.refill(),1n+j) -> Empty
  {W.mass(~D,~choose,ctx,n,G.pieces(),G.init()) ==
    M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init()) : Nat}
def first_loss_before_possible_return(D,choose,ctx,n,absent):
  +a = M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init())
  +product = R.convolution(~D,~choose,~G.init(),ctx,n,R.counts(~D,~choose,~Start.refill(),ctx,n,[G.init()]))
  A.omit_zero_term(W.mass(~D,~choose,ctx,n,G.pieces(),G.init()),a,product,
    EmptyReturn.first_loss_empty_renewal(~D,~choose,ctx,n),
    short_product(~D,~choose,ctx,n,absent))
