# 18. Support of the empty-refill renewal series
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/History.bend as H
import ../Tetris/Equality.bend as E
import ./FirstLossWords.bend as W
import ./FirstLossExcursionMass.bend as M
import ./Arithmetic.bend as A
import ./FirstLossEmptyExcursion.bend as Start
import ./FirstReturnSupport.bend as Support
import ./FirstReturnConvolution.bend as R
import ./FirstReturnHistory.bend as Hist
import ./BoundaryReturnPeriod.bend as Period

def Periodic(+n: Nat) -> Type:
  Exists(Nat,{m => {n == Nat.mul(m,35n) : Nat} : @-m: Nat -> Type})

def from_period(+n: Nat,+rs: +List<H.PlayRecord>,length: {H.plays(rs) == n : Nat},
  period: Exists(Nat,m => {H.plays(rs) == Nat.mul(m,35n) : Nat} & {H.cleared(rs) == Nat.mul(m,14n) : Nat})) -> Periodic(n):
  (+m,equal,clears) = period
  (m,Equal.trans(Nat,n,H.plays(rs),Nat.mul(m,35n),Equal.sym(Nat,H.plays(rs),n,length),equal))

def from_history(+n: Nat,trace: Hist.Trace(Start.refill(),Start.refill(),n)) -> Periodic(n):
  (+rs,length,path) = trace
  from_period(n,rs,length,Period.equal_area_boundary_return_period(rs,G.empty(),G.empty(),({==},{==}),{==},path))

# Guarantees: a nonzero first-return count in the actual new-game
# convolution requires a whole number of 35 placements (five bags).
law first_return_empty_period:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +k: Nat
  for positive: Hist.Positive(Hist.weight(~D,~choose,~Start.refill(),ctx,k,[G.init()]))
  Periodic(1n+k)
def first_return_empty_period(D,choose,ctx,k,positive):
  from_history(1n+k,Hist.first_return_physical_history(~D,~choose,~Start.refill(),ctx,Start.refill(),k,
    %Support.fresh_weight(~D,~choose,ctx,k) : Hist.Positive(_)
    positive))

# Guarantees: every coefficient outside the 35-draw clock is exactly
# zero in every finite first-return list used by the renewal equation.
law first_return_off_clock_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +k: Nat
  for +extra: Nat
  for off_clock: Periodic(1n+k) -> Empty
  {Hist.slot(k,R.counts(~D,~choose,~Start.refill(),ctx,Nat.add(k,1n+extra),[G.init()])) == 0n : Nat}
def first_return_off_clock_zero(D,choose,ctx,k,extra,off_clock):
  Support.first_return_absent_slot(~D,~choose,ctx,k,extra,trace => off_clock(from_history(1n+k,trace)))

def minimum(+k: Nat,period: Periodic(1n+k)) -> {Nat.is_le(35n,1n+k) == True{} : Bool}:
  (+m,proof) = period
  +eq = {proof : {1n+k == Nat.mul(m,35n) : Nat}}
  +multiple = Nat.mul(m,35n)
  +positive = {Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),1n+k,multiple,eq) : {True{} == Nat.is_lt(0n,multiple) : Bool}}
  %Equal.sym(Nat,1n+k,multiple,eq) : {Nat.is_le(35n,_) == True{} : Bool}
  Period.period_minimum(m,Equal.sym(Bool,True{},Nat.is_lt(0n,multiple),positive))

def too_short(+length: Nat,at_least: {Nat.is_le(35n,length) == True{} : Bool},short: {Nat.is_le(length,34n) == True{} : Bool}) -> Empty:
  A.false_true(A.le_trans(35n,length,34n,at_least,short))

# Guarantees: for every online policy, on each of the first 35 draws
# the full loss count equals the before-return count, even if the
# policy can already lose on earlier draws.
law first_loss_first_five_bags:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for short: {Nat.is_le(n,34n) == True{} : Bool}
  {W.mass(~D,~choose,ctx,n,G.pieces(),G.init()) ==
    M.count(~D,~choose,~(y => E.state_same(y,Start.refill())),ctx,M.BeforeReturn{},n,G.pieces(),G.init()) : Nat}
def first_loss_first_five_bags(D,choose,ctx,n,short):
  Support.first_loss_before_possible_return(~D,~choose,ctx,n,
    +k => before => trace => too_short(1n+k,minimum(k,from_history(1n+k,trace)),
      A.le_trans(1n+k,n,34n,A.lt_succ_le(k,n,before),short)))
