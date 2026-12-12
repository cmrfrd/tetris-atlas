# 18. Two distinct return times in the stored five-bag policy
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/FiveBag.bend as Five
import ../Proofs/Arithmetic.bend as A
import ../Proofs/FirstLossPopulation.bend as Pop
import ../Proofs/FirstLossEmptyExcursion.bend as Start
import ../Proofs/FirstReturnPair.bend as PairFlow
import ./FirstReturnFiveBags.bend as Single

# The first trace stops at its first nonempty refill. The other trace
# remains in play until it reaches the empty refill at draw 35.
def left() -> G.State:
  Single.board_after(6n,Five.canonical_records())

def survivors(i: Nat) -> +List<G.State>:
  match i:
    case 0n: [G.init()]
    case 1n++k:
      Bool.pick(+List<G.State>,Nat.is_lt(k,6n),Single.layer(1n+k),
        Bool.pick(+List<G.State>,Nat.is_lt(k,34n),[Single.board_after(k,Five.reverse_records())],[]))

def hits(draw: Nat,wanted: Nat) -> Nat:
  Bool.pick(Nat,Nat.is_eq(draw,wanted),1n,0n)

def expected(+i: Nat) -> PairFlow.Layer:
  PairFlow.Layer{hits(i,6n),hits(i,34n),survivors(1n+i)}

def schedule(d: Nat,+i: Nat) -> PairFlow.Flow:
  match d:
    case 0n: PairFlow.End{survivors(i)}
    case 1n++k: PairFlow.Step{hits(i,6n),hits(i,34n),schedule(k,1n+i)}

# Each receipt expands exactly one physical draw. The intermediate
# frontiers keep the unstopped input orders and their multiplicities.
def Receipts(d: Nat,+i: Nat) -> Data:
  match d:
    case 0n: Unit
    case 1n++k: Sigma<&2,&2,{PairFlow.advance(~(+List<P.AtlasRule>),~Single.choose,~left(),~Start.refill(),Five.trace_policy(),survivors(i)) == expected(i) : PairFlow.Layer},_ => Receipts(k,1n+i)>

def last_bag() -> Receipts(7n,28n):
  ({==},({==},({==},({==},({==},({==},({==},Unit{})))))))

def fourth_bag() -> Receipts(14n,21n):
  ({==},({==},({==},({==},({==},({==},({==},last_bag())))))))

def third_bag() -> Receipts(21n,14n):
  ({==},({==},({==},({==},({==},({==},({==},fourth_bag())))))))

def second_bag() -> Receipts(28n,7n):
  ({==},({==},({==},({==},({==},({==},({==},third_bag())))))))

def full_schedule() -> Receipts(35n,0n):
  ({==},({==},({==},({==},({==},({==},({==},second_bag())))))))

def replay(+d: Nat,+i: Nat,rows: Receipts(d,i)) ->
  {PairFlow.flow(~(+List<P.AtlasRule>),~Single.choose,~left(),~Start.refill(),Five.trace_policy(),d,survivors(i)) == schedule(d,i) : PairFlow.Flow}:
  match d:
    case 0n: {==}
    case 1n++k:
      (step,rest) = rows
      PairFlow.flow_step(~(+List<P.AtlasRule>),~Single.choose,~left(),~Start.refill(),Five.trace_policy(),k,survivors(i),
        hits(i,6n),hits(i,34n),survivors(1n+i),schedule(k,1n+i),step,replay(k,1n+i,rest))

# Guarantees: the two physical first hits occur on different draws.
# Until draw 35, the reverse order survives outside the restart pair.
law first_return_pair_five_bag_schedule:
  {PairFlow.flow(~(+List<P.AtlasRule>),~Single.choose,~left(),~Start.refill(),Five.trace_policy(),35n,[G.init()]) == schedule(35n,0n) : PairFlow.Flow}
def first_return_pair_five_bag_schedule():
  replay(35n,0n,full_schedule())

# Evaluating a certified schedule uses just its two occupied time slots.
# Keep the policy symbolic here so reductions cannot expand a loss tree.
# Guarantees: for arbitrary values assigned to either restart, the full
# table schedule has exactly two contributions, separated by 28 draws.
law first_return_pair_five_bag_value:
  for ~C: Data
  for ~at: C -> Bool -> Nat -> Nat
  for ~rest: C -> Nat -> +List<G.State> -> Nat
  for +ctx: C
  for +n: Nat
  for end: {rest(ctx,n,[]) == 0n : Nat}
  {PairFlow.read(~C,~at,~rest,ctx,n,schedule(35n,0n)) == Nat.add(at(ctx,False{},Nat.add(28n,n)),at(ctx,True{},n)) : Nat}
def first_return_pair_five_bag_value(C,at,rest,ctx,n,end):
  +v = at(ctx,False{},Nat.add(28n,n))
  +w = at(ctx,True{},n)
  A.add_equal(Nat.add(Nat.mul(1n,v),0n),v,Nat.add(Nat.mul(1n,w),rest(ctx,n,[])),w,Pop.unit_weight(v),
    %Equal.sym(Nat,rest(ctx,n,[]),0n,end) : {Nat.add(Nat.mul(1n,w),_) == w : Nat}
    Pop.unit_weight(w))
