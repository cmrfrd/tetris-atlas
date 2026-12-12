# 18. Exact first-return count for the two stored five-bag traces
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/History.bend as H
import ../Tetris/FiveBag.bend as Five
import ../Proofs/FirstLossEmptyExcursion.bend as Start
import ../Proofs/FirstReturnHistory.bend as Hist
import ../Proofs/FirstReturnPeriodic.bend as Period
import ../Proofs/Arithmetic.bend as A
import ../Proofs/FirstReturnConvolution.bend as R

def board_after(k: Nat,rs: +List<H.PlayRecord>) -> G.State:
  match k rs:
    case _ Nil{}: Start.refill()
    case 0n Con{H.PlayRecord{p,r,c,y,lines},tail}: y
    case 1n+i Con{record,tail}: board_after(i,tail)

# Exactly one live prefix initially and one per trace after each of the
# first 34 placements. The pending wave preserves these multiplicities.
def layer(i: Nat) -> +List<G.State>:
  match i:
    case 0n: [G.init()]
    case 1n++k: [board_after(k,Five.canonical_records()),board_after(k,Five.reverse_records())]

def choose(rules: +List<P.AtlasRule>,turn: G.Turn) -> P.AtlasMove:
  P.choose(rules,turn)

# Splitting the receipts by bag bounds each concrete table reduction.
def WaveReceipts(+i: Nat,n: Nat) -> Data:
  Hist.Receipts(~(+List<P.AtlasRule>),~choose,~Start.refill(),~layer,Five.trace_policy(),2n,n,i)

def bag_at_28() -> WaveReceipts(28n,6n):
  ({==},({==},({==},({==},({==},({==},{==}))))))

def bag_at_21() -> WaveReceipts(21n,13n):
  ({==},({==},({==},({==},({==},({==},({==},bag_at_28())))))))

def bag_at_14() -> WaveReceipts(14n,20n):
  ({==},({==},({==},({==},({==},({==},({==},bag_at_21())))))))

def bag_at_7() -> WaveReceipts(7n,27n):
  ({==},({==},({==},({==},({==},({==},({==},bag_at_14())))))))

# Guarantees: the complete frontier has two first returns on draw 35
# and no other live successors. Each preceding draw had zero returns.
law first_return_five_bag_receipts:
  WaveReceipts(0n,34n)
def first_return_five_bag_receipts():
  ({==},({==},({==},({==},({==},({==},({==},bag_at_7())))))))

def losses(+n: Nat) -> Nat:
  R.loss(~(+List<P.AtlasRule>),~choose,~G.init(),Five.trace_policy(),n)

# Guarantees: each completed 35-draw block doubles every later loss
# coefficient for this table. Starting counts are read at the same
# within-block draw. Words lost before the checkpoint contribute zero.
law first_loss_five_bag_doubling:
  for +k: Nat
  for +n: Nat
  {losses(Nat.add(Nat.mul(k,35n),n)) == Nat.mul(Nat.pow(2n,k),losses(n)) : Nat}
def first_loss_five_bag_doubling(k,n):
  Period.first_return_empty_power(~(+List<P.AtlasRule>),~choose,~layer,Five.trace_policy(),34n,2n,k,n,{==},first_return_five_bag_receipts())

# Five of seven opening draws use the missing-rule fallback.
def opening_loss() -> {losses(0n) == 5n : Nat}:
  {==}

# Guarantees: on draw 35*k+1 exactly 5*2^k prefixes lose for the first time.
law first_loss_after_five_bag_blocks:
  for +k: Nat
  {losses(Nat.mul(k,35n)) == Nat.mul(Nat.pow(2n,k),5n) : Nat}
def first_loss_after_five_bag_blocks(k):
  %A.add_zero(Nat.mul(k,35n)) : {losses(_) == Nat.mul(Nat.pow(2n,k),5n) : Nat}
  %opening_loss() : {losses(Nat.add(Nat.mul(k,35n),0n)) == Nat.mul(Nat.pow(2n,k),_) : Nat}
  first_loss_five_bag_doubling(k,0n)
