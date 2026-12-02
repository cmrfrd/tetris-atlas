import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live

# 364. Hole budget balance at the live row-sweep cursor

def closed_holes(+rows: Nat,done: +List<Word(rows)>) -> Nat:
  match done:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Charge.prefix_debit(rows,False{},head),closed_holes(rows,tail))

def remaining_cap(+rows: Nat,+open: Nat,+suffix: Nat,+modulus: Nat,common: U32,occupied: U32,current: U32,left: U32,residue: U32) -> Nat:
  Bound.restored_cap(Factored.prefix_factors(rows,modulus,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{}))

def Balance(+rows: Nat,+open: Nat,+suffix: Nat,+modulus: Nat,+closed: Nat,+clipped: Nat,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      {Nat.add(closed,remaining_cap(rows,open,suffix,modulus,common,occupied,current,left,residue)) == clipped : Nat}

# Guarantees: at the actual live cursor, the restored hole cap and holes paid for completed columns sum to precisely the original bounded cap.
# Why it matters: the pending replay must include the open column's holes once, while the completed columns have already been charged.
law codec_row_sweep_live_restored_budget:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +modulus: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -count = Live.columns(rows,suffix,done)
  -state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  Balance(rows,1n+bottom,suffix,modulus,closed_holes(rows,done),Nat.min(cap,Nat.mul(count,rows)),state)
