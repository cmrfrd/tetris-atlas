import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepProjectionLaws.bend as Projection

# 338. Direct residue acceptance of the concrete sweep

def residue(-n: Nat,partial: History.Partial<n>) -> Nat:
  History.Partial{_,_,_,remainder} = partial
  remainder

def accepted(-n: Nat,+need: Nat,items: +List<History.Partial<n>>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Free.flag(Nat.is_eq(residue(n,head),need)),accepted(n,need,tail))

# Guarantees: the concrete residue tally counts exactly the physical occurrences whose recorded residue is requested.
# Why it matters: direct board-language proofs can use the final physical state without referencing slots or the native tally.
law codec_row_sweep_residue_acceptance:
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  {Projection.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied) ==
    accepted(n,need,History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,History.seed(n))) : Nat}
