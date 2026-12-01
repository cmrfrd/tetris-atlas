import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as ArrayModel

# 315. Logical writes in the tracked row sweep

def Observed(~D: Data,~add: D -> D -> D,-before: Array<D>,-after: Array<D>,+read: U32,+hit: Bool,+value: D) -> Type:
  Sigma<&1,&1,D,old =>
    {Array.get(D,before,read) == (before,old) : Array<D> & D} &
    {Array.get(D,after,read) == (after,Bool.pick(D,hit,add(old,value),old)) : Array<D> & D}>

def destination(+modulus_tail: Nat,next: Nat,first: Bool,fill: Bool,spent: Nat,occupied: Nat,residue: Nat) -> Sweep.State:
  Sweep.State{next,Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,occupied),1n+modulus_tail)}

# Guarantees: an admitted tracked row updates exactly its logical destination and preserves the table shape.
# Why it matters: the inner transfer contributes to one logical bucket without truncating or aliasing the index.
law codec_row_sweep_land_exact:
  for ~D: Data
  for ~add: D -> D -> D
  for +suffix: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +next: Nat
  for +first: Bool
  for +fill: Bool
  for +spent: Nat
  for +occupied: Nat
  for +residue: Nat
  for +depth: Nat
  for +read: U32
  for +value: D
  for table: Array<D>
  for +shape: ArrayModel.AtDepth(D,depth,table)
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for capacity: {Nat.is_le(Sweep.size(Sweep.Limits{suffix,cap,1n+modulus_tail}),Bits.word_range(depth)) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for next_ok: {Nat.is_le(next,suffix) == True{} : Bool}
  for affordable: {Nat.is_le(spent,cap) == True{} : Bool}
  -limit : Sweep.Bounds = Sweep.Limits{suffix,cap,1n+modulus_tail}
  -state = destination(modulus_tail,next,first,fill,spent,occupied,residue)
  -after = Sweep.land(~D,~add,True{},limit,next,Bool.or(first,fill),spent,occupied,residue,value,table)
  ArrayModel.AtDepth(D,depth,after) &
    Observed(~D,~add,table,after,read,Nat.is_eq(Sweep.slot(limit,state),U32.to_nat(read)),value)
