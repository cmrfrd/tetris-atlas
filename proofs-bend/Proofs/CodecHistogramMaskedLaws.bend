import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayAddressLaws.bend as Address
import ./Bits.bend as Bits

# 149. Exact observations at masked histogram addresses

def same_address(+depth: Nat,+write: U32,+read: U32) -> Bool:
  +width = Address.width(depth)
  Nat.is_eq(U32.to_nat(Hist.address(width,write)),U32.to_nat(Hist.address(width,read)))

def MaskedEffect(~T: Data,~add: T -> T -> T,+depth: Nat,-table: Array<T>,-after: Array<T>,
  +write: U32,+read: U32,+value: T) -> Type:
  Sigma<&1,&1,T,old =>
    {Array.get(T,table,read) == (table,old) : Array<T> & T} &
    {Array.get(T,after,read) == (after,Bool.pick(T,same_address(depth,write,read),add(old,value),old)) : Array<T> & T}>

# Guarantees: a deposit updates the observed bin exactly when the two masked indices agree.
# Why it matters: a read can be modeled by a fixed address even when the unstored high bits differ.
law codec_histogram_deposit_at_masked_address:
  for ~T: Data
  for ~add: T -> T -> T
  for table: Array<T>
  for +depth: Nat
  for +write: U32
  for +read: U32
  for +value: T
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for shape: Address.AtDepth(T,depth,table)
  MaskedEffect(~T,~add,depth,table,Sweep.add_mass(~T,~add,write,value,table),write,read,value)

# Guarantees: two in-range addresses match at their masked indices exactly when their original indices agree.
# Why it matters: a bounded board bucket cannot alias another occupied bin.
law codec_histogram_in_range_mask_exact:
  for +depth: Nat
  for +write: U32
  for +read: U32
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for write_fit: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  {same_address(depth,write,read) == Nat.is_eq(U32.to_nat(write),U32.to_nat(read)) : Bool}
