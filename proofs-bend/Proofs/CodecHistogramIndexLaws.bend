import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecArrayAddressLaws.bend as Addr
import ./Bits.bend as Bits

# 123. Exact numeric histogram deposits

def NumericEffect(~T: Data, ~add: T -> T -> T, -table: Array<T>, -after: Array<T>, +write: U32, +read: U32, +value: T) -> Type:
  Sigma<&1,&1,T,old =>
    {Array.get(T,table,read) == (table,old) : Array<T> & T} &
    {Array.get(T,after,read) ==
      (after,Bool.pick(T,Nat.is_eq(U32.to_nat(write),U32.to_nat(read)),add(old,value),old)) : Array<T> & T}>

# Guarantees: an in-range deposit changes the read value exactly when the two numeric slots are equal.
# Why it matters: histogram proofs can refer to hole and parity indices directly and rule out hidden address collisions.
law codec_histogram_deposit_at_index:
  for ~T: Data
  for ~add: T -> T -> T
  for table: Array<T>
  for +depth: Nat
  for +write: U32
  for +read: U32
  for +value: T
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for write_fit: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for shape: Addr.AtDepth(T,depth,table)
  NumericEffect(~T,~add,table,Sweep.add_mass(~T,~add,write,value,table),write,read,value)

# Guarantees: an in-range set replaces only the read at its numeric slot.
# Why it matters: a weighted geometry transfer can account for its edited slot directly.
law codec_histogram_set_at_index:
  for ~T: Data
  for table: Array<T>
  for +depth: Nat
  for +write: U32
  for +read: U32
  for +value: T
  for scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for write_fit: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool}
  for read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for shape: Addr.AtDepth(T,depth,table)
  NumericEffect(~T,~(_ => new => new),table,Array.set(T,table,write,value),write,read,value)
