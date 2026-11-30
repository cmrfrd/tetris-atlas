import Base
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayMassLaws.bend as Mass

# 156. Native array enumeration and totals

def list_sum(~T: Data,~weight: T -> Nat,values: List<T>) -> Nat:
  List.foldr(~&1,~T,~Nat,~(value => rest => Nat.add(weight(value),rest)),values,0n)

def InOrder(-T: Data,-table: Array<T>,+index: U32) -> Type:
  Sigma<&1,&1,T,value =>
    {Array.get(T,table,index) == (table,value) : Array<T> & T} &
    {List.get(&1,T,Array.to_list(~T,table),U32.to_nat(index)) == Some{value} : Maybe<&1,T>}>

# Guarantees: summing weights in the native array's list view gives its structural total.
# Why it matters: a scan in index order can be related to the whole-table sum.
law codec_array_list_total:
  for ~T: Data
  for ~weight: T -> Nat
  for table: Array<T>
  {list_sum(~T,~weight,Array.to_list(~T,table)) == Mass.total(~T,~weight,table) : Nat}

# Guarantees: an in-range index on a perfect native array observes the value at the same list position.
# Why it matters: numeric scans visit the list entries that define the whole-table sum.
law codec_array_read_in_order:
  for ~T: Data
  for table: Array<T>
  for +depth: Nat
  for +index: U32
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for in_range: {Nat.is_lt(U32.to_nat(index),Bits.word_range(depth)) == True{} : Bool}
  for +perfect: Address.AtDepth(T,depth,table)
  InOrder(T,table,index)

# Guarantees: the list view of a perfect native array has exactly its capacity in entries.
# Why it matters: matching every in-range read covers the entire list view.
law codec_array_list_length:
  for ~T: Data
  for table: Array<T>
  for +depth: Nat
  for +perfect: Address.AtDepth(T,depth,table)
  {List.length(&1,T,Array.to_list(~T,table)) == Bits.word_range(depth) : Nat}
