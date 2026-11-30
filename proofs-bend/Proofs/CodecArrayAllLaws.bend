import Base

# 130. Pointwise invariants for native arrays

def All(~T: Data,~P: @+limit: Nat -> @+value: T -> Data,+limit: Nat,table: Array<T>) -> Data:
  match table:
    case ALeaf{value}: P(limit,value)
    case ANode{left,right}: Sigma<&2,&2,All(~T,~P,limit,left),_ => All(~T,~P,limit,right)>

# Guarantees: the supplied predicate holds at every leaf of a uniform native array.
# Why it matters: a fresh table can establish its invariant before the first update.
law codec_array_all_uniform:
  for ~T: Data
  for ~P: @+limit: Nat -> @+value: T -> Data
  for +depth: Nat
  for +limit: Nat
  for +value: T
  for +checked: P(limit,value)
  All(~T,~P,limit,Array.new(T,depth,value))

# Guarantees: a native update preserves the pointwise predicate when the new value satisfies it.
# Why it matters: only the changed slot needs a new proof.
law codec_array_all_set:
  for ~T: Data
  for ~P: @+limit: Nat -> @+value: T -> Data
  for table: Array<T>
  for +limit: Nat
  for +index: U32
  for +value: T
  for prior: All(~T,~P,limit,table)
  for fresh: P(limit,value)
  All(~T,~P,limit,Array.set(T,table,index,value))

# Guarantees: an exact native read inherits the array's pointwise predicate.
# Why it matters: a proof about every slot supplies the condition at the address actually probed.
law codec_array_all_read:
  for ~T: Data
  for ~P: @+limit: Nat -> @+value: T -> Data
  for table: Array<T>
  for +limit: Nat
  for +index: U32
  for +wanted: T
  for prior: All(~T,~P,limit,table)
  for seen: {Array.get(T,table,index) == (table,wanted) : Array<T> & T}
  P(limit,wanted)
