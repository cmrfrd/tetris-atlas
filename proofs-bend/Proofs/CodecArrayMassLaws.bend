import Base

# 136. Exact change of an array-wide total after a native set

def total(~T: Data,~mass: T -> Nat,table: Array<T>) -> Nat:
  match table:
    case ALeaf{value}: mass(value)
    case ANode{left,right}: Nat.add(total(~T,~mass,left),total(~T,~mass,right))

# Guarantees: replacing one leaf increases the sum of all leaves by the exact increase at that leaf.
# Why it matters: a native edit witness can certify a whole-table count without inspecting unrelated slots.
law codec_array_set_adds_mass:
  for ~T: Data
  for ~mass: T -> Nat
  for table: Array<T>
  for +index: U32
  for +new: T
  for +prior: T
  for +delta: Nat
  for seen: {Array.get(T,table,index) == (table,prior) : Array<T> & T}
  for scalar: {mass(new) == Nat.add(mass(prior),delta) : Nat}
  {total(~T,~mass,Array.set(T,table,index,new)) == Nat.add(total(~T,~mass,table),delta) : Nat}
