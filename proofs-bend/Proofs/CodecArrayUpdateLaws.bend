import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogramLaws.bend as Hist

# 116. Exact read-after-write values in native arrays

def value_at(-T: Data, array: Array<T>, +width: U32, +idx: U32, left: Bool) -> T:
  match array left:
    case ALeaf{value} _: value
    case ANode{chosen,_} True{}:
      +half = U32.shr(width)
      value_at(T,chosen,half,idx,U32.is_lt(idx,U32.shr(half)))
    case ANode{_,chosen} False{}:
      +half = U32.shr(width)
      +rest = U32.sub(idx,half)
      value_at(T,chosen,half,rest,U32.is_lt(rest,U32.shr(half)))

def same_leaf(-T: Type, array: Array<T>, +width: U32, +write: U32, +read: U32, left_write: Bool, left_read: Bool) -> Bool:
  match array left_write left_read:
    case ALeaf{_} _ _: True{}
    case ANode{_,_} True{} False{}: False{}
    case ANode{_,_} False{} True{}: False{}
    case ANode{left,_} True{} True{}:
      +half = U32.shr(width)
      +quarter = U32.shr(half)
      same_leaf(T,left,half,write,read,U32.is_lt(write,quarter),U32.is_lt(read,quarter))
    case ANode{_,right} False{} False{}:
      +half = U32.shr(width)
      +quarter = U32.shr(half)
      +x = U32.sub(write,half)
      +y = U32.sub(read,half)
      same_leaf(T,right,half,x,y,U32.is_lt(x,quarter),U32.is_lt(y,quarter))

def extent(-T: Type, a: Array<T>) -> U32:
  match a:
    case ALeaf{_}: 1
    case ANode{left,_}: U32.shl(extent(T,left))

def matches(-T: Data, table: Array<T>, +width: U32, +write: U32, +read: U32) -> Bool:
  same_leaf(T,table,width,Hist.address(width,write),Hist.address(width,read),Hist.left_of(width,write),Hist.left_of(width,read))

def Effect(~T: Data, ~add: T -> T -> T, -table: Array<T>, -after: Array<T>, +write: U32, +read: U32, +value: T) -> Type:
  Sigma<&1,&1,T,old =>
    {Array.get(T,table,read) == (table,old) : Array<T> & T} &
    {Array.get(T,after,read) ==
      (after,Bool.pick(T,matches(T,table,extent(T,table),write,read),add(old,value),old)) : Array<T> & T} &
    {extent(T,after) == extent(T,table) : U32}>

def SetEffect(~T: Data, -table: Array<T>, +write: U32,+read: U32, +value: T) -> Type:
  Effect(~T,~(_ => new => new),table,Array.set(T,table,write,value),write,read,value)

def DepositEffect(~T: Data, ~add: T -> T -> T, -table: Array<T>, +write: U32,+read: U32, +value: T) -> Type:
  Effect(~T,~add,table,Sweep.add_mass(~T,~add,write,value,table),write,read,value)

# Guarantees: a native set replaces the value at its selected leaf, a read of that leaf returns the replacement, and every read of another leaf returns the previous value.
# Why it matters: native merge-table writes can preserve witnesses for open slots.
law codec_array_set_read_exact:
  for ~T: Data
  for table: Array<T>
  for +write: U32
  for +read: U32
  for +value: T
  SetEffect(~T,table,write,read,value)

# Guarantees: a native deposit applies its combine function at one leaf and preserves all other observed values.
# Why it matters: the coefficient loops can reason pointwise about the bin they accumulate.
law codec_array_deposit_read_exact:
  for ~T: Data
  for ~add: T -> T -> T
  for table: Array<T>
  for +write: U32
  for +read: U32
  for +value: T
  DepositEffect(~T,~add,table,write,read,value)
