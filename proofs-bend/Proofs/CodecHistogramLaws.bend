import Base
import ../Tetris/CodecRowSweep.bend as Sweep

# 112. Exact histogram bin updates

# A bin update replaces one leaf and preserves all sibling subtrees.
def edit_go(~T: Data, ~add: T -> T -> T, a: Array<T>, +width: U32, +index: U32,
  mass: T, side: Bool) -> Array<T>:
  match a side:
    case ALeaf{value} _: ALeaf{add(value,mass)}
    case ANode{left,right} True{}:
      +half = U32.shr(width)
      ANode{edit_go(~T,~add,left,half,index,mass,U32.is_lt(index,U32.shr(half))),right}
    case ANode{left,right} False{}:
      +half = U32.shr(width)
      +next = U32.sub(index,half)
      ANode{left,edit_go(~T,~add,right,half,next,mass,U32.is_lt(next,U32.shr(half)))}

def address(+width: U32, +index: U32) -> U32:
  U32.and(index,U32.sub(width,1))

def left_of(+width: U32, +index: U32) -> Bool:
  U32.is_lt(address(width,index),U32.shr(width))

def edit_at(~T: Data, ~add: T -> T -> T, +index: U32, mass: T, sized: Array<T> & U32) -> Array<T>:
  (array,+width) = sized
  edit_go(~T,~add,array,width,address(width,index),mass,left_of(width,index))

def edit(~T: Data, ~add: T -> T -> T, +index: U32, mass: T, array: Array<T>) -> Array<T>:
  edit_at(~T,~add,index,mass,Array.size(T,array))

def Deposit(~T: Data, ~add: T -> T -> T, -array: Array<T>, +index: U32, +mass: T) -> Type:
  Sigma<&1,&1,Array<T>,edited => Sigma<&1,&1,T,old =>
    {Array.get(T,array,index) == (array,old) : Array<T> & T} &
    {Sweep.add_mass(~T,~add,index,mass,array) == edited : Array<T>} &
    {edit(~T,~add,index,mass,array) == edited : Array<T>}>>

# Guarantees: the production read returns the original table and its selected bin, and the deposit changes just that bin by applying add to its old value and the contribution.
# Why it matters: roof histograms and row convolutions can reason about a single coefficient update without unfolding the affine native array.
law codec_histogram_deposit_exact:
  for ~T: Data
  for ~add: T -> T -> T
  for +index: U32
  for +mass: T
  for array: Array<T>
  Deposit(~T,~add,array,index,mass)

# Guarantees: reading any address in a uniform native allocation returns the original table and its initial value.
# Why it matters: freshly allocated histogram slots contain zero and freshly allocated merge slots are open.
law codec_histogram_uniform_read:
  for -T: Data
  for +depth: Nat
  for +value: T
  for +index: U32
  {Array.get(T,Array.new(T,depth,value),index) == (Array.new(T,depth,value),value) : Array<T> & T}
