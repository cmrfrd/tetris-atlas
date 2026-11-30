import Base
import ../Tetris/CodecPacked.bend as Pack
import ./Bits.bend as Bits
import ./CodecHistogramLaws.bend as Hist

# 114. Exact small-table addressing

def width(depth: Nat) -> U32:
  match depth:
    case 0n: 1
    case 1n+k: U32.shl(width(k))

def chosen(+depth: Nat, +size: U32, +slot: U32, side: Bool) -> Nat:
  match depth side:
    case 0n _: 0n
    case 1n+k True{}:
      +half = U32.shr(size)
      chosen(k,half,slot,U32.is_lt(slot,U32.shr(half)))
    case 1n+k False{}:
      +half = U32.shr(size)
      +rest = U32.sub(slot,half)
      Nat.add(Bits.word_range(k),chosen(k,half,rest,U32.is_lt(rest,U32.shr(half))))

def route(+depth: Nat,+idx: Nat) -> Nat:
  +size = width(depth)
  +at = U32.from_nat(idx)
  chosen(depth,size,Hist.address(size,at),Hist.left_of(size,at))

def allocated(_: Nat, +slots: Nat) -> Bool:
  +depth = Pack.slot_depth(slots)
  Bool.and(Nat.is_le(depth,8n),Nat.is_le(slots,Bits.word_range(depth)))

# Guarantees: for every in-range index at a perfect tree depth up to eight, the native mask and descent select exactly that logical position.
# Why it matters: the bounded roof histograms and coefficient tables can use the array address without aliasing a different bin.
law codec_histogram_small_address:
  for +depth: Nat
  for +slot: Nat
  for depth_ok: {Nat.is_le(depth,8n) == True{} : Bool}
  for slot_ok: {Nat.is_le(1n+slot,Bits.word_range(depth)) == True{} : Bool}
  {route(depth,slot) == slot : Nat}

# Guarantees: for up to 201 requested slots, the production depth fits eight and the resulting perfect tree has at least the requested capacity.
# Why it matters: this covers the 142-slot upper histogram and the 201-slot 10×20 coefficient table.
law codec_histogram_small_allocation:
  for +slots: Nat
  for lower: {Nat.is_le(1n+slots,202n) == True{} : Bool}
  {Bool.and(Nat.is_le(Pack.slot_depth(slots),8n),Nat.is_le(slots,Bits.word_range(Pack.slot_depth(slots)))) == True{} : Bool}

def perfect(-T: Type, depth: Nat, a: Array<T>) -> Bool:
  match depth a:
    case 0n ALeaf{_}: True{}
    case 1n++k ANode{left,right}: Bool.and(perfect(T,k,left),perfect(T,k,right))
    case _ _: False{}

# Guarantees: the actual array allocator builds a perfect tree of the requested depth.
# Why it matters: the geometry assumed by the address proof holds on newly allocated coefficient tables.
law codec_histogram_new_perfect:
  for -T: Data
  for +depth: Nat
  for +value: T
  {perfect(T,depth,Array.new(T,depth,value)) == True{} : Bool}

# Guarantees: the native array size on a freshly allocated tree returns that tree and its proof-model width.
# Why it matters: the root size used by the native address mask agrees with the proved depth calculation.
law codec_histogram_new_width:
  for -T: Data
  for +depth: Nat
  for +value: T
  {Array.size(T,Array.new(T,depth,value)) == (Array.new(T,depth,value),width(depth)) : Array<T> & U32}
