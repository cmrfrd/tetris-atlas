import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecPacked.bend as Pack
import ./Bits.bend as Bits
import ./CodecHistogramLaws.bend as Hist
import ./CodecArrayUpdateLaws.bend as Update

# 114. Exact array addressing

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
  for +depth_ok: {Nat.is_le(depth,8n) == True{} : Bool}
  for +slot_ok: {Nat.is_le(1n+slot,Bits.word_range(depth)) == True{} : Bool}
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

def native_route(+depth: Nat, +raw: U32) -> Nat:
  +size = width(depth)
  chosen(depth,size,Hist.address(size,raw),Hist.left_of(size,raw))

def AtDepth(-T: Type, depth: Nat, a: Array<T>) -> Data:
  match depth a:
    case 0n ALeaf{_}: Unit
    case 1n++k ANode{left,right}: Sigma<&2,&2,AtDepth(T,k,left), _ => AtDepth(T,k,right)>
    case _ _: Empty

# Guarantees: native masking and descent select exactly the masked numeric position through depth 31, and that position is in range.
# Why it matters: the proof covers every supported merge-table depth and every 32-bit input address.
law codec_array_masked_position_exact:
  for +depth: Nat
  for +raw: U32
  for +fits: {Nat.is_le(depth,31n) == True{} : Bool}
  {native_route(depth,raw) == U32.to_nat(Hist.address(width(depth),raw)) : Nat} &
  {Nat.is_lt(U32.to_nat(Hist.address(width(depth),raw)),Bits.word_range(depth)) == True{} : Bool}

# Guarantees: when an unsigned address fits the tree capacity, native descent selects exactly its numeric position.
# Why it matters: the wrap mask can be removed from the proof for an already in-range address.
law codec_array_position_exact:
  for +depth: Nat
  for +raw: U32
  for +fits: {Nat.is_le(depth,31n) == True{} : Bool}
  for within: {Nat.is_lt(U32.to_nat(raw),Bits.word_range(depth)) == True{} : Bool}
  {native_route(depth,raw) == U32.to_nat(raw) : Nat}

# Guarantees: on a perfect tree, two in-range native addresses routed to the same leaf have equal numeric indices.
# Why it matters: distinct in-range reads cannot observe each other's writes.
law codec_array_same_leaf_indices:
  for -T: Data
  for +depth: Nat
  for a: Array<T>
  for +left: U32
  for +right: U32
  for +supported: {Nat.is_le(depth,31n) == True{} : Bool}
  for left_fit: {Nat.is_lt(U32.to_nat(left),Bits.word_range(depth)) == True{} : Bool}
  for right_fit: {Nat.is_lt(U32.to_nat(right),Bits.word_range(depth)) == True{} : Bool}
  for perfect: AtDepth(T,depth,a)
  for same: {Update.matches(T,a,width(depth),left,right) == True{} : Bool}
  {U32.to_nat(left) == U32.to_nat(right) : Nat}

# Guarantees: the native allocator supplies the perfect-tree depth witness.
# Why it matters: the same-leaf law can be applied to newly initialized tables.
law codec_array_allocate_depth:
  for -T: Data
  for +depth: Nat
  for +value: T
  AtDepth(T,depth,Array.new(T,depth,value))

# Guarantees: a perfect tree's native width matches the width used by the route proof.
# Why it matters: the read-after-write laws use the width recovered from the table.
law codec_array_depth_width:
  for -T: Type
  for +depth: Nat
  for a: Array<T>
  for perfect: AtDepth(T,depth,a)
  {Update.extent(T,a) == width(depth) : U32}

# Guarantees: a native set preserves the perfect-tree depth of the table.
# Why it matters: inserting a merge key preserves the shape required by the numeric position law.
law codec_array_set_preserves_depth:
  for ~T: Data
  for +depth: Nat
  for table: Array<T>
  for +index: U32
  for +value: T
  for valid: AtDepth(T,depth,table)
  AtDepth(T,depth,Array.set(T,table,index,value))

# Guarantees: a native histogram deposit preserves the perfect-tree depth of the table.
# Why it matters: the same address contract applies after every coefficient transfer.
law codec_array_deposit_preserves_depth:
  for ~T: Data
  for ~add: T -> T -> T
  for +depth: Nat
  for table: Array<T>
  for +index: U32
  for +value: T
  for valid: AtDepth(T,depth,table)
  AtDepth(T,depth,Sweep.add_mass(~T,~add,index,value,table))

# Guarantees: native unsigned comparison agrees with comparison of the decoded natural numbers.
# Why it matters: numeric address proofs can be used for both native equality and native ordering.
law codec_array_u32_order_exact:
  for +left: U32
  for +right: U32
  {U32.cmp(left,right) == Nat.cmp(U32.to_nat(left),U32.to_nat(right)) : Cmp}
