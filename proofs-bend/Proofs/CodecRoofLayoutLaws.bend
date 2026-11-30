import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Bits.bend as Bits

# 117. Merge layout and native probe addresses

def mask(plan: Merge.Layout) -> U32:
  Merge.Layout{_,_,_,_,value} = plan
  value

def slots(plan: Merge.Layout) -> Nat:
  Merge.Layout{_,value,_,_,_} = plan
  value

def InRange(plan: Merge.Layout, at: U32) -> Type:
  {Nat.is_lt(U32.to_nat(at),slots(plan)) == True{} : Bool}

# Guarantees: the merge layout advertises exactly the capacity of its freshly allocated array.
# Why it matters: a numeric probe bound therefore gives a physical array bound.
law codec_roof_merge_layout_width:
  for +depth: Nat
  for bins: Nat
  for fits: {Nat.is_le(depth,31n) == True{} : Bool}
  {slots(Merge.layout_limited(depth,bins)) == Bits.word_range(depth) : Nat}

# Guarantees: the merge layout stores exactly the low-bit address mask for its depth.
# Why it matters: seed and collision probes cannot address outside the merge layer.
law codec_roof_merge_layout_mask:
  for +depth: Nat
  for +bins: Nat
  for +fits: {Nat.is_le(depth,31n) == True{} : Bool}
  {mask(Merge.layout_limited(depth,bins)) == U32{Cells.low_mask(32n,depth)} : U32}

# Guarantees: the native seed and offer calculation always selects an in-range slot.
# Why it matters: the initial layer and each insertion start at a valid physical address.
law codec_roof_merge_seed_in_range:
  for +depth: Nat
  for +bins: Nat
  for +key: Merge.Key
  for fits: {Nat.is_le(depth,31n) == True{} : Bool}
  InRange(Merge.layout_limited(depth,bins),Merge.seed_slot(Merge.layout_limited(depth,bins),key))

# Guarantees: the native collision probe stays in range after every increment and wrap.
# Why it matters: range is inductive through the actual insertion loop.
law codec_roof_merge_next_in_range:
  for +depth: Nat
  for +bins: Nat
  for +at: U32
  for fits: {Nat.is_le(depth,31n) == True{} : Bool}
  InRange(Merge.layout_limited(depth,bins),Merge.next_slot(Merge.layout_limited(depth,bins),at))
