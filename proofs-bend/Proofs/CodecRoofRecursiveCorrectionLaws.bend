import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofCount.bend as Native
import ../Tetris/CodecRoofBound.bend as Bound
import ./CodecRoofCorrectionLaws.bend as Correction

# 253. Recursive row correction from partition and leaf contracts

def Count(~D: Data) -> Type:
  @+context: D -> @+rows: Nat -> @+ones: U32 -> @+zeros: U32 -> Nat

def Partition(~D: Data,~count: Count(~D)) -> Type:
  @+context: D -> @+row: Nat -> @+ones: U32 -> @+zeros: U32 ->
    @+within: {Nat.is_le(1n+row,7n) == True{} : Bool} ->
    {count(context,row,ones,zeros) == Nat.add(count(context,1n+row,ones,zeros),
      Nat.add(count(context,row,ones,U32.or(zeros,U32.shln(1,row))),
        count(context,row,U32.or(ones,U32.shln(1,row)),zeros))) : Nat}

def EmptyImpossible(~D: Data,~count: Count(~D),~known: @+context: D -> Bound.Restriction,+context: D) -> Type:
  @+row: Nat -> @+ones: U32 -> @+zeros: U32 ->
    @+within: {Nat.is_le(1n+row,7n) == True{} : Bool} ->
    @+closed: {Bound.row_open(seen_ones(known(context)),row) == False{} : Bool} ->
    {count(context,row,ones,U32.or(zeros,U32.shln(1,row))) == 0n : Nat}

def FullImpossible(~D: Data,~count: Count(~D),~known: @+context: D -> Bound.Restriction,+context: D) -> Type:
  @+row: Nat -> @+ones: U32 -> @+zeros: U32 ->
    @+within: {Nat.is_le(1n+row,7n) == True{} : Bool} ->
    @+closed: {Bound.row_open(seen_zeros(known(context)),row) == False{} : Bool} ->
    {count(context,row,U32.or(ones,U32.shln(1,row)),zeros) == 0n : Nat}

def seen_ones(known: Bound.Restriction) -> U32:
  Bound.Restriction{ones,_} = known
  ones

def seen_zeros(known: Bound.Restriction) -> U32:
  Bound.Restriction{_,zeros} = known
  zeros

def LeafSound(~D: Data,~count: Count(~D),~leaf: Bound.RowLeaf(~D),+quota: Nat,+context: D) -> Type:
  @+ones: U32 -> @+zeros: U32 -> @+fixed: Nat ->
    Correction.Sound(1n+quota,count(context,0n,ones,zeros),leaf(context,Bound.Restriction{ones,zeros},Bound.depth_for(fixed)))

# Guarantees: every exact receipt returned by the production recursive row traversal has the model's count for the same forced masks and mixed rows.
# Why it matters: one leaf correctness contract and a disjoint row partition suffice for all correction depths, including cuts and skipped uniform children.
law codec_roof_recursive_correction_sound:
  for ~D: Data
  for ~leaf: Bound.RowLeaf(~D)
  for ~count: Count(~D)
  for ~known: @+context: D -> Bound.Restriction
  for ~partition: Partition(~D,~count)
  for ~quota: Nat
  for ~context: D
  for ~empty_zero: EmptyImpossible(~D,~count,~known,context)
  for ~full_zero: FullImpossible(~D,~count,~known,context)
  for ~leaf_sound: LeafSound(~D,~count,~leaf,quota,context)
  for +rows: Nat
  for +ones: U32
  for +zeros: U32
  for +fixed: Nat
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +within: {Nat.is_le(rows,7n) == True{} : Bool}
  Correction.Sound(1n+quota,count(context,rows,ones,zeros),
    Bound.correct_rows(~D,~leaf,context,1n+quota,rows,known(context),ones,zeros,fixed))


# Guarantees: the quota passed to row correction selects the same radix as ordinary digit arithmetic.
# Why it matters: the native induction can use a positive radix without re-expanding the fixed wide constant.
law codec_roof_correction_radix:
  for +upper: Nat
  for +lower: Nat
  {Digits.radix_at(upper,lower) == 1n+Bound.correction_quota(upper,lower) : Nat}

# Guarantees: the native seven-row correction satisfies the count model with its actual relaxed leaf callback and prefix guards.
# Why it matters: the remaining obligations concern the physical partition and relaxed counting leaves.
law codec_roof_corrected_fixed_sound:
  for ~count: Count(~Bound.RowQuery)
  for ~partition: Partition(~Bound.RowQuery,~count)
  for ~quota: Nat
  for ~key: Catalog.Key
  for ~fixed: +List<Native.Fixed>
  for ~cap: Nat
  for ~fuel: Nat
  for ~empty_zero: EmptyImpossible(~Bound.RowQuery,~count,~Bound.row_known,Bound.RowQuery{key,fixed,cap,fuel})
  for ~full_zero: FullImpossible(~Bound.RowQuery,~count,~Bound.row_known,Bound.RowQuery{key,fixed,cap,fuel})
  for ~leaf_sound: LeafSound(~Bound.RowQuery,~count,~Bound.row_leaf,quota,Bound.RowQuery{key,fixed,cap,fuel})
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Correction.Sound(1n+quota,count(Bound.RowQuery{key,fixed,cap,fuel},7n,0,0),Bound.corrected_fixed(quota,key,fixed,cap,fuel))
