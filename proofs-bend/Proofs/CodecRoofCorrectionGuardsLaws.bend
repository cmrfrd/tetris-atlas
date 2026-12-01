import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofCorrectionLaws.bend as Step
import ./CodecRoofRecursiveCorrectionLaws.bend as Rows

# 254. Prefix conflicts in forced row scans

def clear(left: U32,right: U32) -> Bool:
  U32.is_zero(U32.and(left,right))

def allowed(fixed: +List<Count.Fixed>,+required: U32,+forbidden: U32) -> Bool:
  List.all(&2,+List<Upper.Byte>,Upper.nonempty,Bound.columns(fixed,required,forbidden))

def Compatible(+required: U32,+forbidden: U32,known: Bound.Restriction) -> Type:
  Bound.Restriction{ones,zeros} = known
  {clear(ones,forbidden) == True{} : Bool} & {clear(required,zeros) == True{} : Bool}

def Conflict(+required: U32,+forbidden: U32,known: Bound.Restriction) -> Data:
  Bound.Restriction{ones,zeros} = known
  Either<&2,&2,{clear(ones,forbidden) == False{} : Bool},{clear(required,zeros) == False{} : Bool}>

# Guarantees: if every restricted column has an option, the restrictions agree with all occupied and empty cells fixed by the prefix.
# Why it matters: a conflict with either aggregate prefix mask is a proof of an empty scan.
law codec_roof_forced_options_compatible:
  for +fixed: +List<Count.Fixed>
  for +required: U32
  for +forbidden: U32
  for ready: {allowed(fixed,required,forbidden) == True{} : Bool}
  Compatible(required,forbidden,Bound.known_rows(fixed,0,0))

# Guarantees: forcing an empty row that already contains a fixed occupied cell returns exact zero, under any other forced masks and budget.
# Why it matters: the skipped empty child has the same result as measuring its conflicting schedule.
law codec_roof_blocked_empty_measure:
  for +key: Catalog.Key
  for +fixed: +List<Count.Fixed>
  for +required: U32
  for +forbidden: U32
  for +row: Nat
  for +depth: Nat
  for +cap: Nat
  for +fuel: Nat
  for closed: {Bound.row_open(Rows.seen_ones(Bound.known_rows(fixed,0,0)),row) == False{} : Bool}
  {Bound.measure(key,fixed,Bound.Restriction{required,U32.or(forbidden,U32.shln(1,row))},depth,cap,fuel) ==
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}

# Guarantees: forcing a full row that already contains a fixed empty cell returns exact zero, under any other forced masks and budget.
# Why it matters: the skipped full child has the same result as measuring its conflicting schedule.
law codec_roof_blocked_full_measure:
  for +key: Catalog.Key
  for +fixed: +List<Count.Fixed>
  for +required: U32
  for +forbidden: U32
  for +row: Nat
  for +depth: Nat
  for +cap: Nat
  for +fuel: Nat
  for closed: {Bound.row_open(Rows.seen_zeros(Bound.known_rows(fixed,0,0)),row) == False{} : Bool}
  {Bound.measure(key,fixed,Bound.Restriction{U32.or(required,U32.shln(1,row)),forbidden},depth,cap,fuel) ==
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}


# Guarantees: any conflict between the prefix masks and forced rows persists through the entire native row-correction subtree and gives exact zero.
# Why it matters: a skipped branch would return zero even if the evaluator tried every remaining row, at any fuel value.
law codec_roof_conflicting_correction_zero:
  for +context: Bound.RowQuery
  for +base: Nat
  for +rows: Nat
  for +required: U32
  for +forbidden: U32
  for +fixed_rows: Nat
  for +conflict: Conflict(required,forbidden,Bound.row_known(context))
  {Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,rows,Bound.row_known(context),required,forbidden,fixed_rows) ==
    Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}


def ZeroLeaf(~leaf: Bound.RowLeaf(~Bound.RowQuery)) -> Type:
  @+query: Bound.RowQuery -> @+required: U32 -> @+forbidden: U32 -> @+depth: Nat -> Conflict(required,forbidden,Bound.row_known(query)) ->
    {leaf(query,Bound.Restriction{required,forbidden},depth) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}

# Guarantees: incompatible forced rows make the charged production leaf return exact zero.
# Why it matters: row correction may skip these logically empty branches without searching them.
law codec_roof_charged_conflicting_leaf_zero:
  ZeroLeaf(~Bound.charged_leaf)

# Guarantees: canonical leaf counts and a disjoint row partition compose through the same correction traversal for either scanner.
# Why it matters: a leaf implementation with the zero guard can reuse the checked inclusion-exclusion proof.
law codec_roof_corrected_with_leaf_counts:
  for ~leaf: Bound.RowLeaf(~Bound.RowQuery)
  for ~zero_leaf: ZeroLeaf(~leaf)
  for ~count: Rows.Count(~Bound.RowQuery)
  for ~partition: Rows.Partition(~Bound.RowQuery,~count)
  for ~quota: Nat
  for ~key: Catalog.Key
  for ~fixed: +List<Count.Fixed>
  for ~cap: Nat
  for ~fuel: Nat
  for ~leaf_sound: Rows.LeafSound(~Bound.RowQuery,~count,~leaf,quota,Bound.RowQuery{key,fixed,cap,fuel})
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Step.Sound(1n+quota,count(Bound.RowQuery{key,fixed,cap,fuel},7n,0,0),
    Bound.corrected_fixed_with(~leaf,quota,key,fixed,cap,fuel))

# Guarantees: with checked relaxed leaf counts and a disjoint physical row partition, every exact result from production correction has the canonical count.
# Why it matters: prefix-pruned children need no additional assumptions once the leaf and partition contracts hold.
law codec_roof_corrected_from_leaf_counts:
  for ~count: Rows.Count(~Bound.RowQuery)
  for ~partition: Rows.Partition(~Bound.RowQuery,~count)
  for ~quota: Nat
  for ~key: Catalog.Key
  for ~fixed: +List<Count.Fixed>
  for ~cap: Nat
  for ~fuel: Nat
  for ~leaf_sound: Rows.LeafSound(~Bound.RowQuery,~count,~Bound.row_leaf,quota,Bound.RowQuery{key,fixed,cap,fuel})
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  Step.Sound(1n+quota,count(Bound.RowQuery{key,fixed,cap,fuel},7n,0,0),Bound.corrected_fixed(quota,key,fixed,cap,fuel))
