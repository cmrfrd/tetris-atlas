import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofLayoutLaws.bend as Layout
import ./CodecRoofSpanLaws.bend as Span
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdateLaws.bend as Update
import ./Bits.bend as Bits

# 118. Open slots outside the native occupied span

def OpenAt(-table: Array<Merge.Slot>,+read: U32) -> Data:
  {Array.get(Merge.Slot,table,read) == (table,Merge.Open{}) : Array<Merge.Slot> & Merge.Slot}

def included(span: Merge.Span,+at: Nat) -> Bool:
  match span:
    case Merge.NoneUsed{}: False{}
    case Merge.Covered{first,last}: Bool.and(Nat.is_le(first,at),Nat.is_le(at,last))

def Outside(+span: Merge.Span,+read: U32) -> Data:
  {included(span,U32.to_nat(read)) == False{} : Bool}


def OpenInLayer(+read: U32, layer: Merge.Layer) -> Type:
  Merge.Layer{table,_,+span} = layer
  Outside(span,read) -> OpenAt(table,read)

def OpenOnSuccess(+read: U32, result: Maybe<&1,Merge.Layer>) -> Type:
  match result:
    case None{}: Unit
    case Some{layer}: OpenInLayer(read,layer)

# Guarantees: an in-range slot outside the new span still reads open after a successful insertion.
# Why it matters: extending the span retains the old open-read witness at every newly skipped address.
law codec_roof_span_place_open:
  for table: Array<Merge.Slot>
  for +depth: Nat
  for +write: U32
  for +read: U32
  for +used: Nat
  for +bins: Nat
  for +limit: Nat
  for +bin_limit: Nat
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for +span: Merge.Span
  for +last: Nat
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for write_ok: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool}
  for read_ok: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for last_ok: {Nat.is_le(U32.to_nat(write),last) == True{} : Bool}
  for within: Span.Within(span,last)
  for width_ok: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32}
  for shape: Addr.AtDepth(Merge.Slot,depth,table)
  for previous: Outside(span,read) -> OpenAt(table,read)
  OpenOnSuccess(read,Merge.place(table,write,used,bins,limit,bin_limit,key,weights,span))


# Guarantees: replacing a covered coefficient entry preserves reads of open slots outside the span.
# Why it matters: updating an existing key cannot create work in the skipped ranges.
law codec_roof_span_replace_open:
  for table: Array<Merge.Slot>
  for +depth: Nat
  for +write: U32
  for +read: U32
  for +used: Nat
  for +bins: Nat
  for +bin_limit: Nat
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for +span: Merge.Span
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for write_ok: {Nat.is_lt(U32.to_nat(write),Bits.word_range(depth)) == True{} : Bool}
  for read_ok: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for within: Span.Contains(span,U32.to_nat(write))
  for width_ok: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32}
  for shape: Addr.AtDepth(Merge.Slot,depth,table)
  for previous: Outside(span,read) -> OpenAt(table,read)
  OpenOnSuccess(read,Merge.replace_weights(write,table,used,bins,bin_limit,key,weights,span))


# Guarantees: every read from a fresh merge layer observes an open slot.
# Why it matters: fresh destination layers begin with a valid empty span.
law codec_roof_span_fresh_open:
  for +layout: Merge.Layout
  for +read: U32
  OpenAt(Span.table(Merge.fresh(layout)),read)

# Guarantees: the actual seeded layer reads open at any in-range address outside its singleton span.
# Why it matters: the first source layer satisfies the same open-read property as later insertions.
law codec_roof_span_seed_open:
  for +depth: Nat
  for +bins: Nat
  for +read: U32
  for +key: Merge.Key
  for +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for read_ok: Layout.InRange(Merge.layout_limited(depth,bins),read)
  OpenInLayer(read,Merge.seeded_layer(Merge.layout_limited(depth,bins),key))

# Guarantees: any observed occupied slot must be covered by the span when all outside observations are open.
# Why it matters: the replacement case can obtain its coverage premise from the actual probe read.
law codec_roof_span_used_covered:
  for -table: Array<Merge.Slot>
  for +span: Merge.Span
  for +at: U32
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for +size: Nat
  for observed: {Array.get(Merge.Slot,table,at) == (table,Merge.Used{key,weights,size}) : Array<Merge.Slot> & Merge.Slot}
  for previous: Outside(span,at) -> OpenAt(table,at)
  Span.Contains(span,U32.to_nat(at))
