import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanWriteLaws.bend as Write
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayUpdateLaws.bend as Update
import ./Bits.bend as Bits

# 119. Open reads through bounded merge insertion

def Fits(+depth: Nat,+at: U32) -> Data:
  {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool}

def last_slot(+depth: Nat) -> Nat:
  Nat.sub(Bits.word_range(depth),1n)

def Skipped(-table: Array<Merge.Slot>, +at: U32, inside: Bool) -> Data:
  match inside:
    case True{}: Unit
    case False{}: Write.OpenAt(table,at)

def Invariant(-table: Array<Merge.Slot>, +span: Merge.Span, +at: U32, count: Nat) -> Data:
  match count:
    case 0n: Unit
    case 1n+k:
      Sigma<&2,&2,Skipped(table,at,Write.included(span,U32.to_nat(at))),
        _ => Invariant(table,span,U32.add(at,1),k)>

def Bounded(+depth: Nat, result: Maybe<&1,Merge.Layer>) -> Data:
  match result:
    case None{}: Unit
    case Some{Merge.Layer{table,_,span}}:
      Sigma<&2,&2,Addr.AtDepth(Merge.Slot,depth,table),_ => Span.Within(span,last_slot(depth))>

# Guarantees: every outside read in a requested range of the native fresh layer observes an open slot.
# Why it matters: new destination layers have a reusable certificate for their whole table.
law codec_roof_span_fresh_certificate:
  for +layout: Merge.Layout
  for +at: U32
  for +count: Nat
  Invariant(Span.table(Merge.fresh(layout)),Merge.NoneUsed{},at,count)

# Guarantees: a successful native insertion preserves the open-read contract at any in-range address outside the returned span.
# Why it matters: this covers the entire probe loop, including collisions, joins, empty slots and exhausted work.
law codec_roof_merge_insert_open:
  for ~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>
  for left: Nat
  for table: Array<Merge.Slot>
  for +depth: Nat
  for +span: Merge.Span
  for +sizes: Merge.Sizes
  for +at: U32
  for +read: U32
  for +bins: Nat
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for at_ok: Fits(depth,at)
  for read_ok: Fits(depth,read)
  for within: Span.Within(span,last_slot(depth))
  for shape: Addr.AtDepth(Merge.Slot,depth,table)
  for width: {Update.extent(Merge.Slot,table) == Addr.width(depth) : U32}
  for evidence: Invariant(table,span,0,Bits.word_range(depth))
  Write.OpenOnSuccess(read,Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{table,sizes,span}))

def seed_span(+plan: Merge.Layout,+key: Merge.Key) -> Merge.Span:
  +at = U32.to_nat(Merge.seed_slot(plan,key))
  Merge.Covered{at,at}

# Guarantees: the production seed establishes the array shape, span bounds and outside-open reads over the full table.
# Why it matters: the source layer starts with the same reusable certificate as later layers.
law codec_roof_merge_seed_certificate:
  for +depth: Nat
  for +bins: Nat
  for +key: Merge.Key
  for +depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  Bounded(depth,Some{Merge.seeded_layer(Merge.layout_limited(depth,bins),key)}) &
    Invariant(Span.table(Merge.seeded_layer(Merge.layout_limited(depth,bins),key)),
    seed_span(Merge.layout_limited(depth,bins),key),0,Bits.word_range(depth))

# Guarantees: a successful native insertion preserves array shape, span bounds and the whole outside-open certificate.
# Why it matters: every successful probe can reuse the entire result as the input certificate for the next operation.
law codec_roof_merge_insert_certificate:
  for ~join: +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>
  for +left: Nat
  for source: Array<Merge.Slot>
  for +source_span: Merge.Span
  for +sizes: Merge.Sizes
  for +at: U32
  for +depth: Nat
  for +bins: Nat
  for +key: Merge.Key
  for +weights: +List<Weights.Bin>
  for -target: Array<Merge.Slot>
  for +target_span: Merge.Span
  for +target_sizes: Merge.Sizes
  for depth_ok: {Nat.is_le(depth,31n) == True{} : Bool}
  for at_ok: Fits(depth,at)
  for within: Span.Within(source_span,last_slot(depth))
  for shape: Addr.AtDepth(Merge.Slot,depth,source)
  for width: {Update.extent(Merge.Slot,source) == Addr.width(depth) : U32}
  for evidence: Invariant(source,source_span,0,Bits.word_range(depth))
  for succeeded: {Merge.insert_with(~join,left,at,Merge.layout_limited(depth,bins),key,weights,Merge.Layer{source,sizes,source_span}) ==
    Some{Merge.Layer{target,target_sizes,target_span}} : Maybe<&1,Merge.Layer>}
  Bounded(depth,Some{Merge.Layer{target,target_sizes,target_span}}) &
    Invariant(target,target_span,0,Bits.word_range(depth))
