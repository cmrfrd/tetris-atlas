import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecArrayMassLaws.bend as Mass
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofSpanInsertLaws.bend as Insert
import ./CodecRoofSpanLaws.bend as Span
import ./CodecRoofSpanObservation.bend as Scan

# 158. Whole-table sums for certified roof span scans

# Guarantees: the weighted native span sum counts every slot contribution on a perfect table whose outside slots are open.
# Why it matters: a stage can be expressed as a whole-source observation even when the native scan skips padding.
law codec_roof_span_observes_whole:
  for ~C: Data
  for ~measure: Observe.Measure(~C)
  for ~project: Upper.Cursor -> Merge.Key
  for +context: C
  for +pass: Scan.Pass
  for table: Array<Merge.Slot>
  for +span: Merge.Span
  for +depth: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +perfect: Addr.AtDepth(Merge.Slot,depth,table)
  for +bounded: Span.Within(span,Insert.last_slot(depth))
  for +evidence: Insert.Invariant(table,span,0,Bits.word_range(depth))
  {Scan.observed_span(~C,~measure,~project,context,pass,span,table) ==
    Mass.total(~Merge.Slot,~Scan.observed_slot(~C,~measure,~project,context,pass),table) : Nat}
