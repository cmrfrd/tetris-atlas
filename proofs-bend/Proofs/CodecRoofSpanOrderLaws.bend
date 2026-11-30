import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Bits.bend as Bits
import ./CodecArrayAddressLaws.bend as Address
import ./CodecRoofSpanLaws.bend as Span

# 157. Exact ordered source lists for roof span scans

def linear(entries: +List<Merge.Slot>) -> List<Merge.Slot>:
  match entries:
    case Nil{}: []
    case Con{head,tail}: Con{head,linear(tail)}

def OrderedSlots(-table: Array<Merge.Slot>,+depth: Nat) -> Type:
  Sigma<&1,&1,+List<Merge.Slot>,entries =>
    {linear(entries) == Array.to_list(~Merge.Slot,table) : List<Merge.Slot>} &
    {List.length(&2,Merge.Slot,entries) == Bits.word_range(depth) : Nat} &
    Span.Reads(table,0,entries)>

# Guarantees: a perfect table has one ordered source list of exactly its capacity, with a native read witness for each entry.
# Why it matters: the whole-table sum and the occupied span can be compared using the same entries.
law codec_roof_ordered_slots:
  for table: Array<Merge.Slot>
  for +depth: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +perfect: Address.AtDepth(Merge.Slot,depth,table)
  OrderedSlots(table,depth)
