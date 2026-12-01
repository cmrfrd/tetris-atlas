import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofUnionLaws.bend as Ref
import ./CodecWideSelectLaws.bend as Wide

# 111. Exact arithmetic for native roof row correction

# Guarantees: the native correction of exact canonical receipts returns the coefficient of the mixed-row class, with canonical digits.
# Why it matters: the three cases for a row must compose exactly even when the counter's weights are wider than a native integer.
law codec_roof_row_correct_native:
  for ~D: Data
  for ~classify: @+item: D -> Ref.RowClass
  for ~weight: @+item: D -> Nat
  for +quota: Nat
  for +items: +List<D>
  for +whole: Digits.Number
  for +empty: Digits.Number
  for +full: Digits.Number
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +total: Wide.Weight(1n+quota,11n,whole,Ref.total(~D,~weight,items))
  for +missing: Wide.Weight(1n+quota,11n,empty,Ref.class_mass(~D,~classify,~weight,Ref.Missing{},items))
  for +filled: Wide.Weight(1n+quota,11n,full,Ref.class_mass(~D,~classify,~weight,Ref.Filled{},items))
  {Bound.correct_at(1n+quota,Upper.Exact{whole},_ => Upper.Exact{empty},_ => Upper.Exact{full}) ==
    Upper.Exact{Digits.subtract_at(1n+quota,whole,Digits.add_at(1n+quota,empty,full),0n)} : Upper.Receipt} &
  Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,whole,Digits.add_at(1n+quota,empty,full),0n),
    Ref.class_mass(~D,~classify,~weight,Ref.Mixed{},items))

def Sound(+base: Nat,+count: Nat,receipt: Upper.Receipt) -> Data:
  match receipt:
    case Upper.Exact{number}: Wide.Weight(base,11n,number,count)
    case _: Unit

def Corrected(+base: Nat,+kept: Nat,whole: Upper.Receipt,empty: Upper.Receipt,full: Upper.Receipt,-result: Upper.Receipt) -> Type:
  match whole empty full:
    case Upper.Deferred{} _ _: {result == Upper.Deferred{} : Upper.Receipt}
    case Upper.Unsupported{} _ _: {result == Upper.Unsupported{} : Upper.Receipt}
    case Upper.Exact{_} Upper.Deferred{} _: {result == Upper.Deferred{} : Upper.Receipt}
    case Upper.Exact{_} Upper.Unsupported{} _: {result == Upper.Unsupported{} : Upper.Receipt}
    case Upper.Exact{_} Upper.Exact{_} Upper.Deferred{}: {result == Upper.Deferred{} : Upper.Receipt}
    case Upper.Exact{_} Upper.Exact{_} Upper.Unsupported{}: {result == Upper.Unsupported{} : Upper.Receipt}
    case Upper.Exact{_} Upper.Exact{_} Upper.Exact{_}:
      Sigma<&1,&1,Digits.Number,n => {result == Upper.Exact{n} : Upper.Receipt} & Wide.Weight(base,11n,n,kept)>

# Guarantees: disjoint empty, full and mixed counts can be reunited at a correction step. The first non-exact receipt propagates.
# Why it matters: the recurrence can use any verified physical partition and share the native arithmetic proof.
law codec_roof_partitioned_correction:
  for +quota: Nat
  for +kept: Nat
  for +miss: Nat
  for +fill: Nat
  for +count: Nat
  for +whole: Upper.Receipt
  for +empty: Upper.Receipt
  for +full: Upper.Receipt
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for partition: {count == Nat.add(kept,Nat.add(miss,fill)) : Nat}
  for total: Sound(1n+quota,count,whole)
  for missing: Sound(1n+quota,miss,empty)
  for filled: Sound(1n+quota,fill,full)
  Corrected(1n+quota,kept,whole,empty,full,Bound.correct_at(1n+quota,whole,_ => empty,_ => full))

# Guarantees: a correction propagates its first non-exact child receipt. With three sound exact children it returns the exact canonical mixed-row count.
# Why it matters: the recursive row correction can combine completed children without treating a budget deferral or unsupported query as a count.
law codec_roof_row_correct_receipt:
  for ~D: Data
  for ~classify: @+item: D -> Ref.RowClass
  for ~weight: @+item: D -> Nat
  for +quota: Nat
  for +items: +List<D>
  for +whole: Upper.Receipt
  for +empty: Upper.Receipt
  for +full: Upper.Receipt
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for total: Sound(1n+quota,Ref.total(~D,~weight,items),whole)
  for missing: Sound(1n+quota,Ref.class_mass(~D,~classify,~weight,Ref.Missing{},items),empty)
  for filled: Sound(1n+quota,Ref.class_mass(~D,~classify,~weight,Ref.Filled{},items),full)
  Corrected(1n+quota,Ref.class_mass(~D,~classify,~weight,Ref.Mixed{},items),whole,empty,full,
    Bound.correct_at(1n+quota,whole,_ => empty,_ => full))
