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
