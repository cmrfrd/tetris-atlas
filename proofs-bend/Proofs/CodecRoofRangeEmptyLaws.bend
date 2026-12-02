import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRangeModel.bend as Measure

# 439. Empty narrowed columns have no contributing layout

# Guarantees: an empty range option column gives both a zero native receipt and a zero weighted reference count at any fuel.
# Why it matters: the exact range leaf contract covers a vanished range without evaluating the charged scheduler.
law codec_roof_range_empty:
  for +prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +column: Nat
  for +limit: Nat
  for +cap: Nat
  for +depth: Nat
  for +fuel: Nat
  for +absent: {Masks.available(Measure.options(prefix,ones,zeros,column,limit)) == False{} : Bool}
  -options = Measure.options(prefix,ones,zeros,column,limit)
  {Range.measure(Measure.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth) ==
    Upper.Exact{Digits.NumberZero{}} : Upper.Receipt} &
  {Measure.physical(prefix,cap,options) == 0n : Nat}
