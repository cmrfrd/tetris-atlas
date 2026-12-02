import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofChargeReferenceLaws.bend as Ref
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofRangeMasksLaws.bend as Masks
import ./CodecRoofRangeModel.bend as Model

# 437. Native value of a range leaf

# Guarantees: when every narrowed column has an option, the actual charged range leaf returns its exact weighted value.
# Why it matters: the native scheduler and lower join count the same range population as the row-correction model.
law codec_roof_range_measure_value:
  for ~mass: Digits.Number -> Nat
  for ~scale: Ref.ExactScale(~mass)
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~merge: Scatter.Additive(~mass,~Weights.native_add(0n))
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for ~zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for ~one: {mass(Digits.single(1n)) == 1n : Nat}
  for ~prefix: +List<Bool>
  for ~ones: U32
  for ~zeros: U32
  for ~column: Nat
  for ~limit: Nat
  for ~cap: Nat
  for ~depth: Nat
  for ~fuel: Nat
  for ~scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for legal: {Masks.available(Model.options(prefix,ones,zeros,column,limit)) == True{} : Bool}
  Budget.ResultValue(~mass,Model.physical(prefix,cap,Model.options(prefix,ones,zeros,column,limit)),
    Range.measure(Model.context(prefix,cap,fuel,column,limit),Bound.Restriction{ones,zeros},depth))
