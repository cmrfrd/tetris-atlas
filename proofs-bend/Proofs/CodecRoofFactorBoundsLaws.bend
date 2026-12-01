import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofBandDigitsLaws.bend as Normal
import ../Tetris/CodecRoofCount.bend as Count

# 268. Magnitudes of native lower-row weights

def Weights(+limit: Nat,terms: +List<Count.Term>) -> Data:
  match terms:
    case Nil{}: Unit
    case Con{Count.Term{_,weight},tail}:
      Sigma<&2,&2,{Nat.is_le(weight,limit) == True{} : Bool},_ => Weights(limit,tail)>

# Guarantees: every native row factor with at most thirteen available columns has weight at most 1,716.
# Why it matters: every scale in the 10-column lower coefficient sweep fits the native multiplier and the digit radix.
law codec_roof_row_factor_weight_bounded:
  for +columns: +List<Count.Fixed>
  for +row: Nat
  for +width: Nat
  for fits: {Nat.is_le(List.length(&2,Count.Fixed,columns),13n) == True{} : Bool}
  Weights(1716n,Count.factor(width,Count.row_at(columns,row)))

# Guarantees: scaling a normalized number by any native lower-row weight preserves digit normalization at the configured radix.
# Why it matters: the coefficient sweep can discharge its scale premise using the row factor bound.
law codec_roof_native_row_scale_normal:
  for +factor: Nat
  for +value: Digits.Number
  for small: {Nat.is_le(factor,1716n) == True{} : Bool}
  for ready: Normal.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),value)
  Normal.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.scale_weight(factor,value))

# Guarantees: the native scale entry represents exact natural multiplication at the configured radix.
# Why it matters: the lower-band value proof can use the production operation directly.
law codec_roof_native_scale_value:
  for +factor: Nat
  for +value: Digits.Number
  {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.scale_weight(factor,value)) ==
    Nat.mul(factor,Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),value)) : Nat}
