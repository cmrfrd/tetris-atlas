import Base
import ./CodecRoofRangeModel.bend as Model

# 440. Range leaf count budget

# Guarantees: the weighted range population fits the same binary ceiling as the unrestricted masked leaf.
# Why it matters: every exact normalized range receipt can use the canonical row-correction digit budget.
law codec_roof_range_population_bounded:
  for ~prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +column: Nat
  for +limit: Nat
  for +cap: Nat
  {Nat.is_le(Model.physical(prefix,cap,Model.options(prefix,ones,zeros,column,limit)),Nat.pow(2n,291n)) == True{} : Bool}
