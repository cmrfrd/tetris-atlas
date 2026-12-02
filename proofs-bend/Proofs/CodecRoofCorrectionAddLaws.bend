import Base
import ./CodecRoofRecursiveCorrectionLaws.bend as Recursive

# 442. Additivity of the row-corrected population

def Split(~D: Data,~count: Recursive.Count(~D),+whole: D,+first: D,+second: D,+rows: Nat) -> Type:
  @+ones: U32 -> @+zeros: U32 ->
    {count(whole,rows,ones,zeros) == Nat.add(count(first,rows,ones,zeros),count(second,rows,ones,zeros)) : Nat}

# Guarantees: a population split that adds at every forced-row leaf adds after requiring any supported number of mixed rows.
# Why it matters: a strict byte range and its complement can share one prepared root mass even after the exact structural row correction.
law codec_roof_correction_split:
  for ~D: Data
  for ~count: Recursive.Count(~D)
  for ~partition: Recursive.Partition(~D,~count)
  for ~whole: D
  for ~first: D
  for ~second: D
  for ~leaves: Split(~D,~count,whole,first,second,0n)
  for +rows: Nat
  for +within: {Nat.is_le(rows,7n) == True{} : Bool}
  Split(~D,~count,whole,first,second,rows)
