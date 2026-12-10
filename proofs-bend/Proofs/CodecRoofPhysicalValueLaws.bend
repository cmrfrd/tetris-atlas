import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofCorrectionPopulationLaws.bend as Population
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

# 431. Exact numerical values through adaptive roof counting

def Value(~mass: Digits.Number -> Nat,+expected: Nat,+receipt: Upper.Receipt) -> Type:
  @+number: Digits.Number -> @_ : {receipt == Upper.Exact{number} : Upper.Receipt} ->
    {mass(number) == expected : Nat}

def PhysicalValue(+prefix: +List<Bool>,+cap: Nat,receipt: Upper.Receipt) -> Type:
  Value(~(n => Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),Population.physical_count(prefix,cap),receipt)

# Guarantees: given physical values for the charged correction, all routes of the public adaptive counter have the exact physical value whenever they return an exact count.
# Why it matters: the direct, intermediate and empty-option paths use the same board population as the charged correction.
law codec_roof_adaptive_physical_value_from_correction:
  for ~prefix: +List<Bool>
  for ~cap: Nat
  for ~fuel: Nat
  for +inside: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}
  for charged: PhysicalValue(prefix,cap,Bound.corrected_charged(Relaxed.full_height(cap),prefix,fuel))
  PhysicalValue(prefix,cap,Bound.exact_charged(Relaxed.full_height(cap),prefix,fuel))
