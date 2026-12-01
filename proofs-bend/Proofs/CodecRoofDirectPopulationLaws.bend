import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBandSumLaws.bend as Sum
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofPrefixConsistencyLaws.bend as Limits

# 251. Exact physical board counts in the adaptive direct branch

def Receipt(~mass: Digits.Number -> Nat,-prefix: +List<Bool>,-cap: Nat,-result: Upper.Receipt) -> Type:
  Sigma<&1,&1,Digits.Number,n =>
    {result == Upper.Exact{n} : Upper.Receipt} &
    {mass(n) == List.length(&2,Population.FullGrid(12n,10n),Population.population(prefix,12n,cap)) : Nat}>

def direct(lower: Nat,upper: Nat,+prefix: +List<Bool>,+cap: Nat,medium: Bool,fuel: Nat) -> Upper.Receipt:
  +fixed = Upper.masks(10n,prefix)
  Bound.query_exact(lower,upper,True{},True{},medium,Limits.key(cap),fixed,Upper.columns(fixed),cap,fuel)

# Guarantees: under the digit equations, the adaptive direct branch returns the exact physical population for this prefix and hole cap.
# Why it matters: the same board specification covers both native upper enumeration backends.
law codec_roof_direct_population_receipt:
  for ~mass: Digits.Number -> Nat
  for ~add: Scatter.Additive(~mass,~Digits.add)
  for ~scale: Scatter.Scaled(~mass,~Digits.scale_weight)
  for ~deposit: Sum.Deposit(~mass)
  for ~combine: Sum.Combine(~mass)
  for ~lower: Nat
  for ~upper: Nat
  for ~lift_exact: Sum.PositiveLift(~mass,~(n => Digits.from_nat_at(Digits.radix_at(upper,lower),n)))
  for +prefix: +List<Bool>
  for +cap: Nat
  for +medium: Bool
  for +fuel: Nat
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for +one: {mass(Digits.single(1n)) == 1n : Nat}
  Receipt(~mass,prefix,cap,direct(lower,upper,prefix,cap,medium,fuel))

# Guarantees: the direct branch uses the exact fixed digit lift and weighted band arithmetic.
# Why it matters: the direct branch requires only the remaining scatter addition and scaling equations.
law codec_roof_direct_digit_receipt:
  for ~add: Scatter.Additive(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),~Digits.add)
  for ~scale: Scatter.Scaled(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),~Digits.scale_weight)
  for +prefix: +List<Bool>
  for +cap: Nat
  for +medium: Bool
  for +fuel: Nat
  Receipt(~(n => Numbers.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),n)),prefix,cap,
    direct(Digits.lower_quota(),Digits.upper_quota(),prefix,cap,medium,fuel))
