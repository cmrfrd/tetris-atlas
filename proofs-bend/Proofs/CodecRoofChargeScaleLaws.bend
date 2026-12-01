import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofWeightedLaws.bend as Weighted

# 292. Scaling grouped roof spectra by multiplicity

def Multiplies(~C: Data,~mass: @+context: C -> Digits.Number -> Nat,
  ~scale: Nat -> Digits.Number -> Digits.Number) -> Type:
  @+context: C -> @+ways: Nat -> @+number: Digits.Number ->
    {mass(context,scale(ways,number)) == Nat.mul(ways,mass(context,number)) : Nat}

# Guarantees: scaling the spectrum multiplies every weighted observation by the same natural factor.
# Why it matters: one sparse update with scaled coefficients contributes exactly as much as a repeated charge.
law codec_roof_scale_observation:
  for ~C: Data
  for ~mass: @+context: C -> Digits.Number -> Nat
  for ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~scale: Nat -> Digits.Number -> Digits.Number
  for ~multiplies: Multiplies(~C,~mass,~scale)
  for +context: C
  for +ways: Nat
  for +bins: +List<Weights.Bin>
  {Weighted.weight(~C,~mass,~observe,context,Weights.scale_bins(~scale,ways,bins)) ==
    Nat.mul(ways,Weighted.weight(~C,~mass,~observe,context,bins)) : Nat}

# Guarantees: the actual capped coefficient shift preserves the multiplicative factor of the grouped emission.
# Why it matters: a complete grouped update has the same weighted contribution after holes and parity are applied.
law codec_roof_scale_shift_observation:
  for ~C: Data
  for ~mass: @+context: C -> Digits.Number -> Nat
  for ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~scale: Nat -> Digits.Number -> Digits.Number
  for ~multiplies: Multiplies(~C,~mass,~scale)
  for +context: C
  for +ways: Nat
  for +extra: Nat
  for +flip: Bool
  for +cap: Nat
  for +bins: +List<Weights.Bin>
  {Weighted.weight(~C,~mass,~observe,context,Weights.shift(Weights.scale_bins(~scale,ways,bins),extra,flip,cap)) ==
    Nat.mul(ways,Weighted.weight(~C,~mass,~observe,context,Weights.shift(bins,extra,flip,cap))) : Nat}

# Guarantees: the production grouped scanner's coefficient scale multiplies any natural weighted observation.
# Why it matters: multiplicity uses the actual factored wide-number scale at the native radix.
law codec_roof_native_scale_observation:
  for ~C: Data
  for ~observe: @+context: C -> @+holes: Nat -> @+odd: Bool -> Nat
  for ~lower: Nat
  for ~upper: Nat
  for +context: C
  for +ways: Nat
  for +bins: +List<Weights.Bin>
  {Weighted.weight(~C,~(_ => value => Values.value(Digits.radix_at(upper,lower),value)),~observe,context,
      Weights.scale_bins(~Digits.scale_weight_at(lower,upper),ways,bins)) ==
    Nat.mul(ways,Weighted.weight(~C,~(_ => value => Values.value(Digits.radix_at(upper,lower),value)),~observe,context,bins)) : Nat}
