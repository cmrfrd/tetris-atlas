import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as Numbers

# 101. Exact roof weights by hole count and parity

def coefficient_mass(~mass: @+base: Nat -> Digits.Number -> Nat, +base: Nat, +holes: Nat, +odd: Bool, bin: Weights.Bin) -> Nat:
  Weights.Bin{n, even, uneven} = bin
  Bool.pick(Nat, Nat.is_eq(n, holes), mass(base,Bool.pick(Digits.Number, odd, uneven, even)), 0n)

def total_mass(~mass: @+base: Nat -> Digits.Number -> Nat, +base: Nat, +holes: Nat, +odd: Bool, bins: +List<Weights.Bin>) -> Nat:
  match bins:
    case Nil{}: 0n
    case Con{bin, rest}: Nat.add(coefficient_mass(~mass,base, holes, odd, bin), total_mass(~mass,base, holes, odd, rest))

def coefficient(+base: Nat, +holes: Nat, +odd: Bool, bin: Weights.Bin) -> Nat:
  coefficient_mass(~Numbers.value,base,holes,odd,bin)

def total(+base: Nat, +holes: Nat, +odd: Bool, bins: +List<Weights.Bin>) -> Nat:
  total_mass(~Numbers.value,base,holes,odd,bins)

# Guarantees: two valuations pointwise equal on digits give the same total for every label.
# Why it matters: specialization of a digit operation does not change the meaning of a spectrum.
law codec_roof_weights_mass_congr:
  for ~left: @+base: Nat -> Digits.Number -> Nat
  for ~right: @+base: Nat -> Digits.Number -> Nat
  for ~base: Nat
  for ~other: Nat
  for ~same: @+value: Digits.Number -> {left(base,value) == right(other,value) : Nat}
  for +holes: Nat
  for +odd: Bool
  for +bins: +List<Weights.Bin>
  {total_mass(~left,base,holes,odd,bins) == total_mass(~right,other,holes,odd,bins) : Nat}

# Guarantees: joining two spectra adds their per-label totals under any additive valuation.
# Why it matters: the hash insert and histogram proofs can share one count model.
law codec_roof_weights_merge_mass:
  for ~C: Data
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: @+base: Nat -> Digits.Number -> Nat
  for ~radix: C -> Nat
  for ~sum: @+index: C -> @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(radix(index),each(radix(index),a,b)) == Nat.add(mass(radix(index),a),mass(radix(index),b)) : Nat}
  for +index: C
  for +holes: Nat
  for +odd: Bool
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  {total_mass(~mass,radix(index),holes,odd,Weights.merge_with(~each,left,right,radix(index))) ==
    Nat.add(total_mass(~mass,radix(index),holes,odd,left),total_mass(~mass,radix(index),holes,odd,right)) : Nat}

# Guarantees: joining two spectra adds their exact counts at every hole count and parity.
# Why it matters: the join may replace two histories with one geometry entry while retaining both counts.
law codec_roof_weights_merge_exact:
  for +quota: Nat
  for +holes: Nat
  for +odd: Bool
  for +left: +List<Weights.Bin>
  for +right: +List<Weights.Bin>
  {total(1n+quota, holes, odd, Weights.merge_at(left, right, 1n+quota)) ==
    Nat.add(total(1n+quota, holes, odd, left), total(1n+quota, holes, odd, right)) : Nat}

def moved(+base: Nat, +wanted: Nat, +odd: Bool, +extra: Nat, +flip: Bool, +cap: Nat, bin: Weights.Bin) -> Nat:
  Weights.Bin{+holes, even, uneven} = bin
  +new = Nat.add(holes, extra)
  Bool.pick(Nat, Nat.is_le(new, cap),
    coefficient(base, wanted, Bool.xor(flip, odd), Weights.Bin{new, even, uneven}), 0n)

def moved_total(+base: Nat, +wanted: Nat, +odd: Bool, +extra: Nat, +flip: Bool, +cap: Nat, bins: +List<Weights.Bin>) -> Nat:
  match bins:
    case Nil{}: 0n
    case Con{head, rest}:
      Nat.add(moved(base, wanted, odd, extra, flip, cap, head), moved_total(base, wanted, odd, extra, flip, cap, rest))

# Guarantees: shifting adds the column's hole charge, XORs its parity and discards over-budget contributions.
# Why it matters: maintaining coefficients outside the geometry key preserves the count in every destination class.
law codec_roof_weights_shift_exact:
  for +base: Nat
  for +wanted: Nat
  for +odd: Bool
  for +extra: Nat
  for +flip: Bool
  for +cap: Nat
  for +bins: +List<Weights.Bin>
  {total(base, wanted, odd, Weights.shift(bins, extra, flip, cap)) ==
    moved_total(base, wanted, odd, extra, flip, cap, bins) : Nat}
