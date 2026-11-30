import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecDigitsLaws.bend as Numbers

# 101. Exact roof weights by hole count and parity

def coefficient(+base: Nat, +holes: Nat, +odd: Bool, bin: Weights.Bin) -> Nat:
  Weights.Bin{n, even, uneven} = bin
  Bool.pick(Nat, Nat.is_eq(n, holes), Numbers.value(base, Bool.pick(Digits.Number, odd, uneven, even)), 0n)

def total(+base: Nat, +holes: Nat, +odd: Bool, bins: +List<Weights.Bin>) -> Nat:
  match bins:
    case Nil{}: 0n
    case Con{bin, rest}: Nat.add(coefficient(base, holes, odd, bin), total(base, holes, odd, rest))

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
