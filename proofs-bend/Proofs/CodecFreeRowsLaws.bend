import Base
import ./CodecBinomialLaws.bend as Binomial
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep

# 40. Unrestricted row counting

def exact_coefficients(spare: Nat, +chosen: Nat, +width: Nat, +modulus: Nat, +row: Free.Row,
  values: Free.Bins<Nat>) -> Free.Bins<Nat>:
  match spare:
    case 0n: Free.nonempty(width, modulus, chosen, Binomial.choices(chosen, 0n), row, values)
    case 1n++k:
      exact_coefficients(k, 1n+chosen, width, modulus, row,
        Free.nonempty(width, modulus, chosen, Binomial.choices(chosen, 1n+k), row, values))

# Guarantees: the running recurrence emits the exact binomial weight for every residue contribution.
# Why it matters: each row polynomial preserves the multiplicities of labelled choices.
law codec_free_row_coefficients_exact:
  for +spare: Nat
  for +chosen: Nat
  for +width: Nat
  for +modulus: Nat
  for +row: Free.Row
  for +values: Free.Bins<Nat>
  {Free.coefficients(spare, chosen, Binomial.choices(chosen, spare), width, modulus, row, values) ==
    exact_coefficients(spare, chosen, width, modulus, row, values) : Free.Bins<Nat>}

def total_weight(values: Free.Bins<Nat>) -> Nat:
  Free.Bins{a, b, c, d} = values
  Nat.add(a, Nat.add(b, Nat.add(c, d)))

# Guarantees: all buckets produced by the actual unrestricted coefficient loop sum to at most the number of binary row fillings.
# Why it matters: the same input bound covers every multiplication driven by these residue weights.
law codec_free_row_total_weight_bounded:
  for +suffix: Nat
  for +modulus: Nat
  for +row: Free.Row
  {Nat.is_le(total_weight(Free.coefficients(suffix, 0n, 1n, 1n+suffix, modulus, row, Free.zero_bins(~Nat, 0n))),
    Nat.pow(2n, 1n+suffix)) == True{} : Bool}

# Guarantees: each unrestricted row weight used by the catalog fits the multiplier's factor limit.
# Why it matters: the upper bound applies to each weight passed to wide scaling, for all rows and residues.
law codec_free_row_catalog_weight_bounded:
  for +suffix: Nat
  for +modulus: Nat
  for +row: Free.Row
  for +residue: Nat
  for width_ok: {Nat.is_le(suffix, 13n) == True{} : Bool}
  {Nat.is_le(Free.bin(~Nat, residue, Free.coefficients(suffix, 0n, 1n, 1n+suffix, modulus, row, Free.zero_bins(~Nat, 0n))),
    Nat.pow(2n, 14n)) == True{} : Bool}

# Guarantees: a valid row is either nonempty or a zero row with no occupied row above it.
# Why it matters: the transfer can keep the empty history outside the residue vector.
law codec_free_row_gate_exact:
  for +suffix: Nat
  for +filled: Nat
  for +full: Bool
  for +seen: Bool
  for +above: Bool
  {Free.allows_row(1n+suffix, filled, full, seen, above) ==
    Bool.or(Free.allows_row(1n+suffix, filled, full, seen, True{}),
      Bool.and(Bool.not(above), Bool.and(Bool.not(seen), Nat.is_eq(filled, 0n)))) : Bool}

def rotation(+target: Nat, source: Nat, weights: Free.Bins<Nat>) -> Nat:
  Free.bin(~Nat, Nat.mod(Nat.sub(Nat.add(4n, target), source), 4n), weights)

def cyclic_four(+target: Nat, values: Free.Bins<Nat>, +weights: Free.Bins<Nat>) -> Nat:
  Free.Bins{a, b, c, d} = values
  Nat.add(Nat.add(Nat.mul(rotation(target, 0n, weights), a), Nat.mul(rotation(target, 1n, weights), b)),
    Nat.add(Nat.mul(rotation(target, 2n, weights), c), Nat.mul(rotation(target, 3n, weights), d)))

# Guarantees: every output lane of the modulus-four transfer is the corresponding cyclic sum.
# Why it matters: moving a weight to an incorrect residue can change ranks while preserving total counts.
law codec_free_row_convolve_four_exact:
  for +values: Free.Bins<Nat>
  for +weights: Free.Bins<Nat>
  {Free.convolve(~Nat, ~Sweep.scalar_add, ~Sweep.scalar_scale, 4n, values, weights, 0n) ==
    Free.Bins{cyclic_four(0n, values, weights), cyclic_four(1n, values, weights),
      cyclic_four(2n, values, weights), cyclic_four(3n, values, weights)} : Free.Bins<Nat>}

# Guarantees: the all-empty history contributes exactly one completion at residue zero, if it exists.
# Why it matters: an empty board has one ID and contributes to no other residue.
law codec_free_row_finish_exact:
  for +need: Nat
  for +leading: Bool
  for +values: Free.Bins<Nat>
  {Free.finish(~Nat, ~Sweep.scalar_add, need, Free.Totals{leading, values}, 1n) ==
    Nat.add(Free.bin(~Nat, need, values), Free.flag(Bool.and(leading, Nat.is_eq(need, 0n)))) : Nat}
