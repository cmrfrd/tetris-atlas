import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecDigitsLaws.bend as Numbers

# 96. Factoring lower-row completion counts

def split_accept(+lower_area: Nat, +upper_holes: Nat, +lower_cells: Nat, +upper_cells: Nat, +cap: Nat, +modulus: Nat) -> Bool:
  Bool.and(Nat.is_le(upper_holes, cap), Count.accept_segment(lower_cells, Band.required_lower(lower_area, cap, upper_holes), upper_cells, modulus))

# Guarantees: when both occupied-cell counts fit their local areas, the combined hole count is the sum of their hole counts.
# Why it matters: for a full lower band the hole charge is the lower rectangle area minus its occupied cells, independent of the upper shape.
law codec_roof_band_holes_add:
  for +upper_area: Nat
  for +lower_area: Nat
  for +upper_cells: Nat
  for +lower_cells: Nat
  for upper: {Nat.is_le(upper_cells, upper_area) == True{} : Bool}
  for lower: {Nat.is_le(lower_cells, lower_area) == True{} : Bool}
  {Nat.sub(Nat.add(upper_area, lower_area), Nat.add(upper_cells, lower_cells)) ==
    Nat.add(Nat.sub(upper_area, upper_cells), Nat.sub(lower_area, lower_cells)) : Nat}

# Guarantees: the lower cutoff and full-board residue in the segmented counter exactly recognize the combined hole budget and cell residue.
# Why it matters: the same lower coefficients can be reused for different upper holes and occupied cells without changing codec membership.
law codec_roof_band_budget_exact:
  for +lower_area: Nat
  for +upper_holes: Nat
  for +lower_cells: Nat
  for +upper_cells: Nat
  for +cap: Nat
  for +modulus: Nat
  {split_accept(lower_area, upper_holes, lower_cells, upper_cells, cap, modulus) ==
    Bool.and(Nat.is_le(Nat.add(upper_holes, Nat.sub(lower_area, lower_cells)), cap),
      Nat.is_eq(Nat.mod(Nat.add(upper_cells, lower_cells), modulus), 0n)) : Bool}

def ProductExact(+lower: Nat, +upper: Nat) -> Type:
  @+left: Digits.Number -> @+right: Digits.Number ->
    {Numbers.value(Digits.radix_at(upper, lower), Band.product_at(lower, upper, left, right)) ==
      Nat.mul(Numbers.value(Digits.radix_at(upper, lower), left), Numbers.value(Digits.radix_at(upper, lower), right)) : Nat}

# Guarantees: multiplying wide upper and lower coefficient values gives the exact natural product.
# Why it matters: neither factor must fit in one native word when summing the independent bands.
law codec_roof_band_product_exact:
  for +lower: Nat
  for +upper: Nat
  ProductExact(lower, upper)

# Guarantees: the configured factored multiplier computes the exact natural product at radix 2^37.
# Why it matters: specialized proof callers can use the fixed factors without expanding the unary radix.
law codec_roof_band_product_fixed_exact:
  ProductExact(Digits.lower_quota(), Digits.upper_quota())
