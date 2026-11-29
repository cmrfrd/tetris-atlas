import Base
import ../Tetris/CodecCapGap.bend as Gap

# 44. Isolated cap hole counts

# Each pair is counted once, when its higher hole is reached.
def scan_pairs(upper: Nat, +lower: Nat) -> Nat:
  match upper:
    case 0n: 0n
    case 1n++left: Nat.add(Nat.add(left, lower), scan_pairs(left, lower))

# Guarantees: the sum of cross-group and within-upper pairs matches choosing a higher hole and a lower partner.
# Why it matters: the prefix counter can count gaps from slot totals.
law codec_cap_gap_pair_count_exact:
  for +upper: Nat
  for +lower: Nat
  {Gap.gap_pairs(upper, lower) == scan_pairs(upper, lower) : Nat}

# Guarantees: there are 51 masks with two holes below row 20 and at least one hole in the three rows just below it.
# Why it matters: this is the hole-mask factor for the candidate two-column exclusion.
law codec_cap_gap_20_hole_masks:
  {Gap.gap_pairs(3n, 16n) == 51n : Nat}

# Count placements by their rightmost column, with both orders for the two roles.
def scan_placement(columns: Nat) -> Nat:
  match columns:
    case 0n: 0n
    case 1n: 0n
    case 2n++left: Nat.add(Nat.double(left), scan_placement(1n+left))

# Guarantees: placing two labelled nonadjacent columns has the same count by compression or by their rightmost column.
# Why it matters: separation costs exactly one column slot when reducing to an ordinary pair.
law codec_cap_gap_placement_count_exact:
  for +columns: Nat
  {Gap.placements(columns) == scan_placement(columns) : Nat}

# Guarantees: the candidate family has 3,672 layouts at width ten and height twenty.
# Why it matters: this fixes the total that a prefix subtraction implementation must account for.
law codec_cap_gap_10x20_family_count:
  {Gap.family_count(10n, 3n, 16n) == 3672n : Nat}

# Guarantees: shifting the right column down by one makes the separation and width tests ordinary pair bounds.
# Why it matters: the compressed pair preserves both nonadjacency and the right board edge.
law codec_cap_gap_shifted_positions_exact:
  for +left: Nat
  for +right: Nat
  for +remaining: Nat
  {Bool.and(Nat.is_lt(1n+left, 1n+right), Nat.is_lt(1n+right, 1n+remaining)) ==
    Bool.and(Nat.is_lt(left, right), Nat.is_lt(right, remaining)) : Bool}
