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
