import Base

def pair_count(slots: Nat) -> Nat:
  match slots:
    case 0n: 0n
    case 1n++left: Nat.add(left, pair_count(left))

# Pick two holes, with at least one in the upper group of a candidate column.
def gap_pairs(+upper: Nat, lower: Nat) -> Nat:
  Nat.add(Nat.mul(upper, lower), pair_count(upper))
