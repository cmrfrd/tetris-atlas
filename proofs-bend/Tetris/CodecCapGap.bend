import Base

def pair_count(slots: Nat) -> Nat:
  match slots:
    case 0n: 0n
    case 1n++left: Nat.add(left, pair_count(left))

# Pick two holes, with at least one in the upper group of a candidate column.
def gap_pairs(+upper: Nat, lower: Nat) -> Nat:
  Nat.add(Nat.mul(upper, lower), pair_count(upper))

def placements(columns: Nat) -> Nat:
  match columns:
    case 0n: 0n
    case 1n+remaining: Nat.double(pair_count(remaining))

def family_count(columns: Nat, upper: Nat, lower: Nat) -> Nat:
  Nat.mul(placements(columns), gap_pairs(upper, lower))
