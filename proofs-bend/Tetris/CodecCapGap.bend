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

type Holes is Data:
  Impossible{}
  NoneLeft{}
  OneLeft{}
  TwoLeft{}

def after_hole(holes: Holes) -> Holes:
  match holes:
    case TwoLeft{}: OneLeft{}
    case OneLeft{}: NoneLeft{}
    case _: Impossible{}

def suffix_count(upper: Nat, lower: Nat, holes: Holes, seen: Bool) -> Nat:
  match holes seen:
    case Impossible{} _: 0n
    case NoneLeft{} False{}: 0n
    case NoneLeft{} True{}: 1n
    case OneLeft{} False{}: upper
    case OneLeft{} True{}: Nat.add(upper, lower)
    case TwoLeft{} False{}: gap_pairs(upper, lower)
    case TwoLeft{} True{}: pair_count(Nat.add(upper, lower))

type Roles is Data:
  NeedBoth{}
  NeedSolid{adjacent: Bool}
  NeedGap{adjacent: Bool}
  Complete{}
  Rejected{}

def empty_column(roles: Roles) -> Roles:
  match roles:
    case NeedSolid{_}: NeedSolid{False{}}
    case NeedGap{_}: NeedGap{False{}}
    case _: roles

def solid_column(roles: Roles) -> Roles:
  match roles:
    case NeedBoth{}: NeedGap{True{}}
    case NeedSolid{False{}}: Complete{}
    case _: Rejected{}

def gap_column(roles: Roles) -> Roles:
  match roles:
    case NeedBoth{}: NeedSolid{True{}}
    case NeedGap{False{}}: Complete{}
    case _: Rejected{}

def skip_first(columns: Nat) -> Nat:
  match columns:
    case 0n: 0n
    case 1n+left: left

def available(adjacent: Bool, columns: Nat) -> Nat:
  match adjacent:
    case True{}: skip_first(columns)
    case False{}: columns

def column_count(columns: Nat, roles: Roles, gap_masks: Nat) -> Nat:
  match roles:
    case NeedBoth{}: Nat.mul(placements(columns), gap_masks)
    case NeedSolid{near}: available(near, columns)
    case NeedGap{near}: Nat.mul(available(near, columns), gap_masks)
    case Complete{}: 1n
    case Rejected{}: 0n
