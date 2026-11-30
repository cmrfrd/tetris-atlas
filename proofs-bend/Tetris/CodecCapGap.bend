import Base
import ./CodecArithmetic.bend as Arithmetic
import ./CodecHoleFree.bend as HoleFree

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

# Count bounded column heights by total parity and remaining empty-column need.
# Arithmetic.count_only builds the four weights without retaining its Suffixes chain.
def height_word_count(+bound: Nat, +columns: Nat, odd: Bool, need_empty: Bool) -> Nat:
  Arithmetic.lookup(Arithmetic.count_only(columns, bound), odd, need_empty)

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

# After the forced filled rows above y and the fixed hole at y, the y lower
# rows must contain exactly one more zero. `lower_hole_found` records whether
# that lower zero has already appeared in the scanned prefix.
def fixed_highest_hole_lower_suffix_count(+remaining_lower_rows: Nat, lower_hole_found: Bool) -> Nat:
  match lower_hole_found:
    case False{}: suffix_count(0n, remaining_lower_rows, OneLeft{}, True{})
    case True{}: suffix_count(0n, remaining_lower_rows, NoneLeft{}, True{})

type FixedCapPrefix is Data:
  Above{remaining: Nat}
  Solid{remaining: Nat}
  Gapped{remaining: Nat, lower_hole_found: Bool}
  CapDead{}

# The state begins above row y with `forced_upper_rows = 19-y`. The first
# `remaining` rows are forced filled; at row y, filled starts a solid cap and
# empty starts the fixed-highest-hole cap. The lower states consume the y bits
# below that row. This cursor counts only a cap column and its role continuation.
# The two weights are continuation counts after selecting this column's role.
# Callers form them from the corresponding role transition, preserving cap
# adjacency and the ordinary suffix's parity/empty constraints. The current
# gapped cap's lower zero is counted only by its fixed suffix state.
def fixed_y_cap_weight(+lower_rows: Nat, prefix: FixedCapPrefix,
  +solid_weight: Nat, +gap_weight: Nat) -> Nat:
  match prefix:
    case Above{_}:
      Nat.add(Nat.mul(gap_weight,
          fixed_highest_hole_lower_suffix_count(lower_rows, False{})),
        solid_weight)
    case Solid{_}:
      solid_weight
    case Gapped{remaining, found}:
      Nat.mul(gap_weight, fixed_highest_hole_lower_suffix_count(remaining, found))
    case CapDead{}: 0n

def fixed_y_cap_step(+lower_rows: Nat, prefix: FixedCapPrefix, filled: Bool) -> FixedCapPrefix:
  match prefix filled:
    case Above{0n} True{}: Solid{lower_rows}
    case Above{0n} False{}: Gapped{lower_rows, False{}}
    case Above{1n+remaining} True{}: Above{remaining}
    case Above{1n+remaining} False{}: CapDead{}
    case Solid{0n} _: CapDead{}
    case Solid{1n+remaining} True{}: Solid{remaining}
    case Solid{1n+remaining} False{}: CapDead{}
    case Gapped{0n, _} _: CapDead{}
    case Gapped{1n+remaining, False{}} True{}: Gapped{remaining, False{}}
    case Gapped{1n+remaining, False{}} False{}: Gapped{remaining, True{}}
    case Gapped{1n+remaining, True{}} True{}: Gapped{remaining, True{}}
    case Gapped{1n+remaining, True{}} False{}: CapDead{}
    case CapDead{} _: CapDead{}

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

# Completion weight for a whole-column prefix of the labelled cap family.
# `gap_choices` is the number of choices for the lower hole of a gapped cap
# whose highest hole is fixed; for the candidate bucket this is y. The ordinary
# columns have heights in 0..bound and inherit the current parity/empty state.
def weighted_height_count(+bound: Nat, +cap_choices: Nat, +ordinary_columns: Nat,
  odd: Bool, need_empty: Bool) -> Nat:
  match cap_choices:
    case 0n: 0n
    case 1n+remaining:
      Nat.mul(cap_choices, height_word_count(bound, ordinary_columns, odd, need_empty))

def height_weight_at(+ordinary_prefix_count: Nat, +bound: Nat, +gap_choices: Nat,
  +columns: Nat, +roles: Roles, odd: Bool, need_empty: Bool) -> Nat:
  match columns roles:
    case 0n NeedBoth{}: 0n
    case 1n NeedBoth{}: 0n
    case 2n+remaining NeedBoth{}:
      weighted_height_count(bound, column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, remaining), odd, need_empty)
    case 0n NeedSolid{_}: 0n
    case 1n+remaining NeedSolid{_}:
      weighted_height_count(bound, column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, remaining), odd, need_empty)
    case 0n NeedGap{_}: 0n
    case 1n+remaining NeedGap{_}:
      weighted_height_count(bound, column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, remaining), odd, need_empty)
    case _ Complete{}:
      weighted_height_count(bound, column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, columns), odd, need_empty)
    case _ Rejected{}: 0n

def height_completion_weight(+bound: Nat, +gap_choices: Nat, +columns: Nat,
  +roles: Roles, odd: Bool, need_empty: Bool) -> Nat:
  height_weight_at(0n, bound, gap_choices, columns, roles, odd, need_empty)

# Branch factor when the first whole column is ordinary. Its role placements
# are chosen among the remaining slots after resetting adjacency, while the
# bounded height word includes this first ordinary column.
def ordinary_first_weight(+bound: Nat, +gap_choices: Nat, +columns: Nat,
  +roles: Roles, odd: Bool, need_empty: Bool) -> Nat:
  height_weight_at(1n, bound, gap_choices, columns, empty_column(roles), odd, need_empty)

# Count an ordinary column whose still-possible heights are 0..max_height.
# Callers cap max_height by the unread row count and the ordinary-height bound.
# Zero uses the suffix with no empty-column requirement; positive even and odd
# heights use the current and toggled parity suffixes, respectively.
def open_column_mass(+max_height: Nat, +bound: Nat, +ordinary_columns: Nat,
  +odd: Bool, +need_empty: Bool) -> Nat:
  +suffixes = Arithmetic.count_only(ordinary_columns, bound)
  Arithmetic.height_sum(max_height,
    Arithmetic.lookup(suffixes, odd, False{}),
    Arithmetic.lookup(suffixes, odd, need_empty),
    Arithmetic.lookup(suffixes, Bool.not(odd), need_empty))

def height_prefix_weight(+max_height: Nat, +bound: Nat, +ordinary_columns: Nat,
  +cap_choices: Nat, +odd: Bool, +need_empty: Bool) -> Nat:
  Nat.mul(cap_choices, open_column_mass(max_height, bound, ordinary_columns, odd, need_empty))

def open_role_weight(+max_height: Nat, +bound: Nat, +ordinary_columns: Nat,
  +cap_choices: Nat, +odd: Bool, +need_empty: Bool) -> Nat:
  match cap_choices:
    case 0n: 0n
    case 1n+remaining:
      height_prefix_weight(max_height, bound, ordinary_columns, cap_choices, odd, need_empty)

def open_column_positive_height_weight(+height_predecessor: Nat, +bound: Nat, +ordinary_columns: Nat,
  +cap_choices: Nat, +odd: Bool, +need_empty: Bool) -> Nat:
  match cap_choices:
    case 0n: 0n
    case 1n+remaining:
      +suffixes = Arithmetic.count_only(ordinary_columns, bound)
      +height_odd = Arithmetic.odd_rows(1n+height_predecessor)
      Nat.mul(cap_choices,
        Arithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty))

def open_column_weight(+max_height: Nat, +bound: Nat, +gap_choices: Nat,
  +columns: Nat, +roles: Roles, +odd: Bool, +need_empty: Bool) -> Nat:
  match columns roles:
    case 0n NeedBoth{}: 0n
    case 1n NeedBoth{}: 0n
    case 2n+remaining NeedBoth{}:
      open_role_weight(max_height, bound, remaining,
        column_count(columns, empty_column(roles), gap_choices), odd, need_empty)
    case 0n NeedSolid{_}: 0n
    case 1n+remaining NeedSolid{_}:
      open_role_weight(max_height, bound, remaining,
        column_count(columns, empty_column(roles), gap_choices), odd, need_empty)
    case 0n NeedGap{_}: 0n
    case 1n+remaining NeedGap{_}:
      open_role_weight(max_height, bound, remaining,
        column_count(columns, empty_column(roles), gap_choices), odd, need_empty)
    case _ Complete{}:
      open_role_weight(max_height, bound, columns,
        column_count(columns, empty_column(roles), gap_choices), odd, need_empty)
    case _ Rejected{}: 0n

# For the 10×20 candidate family, only rows y=16,17,18 are in scope. The
# second hole has y choices below the highest hole, and the other columns use
# an even height sum with at least one empty column.
def height_family_bucket(+y: Nat) -> Nat:
  height_completion_weight(y, y, 10n, NeedBoth{}, False{}, True{})

type Column is Data:
  EmptyRun{}
  SolidRun{}
  GappedRun{holes: Holes, upper_gap: Bool}
  InvalidRun{}

type Weights is Data:
  Weights{empty: Nat, solid: Nat, gapped: Nat}

def first_bit(filled: Bool) -> Column:
  match filled:
    case False{}: EmptyRun{}
    case True{}: SolidRun{}

def next_bit(column: Column, upper: Bool, filled: Bool) -> Column:
  match column upper filled:
    case EmptyRun{} _ False{}: EmptyRun{}
    case EmptyRun{} _ True{}: InvalidRun{}
    case SolidRun{} near False{}: GappedRun{OneLeft{}, near}
    case SolidRun{} _ True{}: SolidRun{}
    case GappedRun{need, seen} near False{}: GappedRun{after_hole(need), Bool.or(near, seen)}
    case GappedRun{need, seen} _ True{}: GappedRun{need, seen}
    case InvalidRun{} _ _: InvalidRun{}

def open_count(upper: Nat, lower: Nat, weights: Weights, column: Column) -> Nat:
  Weights{empty, solid, gapped} = weights
  match column:
    case EmptyRun{}: empty
    case SolidRun{}: Nat.add(solid, Nat.mul(gap_pairs(upper, lower), gapped))
    case GappedRun{need, seen}: Nat.mul(suffix_count(upper, lower, need, seen), gapped)
    case InvalidRun{}: 0n

def close(roles: Roles, column: Column) -> Roles:
  match column:
    case EmptyRun{}: empty_column(roles)
    case SolidRun{}: solid_column(roles)
    case GappedRun{NoneLeft{}, True{}}: gap_column(roles)
    case _: Rejected{}

def continuation_weights(+columns: Nat, +roles: Roles, +gap_masks: Nat) -> Weights:
  Weights{column_count(columns, empty_column(roles), gap_masks),
    column_count(columns, solid_column(roles), gap_masks),
    column_count(columns, gap_column(roles), gap_masks)}

type Cursor is Data:
  Across{columns: Nat, roles: Roles}
  Within{columns: Nat, roles: Roles, upper: Nat, lower: Nat, column: Column}

def open_or_close(columns: Nat, roles: Roles, upper: Nat, lower: Nat, column: Column) -> Cursor:
  match upper lower:
    case 0n 0n: Across{columns, close(roles, column)}
    case u l: Within{columns, roles, u, l, column}

def step(upper: Nat, lower: Nat, cursor: Cursor, filled: Bool) -> Cursor:
  match cursor:
    case Across{1n+after, roles}: open_or_close(after, roles, upper, lower, first_bit(filled))
    case Within{after, roles, 1n+u, l, column}: open_or_close(after, roles, u, l, next_bit(column, True{}, filled))
    case Within{after, roles, 0n, 1n+l, column}: open_or_close(after, roles, 0n, l, next_bit(column, False{}, filled))
    case _: Across{0n, Rejected{}}

def cursor_count(upper: Nat, lower: Nat, cursor: Cursor) -> Nat:
  match cursor:
    case Across{columns, roles}: column_count(columns, roles, gap_pairs(upper, lower))
    case Within{after, roles, u, l, column}:
      open_count(u, l, continuation_weights(after, roles, gap_pairs(upper, lower)), column)

def accept(cursor: Cursor) -> Bool:
  match cursor:
    case Across{0n, Complete{}}: True{}
    case _: False{}
