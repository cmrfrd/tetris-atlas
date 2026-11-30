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

# Guarantees: width ten has 72 ordered nonadjacent placements of the two labelled roles.
# Why it matters: each highest-hole bucket uses this exact placement multiplier.
law codec_cap_gap_10_role_placements:
  {Gap.placements(10n) == 72n : Nat}

# Guarantees: shifting the right column down by one makes the separation and width tests ordinary pair bounds.
# Why it matters: the compressed pair preserves both nonadjacency and the right board edge.
law codec_cap_gap_shifted_positions_exact:
  for +left: Nat
  for +right: Nat
  for +remaining: Nat
  {Bool.and(Nat.is_lt(1n+left, 1n+right), Nat.is_lt(1n+right, 1n+remaining)) ==
    Bool.and(Nat.is_lt(left, right), Nat.is_lt(right, remaining)) : Bool}

def finished(holes: Gap.Holes, seen: Bool) -> Nat:
  match holes seen:
    case Gap.NoneLeft{} True{}: 1n
    case _ _: 0n

# Guarantees: at the end of the column there is one completion exactly if no holes remain and an upper hole was seen.
# Why it matters: the counter gives the correct weight to every terminal prefix.
law codec_cap_gap_suffix_terminal_exact:
  for +need: Gap.Holes
  for +seen: Bool
  {Gap.suffix_count(0n, 0n, need, seen) == finished(need, seen) : Nat}

# Guarantees: a count with an unread upper cell is the sum of counts for leaving a hole there or filling it.
# Why it matters: upper holes discharge the required upper gap in the corresponding child count.
law codec_cap_gap_suffix_upper_step_exact:
  for +upper: Nat
  for +lower: Nat
  for +need: Gap.Holes
  for +seen: Bool
  {Gap.suffix_count(1n+upper, lower, need, seen) ==
    Nat.add(Gap.suffix_count(upper, lower, Gap.after_hole(need), True{}),
      Gap.suffix_count(upper, lower, need, seen)) : Nat}

# Guarantees: a count with an unread lower cell is the sum of counts for leaving a hole there or filling it.
# Why it matters: a lower hole consumes quota while preserving the original upper-gap condition.
law codec_cap_gap_suffix_lower_step_exact:
  for +lower: Nat
  for +need: Gap.Holes
  for +seen: Bool
  {Gap.suffix_count(0n, 1n+lower, need, seen) ==
    Nat.add(Gap.suffix_count(0n, lower, Gap.after_hole(need), seen),
      Gap.suffix_count(0n, lower, need, seen)) : Nat}

def completed_columns(roles: Gap.Roles) -> Nat:
  match roles:
    case Gap.Complete{}: 1n
    case _: 0n

# Guarantees: with no columns left the pattern is counted only when both labelled columns were placed.
# Why it matters: the column counter gives the exact terminal count.
law codec_cap_gap_columns_terminal:
  for +roles: Gap.Roles
  for +weight: Nat
  {Gap.column_count(0n, roles, weight) == completed_columns(roles) : Nat}

# Guarantees: splitting on an empty, solid, or gapped next column preserves exact count with the gapped multiplicity.
# Why it matters: the same role state can supply full-column factors for the prefix counter.
law codec_cap_gap_columns_step:
  for +columns: Nat
  for +roles: Gap.Roles
  for +weight: Nat
  {Gap.column_count(1n+columns, roles, weight) ==
    Nat.add(Nat.add(Gap.column_count(columns, Gap.solid_column(roles), weight),
      Nat.mul(Gap.column_count(columns, Gap.gap_column(roles), weight), weight)),
      Gap.column_count(columns, Gap.empty_column(roles), weight)) : Nat}

# Guarantees: a finished open column receives exactly the weight of its next role state.
# Why it matters: closing a column preserves the spelling order and completion count.
law codec_cap_gap_open_close_exact:
  for +columns: Nat
  for +roles: Gap.Roles
  for +gap_masks: Nat
  for +prefix: Gap.Column
  {Gap.open_count(0n, 0n, Gap.continuation_weights(columns, roles, gap_masks), prefix) ==
    Gap.column_count(columns, Gap.close(roles, prefix), gap_masks) : Nat}

# Guarantees: an upper cell splits a partial column count into its empty and filled continuations.
# Why it matters: the codec uses one of these counts to partition the dense interval at each bit.
law codec_cap_gap_open_upper_exact:
  for +upper: Nat
  for +lower: Nat
  for +weights: Gap.Weights
  for +prefix: Gap.Column
  {Gap.open_count(1n+upper, lower, weights, prefix) ==
    Nat.add(Gap.open_count(upper, lower, weights, Gap.next_bit(prefix, True{}, False{})),
      Gap.open_count(upper, lower, weights, Gap.next_bit(prefix, True{}, True{}))) : Nat}

# Guarantees: a lower cell splits a partial column count without satisfying the upper-gap condition.
# Why it matters: no branch can claim an upper gap from a lower hole.
law codec_cap_gap_open_lower_exact:
  for +lower: Nat
  for +weights: Gap.Weights
  for +prefix: Gap.Column
  {Gap.open_count(0n, 1n+lower, weights, prefix) ==
    Nat.add(Gap.open_count(0n, lower, weights, Gap.next_bit(prefix, False{}, False{})),
      Gap.open_count(0n, lower, weights, Gap.next_bit(prefix, False{}, True{}))) : Nat}

# Guarantees: the first bit splits the complete-column count into the upper-cap branch and the all-empty branch.
# Why it matters: the initial bit carries neither a hole charge nor a gap flag.
law codec_cap_gap_open_first_exact:
  for +upper: Nat
  for +lower: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  {Gap.column_count(1n+columns, roles, Gap.gap_pairs(upper, lower)) ==
    Nat.add(Gap.open_count(upper, lower, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), Gap.first_bit(True{})),
      Gap.open_count(upper, lower, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), Gap.first_bit(False{}))) : Nat}

def step_total(+upper: Nat, +lower: Nat, +cursor: Gap.Cursor) -> Nat:
  Nat.add(Gap.cursor_count(upper, lower, Gap.step(upper, lower, cursor, False{})),
    Gap.cursor_count(upper, lower, Gap.step(upper, lower, cursor, True{})))

# Guarantees: starting a new column splits its exact count, including a one-cell column that closes immediately.
# Why it matters: the first bit of any new column gives the correct two rank branches.
law codec_cap_gap_cursor_start_exact:
  for +upper: Nat
  for +lower: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  {Gap.cursor_count(upper, lower, Gap.Across{1n+columns, roles}) ==
    step_total(upper, lower, Gap.Across{1n+columns, roles}) : Nat}

# Guarantees: reading one upper cell splits the cursor count, even at the last cell of the column.
# Why it matters: the actual transition preserves the count when an open prefix becomes a completed column.
law codec_cap_gap_cursor_upper_exact:
  for +upper: Nat
  for +lower: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +u: Nat
  for +l: Nat
  for +column: Gap.Column
  {Gap.cursor_count(upper, lower, Gap.Within{columns, roles, 1n+u, l, column}) ==
    step_total(upper, lower, Gap.Within{columns, roles, 1n+u, l, column}) : Nat}

# Guarantees: reading one lower cell splits the cursor count, including closing the last open column.
# Why it matters: the branch weights agree across the boundary where the column roles change.
law codec_cap_gap_cursor_lower_exact:
  for +upper: Nat
  for +lower: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +l: Nat
  for +column: Gap.Column
  {Gap.cursor_count(upper, lower, Gap.Within{columns, roles, 0n, 1n+l, column}) ==
    step_total(upper, lower, Gap.Within{columns, roles, 0n, 1n+l, column}) : Nat}

# Guarantees: an exhausted whole-column cursor counts one exactly when the pattern is accepted.
# Why it matters: selection and membership agree at each complete board.
law codec_cap_gap_cursor_terminal_exact:
  for +upper: Nat
  for +lower: Nat
  for +roles: Gap.Roles
  {Gap.cursor_count(upper, lower, Gap.Across{0n, roles}) ==
    Bool.pick(Nat, Gap.accept(Gap.Across{0n, roles}), 1n, 0n) : Nat}

# 46. Whole-column cap-role and height weights

# Guarantees: multiplying the number of labelled cap completions by the bounded ordinary-height profile gives the exact scalar completion weight.
# Why it matters: a whole-column prefix can be weighed without building a suffix table or enumerating boards.
law codec_cap_gap_weighted_height_count_exact:
  for +bound: Nat
  for +cap_choices: Nat
  for +ordinary_columns: Nat
  for +odd: Bool
  for +need_empty: Bool
  {Gap.weighted_height_count(bound, cap_choices, ordinary_columns, odd, need_empty) ==
    Nat.mul(cap_choices, Gap.height_word_count(bound, ordinary_columns, odd, need_empty)) : Nat}

def factorized_height_weight_at(+ordinary_prefix_count: Nat, +bound: Nat,
  +gap_choices: Nat, +columns: Nat, +roles: Gap.Roles, odd: Bool, need_empty: Bool) -> Nat:
  match columns roles:
    case 0n Gap.NeedBoth{}: 0n
    case 1n Gap.NeedBoth{}: 0n
    case 2n+remaining Gap.NeedBoth{}:
      Nat.mul(Gap.column_count(columns, roles, gap_choices),
        Gap.height_word_count(bound, Nat.add(ordinary_prefix_count, remaining), odd, need_empty))
    case 0n Gap.NeedSolid{_}: 0n
    case 1n+remaining Gap.NeedSolid{_}:
      Nat.mul(Gap.column_count(columns, roles, gap_choices),
        Gap.height_word_count(bound, Nat.add(ordinary_prefix_count, remaining), odd, need_empty))
    case 0n Gap.NeedGap{_}: 0n
    case 1n+remaining Gap.NeedGap{_}:
      Nat.mul(Gap.column_count(columns, roles, gap_choices),
        Gap.height_word_count(bound, Nat.add(ordinary_prefix_count, remaining), odd, need_empty))
    case _ Gap.Complete{}:
      Nat.mul(Gap.column_count(columns, roles, gap_choices),
        Gap.height_word_count(bound, Nat.add(ordinary_prefix_count, columns), odd, need_empty))
    case _ Gap.Rejected{}: 0n

# Guarantees: each role state factors into its existing disjoint cap arrangements and exactly N-k bounded ordinary heights; fewer than k slots yield zero.
# Why it matters: the factors compose the cap-placement counter with the table-free parity/empty recurrence.
law codec_cap_gap_height_completion_factor_exact:
  for +bound: Nat
  for +gap_choices: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need_empty: Bool
  {Gap.height_completion_weight(bound, gap_choices, columns, roles, odd, need_empty) ==
    factorized_height_weight_at(0n, bound, gap_choices, columns, roles, odd, need_empty) : Nat}

# Guarantees: splitting the next full column into solid cap, one of the labelled gapped-cap choices, or an ordinary height preserves the exact completion weight for every role, parity and empty-column state.
# Why it matters: it exposes a symbolic first-column partition, including the adjacency reset after an ordinary column.
law codec_cap_gap_height_completion_first_column_exact:
  for +bound: Nat
  for +gap_choices: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need_empty: Bool
  {Gap.height_completion_weight(bound, gap_choices, 1n+columns, roles, odd, need_empty) ==
    Nat.add(Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty),
      Nat.add(Nat.mul(gap_choices,
        Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty))) : Nat}

# 47. Ordinary open-column height prefixes

# Guarantees: allowing every ordinary height through the full bound gives the same weight as the existing ordinary-first branch.
# Why it matters: a zero-only top prefix can reuse the ordinary-first count without materializing a board or suffix table.
law codec_cap_gap_open_column_full_bound_exact:
  for +bound: Nat
  for +gap_choices: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need_empty: Bool
  {Gap.open_column_weight(bound, bound, gap_choices, columns, roles, odd, need_empty) ==
    Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty) : Nat}

# Guarantees: extending the admissible ordinary height prefix by one bounded positive height adds exactly that height's parity-adjusted suffix weight.
# Why it matters: reading a zero or fixing the next positive column height is a complete local split of an open prefix.
law codec_cap_gap_height_prefix_bit_split_exact:
  for +remaining: Nat
  for +bound: Nat
  for +bounded_height: {Nat.is_le(1n+remaining, bound) == True{} : Bool}
  for +ordinary_columns: Nat
  for +cap_choices: Nat
  for +odd: Bool
  for +need_empty: Bool
  {Gap.height_prefix_weight(1n+remaining, bound, ordinary_columns, cap_choices, odd, need_empty) ==
    Nat.add(Gap.height_prefix_weight(remaining, bound, ordinary_columns, cap_choices, odd, need_empty),
      Gap.open_column_positive_height_weight(remaining, bound, ordinary_columns, cap_choices, odd, need_empty)) : Nat}

# 48. Fixed-highest-hole cap-column prefixes

# Guarantees: after fixing the highest hole and forced upper cells, the lower suffix has one completion per remaining hole location, or one completion if that hole was already seen.
# Why it matters: the cap shape branch can be counted with the existing one-hole and no-hole suffix states.
law codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact:
  for +remaining_lower_rows: Nat
  for +lower_hole_found: Bool
  {Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, lower_hole_found) ==
    Bool.pick(Nat, lower_hole_found, 1n, remaining_lower_rows) : Nat}

# Guarantees: the next lower bit partitions the one-hole suffix into its zero branch and filled branch.
# Why it matters: a candidate cursor can update the fixed-highest-hole suffix count after each lower bit.
law codec_cap_gap_fixed_highest_hole_lower_prefix_split_exact:
  for +remaining_lower_rows: Nat
  {Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, False{}) ==
    Nat.add(Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}),
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, False{})) : Nat}

# 49. Weighted fixed-highest-hole cap bit prefixes

def readable_cap_prefix(prefix: Gap.FixedCapPrefix) -> Bool:
  match prefix:
    case Gap.Above{_}: True{}
    case Gap.Solid{1n+_}: True{}
    case Gap.Gapped{1n+_, _}: True{}
    case _: False{}

# Guarantees: every readable prefix splits exactly into its empty and filled bit continuations; impossible branches have zero weight.
# Why it matters: one law covers forced upper bits, the role choice at y, and both lower suffix states.
law codec_cap_gap_fixed_y_cap_bit_split_exact:
  for +lower_rows: Nat
  for +prefix: Gap.FixedCapPrefix
  for +solid_weight: Nat
  for +gap_weight: Nat
  for readable: {readable_cap_prefix(prefix) == True{} : Bool}
  {Gap.fixed_y_cap_weight(lower_rows, prefix, solid_weight, gap_weight) ==
    Nat.add(Gap.fixed_y_cap_weight(lower_rows,
        Gap.fixed_y_cap_step(lower_rows, prefix, False{}), solid_weight, gap_weight),
      Gap.fixed_y_cap_weight(lower_rows,
        Gap.fixed_y_cap_step(lower_rows, prefix, True{}), solid_weight, gap_weight)) : Nat}

# Guarantees: an exhausted solid suffix retains exactly its supplied solid-role continuation weight.
# Why it matters: the forced branch has an exact terminal value.
law codec_cap_gap_fixed_y_cap_solid_terminal_exact:
  for +lower_rows: Nat
  for +solid_weight: Nat
  for +gap_weight: Nat
  {Gap.fixed_y_cap_weight(lower_rows, Gap.Solid{0n}, solid_weight, gap_weight) == solid_weight : Nat}

# Guarantees: an exhausted gapped suffix weighs the gap-role continuation exactly when its lower zero was found.
# Why it matters: the missing-second-hole terminal is rejected.
law codec_cap_gap_fixed_y_cap_gapped_terminal_exact:
  for +lower_rows: Nat
  for +lower_hole_found: Bool
  for +solid_weight: Nat
  for +gap_weight: Nat
  {Gap.fixed_y_cap_weight(lower_rows, Gap.Gapped{0n, lower_hole_found}, solid_weight, gap_weight) ==
    Bool.pick(Nat, lower_hole_found, gap_weight, 0n) : Nat}

# Guarantees: every malformed cap prefix has zero completion weight.
# Why it matters: a second lower hole and an empty forced cell cannot be completed.
law codec_cap_gap_fixed_y_cap_dead_terminal_exact:
  for +lower_rows: Nat
  for +solid_weight: Nat
  for +gap_weight: Nat
  {Gap.fixed_y_cap_weight(lower_rows, Gap.CapDead{}, solid_weight, gap_weight) == 0n : Nat}

# 50. Fixed-y candidate top-bit partition

# Guarantees: the whole-column weight splits into an ordinary top-zero branch and the weighted solid/gapped cap top-one branch.
# Why it matters: for physical rows 0–19 and y≤18, instantiate the post-top-bit cap state with 18-y forced upper cells remaining.
law codec_cap_gap_fixed_y_top_bit_partition_exact:
  for +y: Nat
  for +remaining_upper_rows: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need_empty: Bool
  {Gap.height_completion_weight(y, y, 1n+columns, roles, odd, need_empty) ==
    Nat.add(Gap.open_column_weight(y, y, y, columns, roles, odd, need_empty),
      Gap.fixed_y_cap_weight(y, Gap.Above{remaining_upper_rows},
        Gap.height_completion_weight(y, y, columns, Gap.solid_column(roles), odd, need_empty),
        Gap.height_completion_weight(y, y, columns, Gap.gap_column(roles), odd, need_empty))) : Nat}
