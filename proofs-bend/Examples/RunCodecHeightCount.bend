import Base
import ../Tetris/CodecCapGap.bend as Gap

# Independent small oracle: enumerate every base-(bound+1) code, decode its
# digits as an ordered height word, and test the word's parity/empty predicate.
# This intentionally does not use the four-state recurrence.
def flip(odd: Bool, toggle: Bool) -> Bool:
  match toggle:
    case False{}: odd
    case True{}: Bool.not(odd)

def word_valid(+columns: Nat, +base: Nat, +code: Nat, odd: Bool, need_empty: Bool) -> Bool:
  match columns:
    case 0n: Bool.and(Bool.not(odd), Bool.not(need_empty))
    case 1n+remaining:
      +height = Nat.mod(code, base)
      +tail = Nat.div(code, base)
      word_valid(remaining, base, tail,
        flip(odd, Nat.is_eq(Nat.mod(height, 2n), 1n)),
        Bool.and(need_empty, Nat.is_ne(height, 0n)))

def enumerate_codes(+codes: Nat, +columns: Nat, +base: Nat, +odd: Bool, +need_empty: Bool) -> Nat:
  match codes:
    case 0n: 0n
    case 1n+remaining:
      Nat.add(enumerate_codes(remaining, columns, base, odd, need_empty),
        Bool.pick(Nat, word_valid(columns, base, remaining, odd, need_empty), 1n, 0n))

def expanded(+bound: Nat, +columns: Nat, odd: Bool, need_empty: Bool) -> Nat:
  enumerate_codes(Nat.pow(Nat.add(bound, 1n), columns), columns,
    Nat.add(bound, 1n), odd, need_empty)

def profile_matches(+bound: Nat, +columns: Nat) -> Bool:
  Bool.and(Nat.is_eq(Gap.height_word_count(bound, columns, False{}, False{}), expanded(bound, columns, False{}, False{})),
    Bool.and(Nat.is_eq(Gap.height_word_count(bound, columns, True{}, False{}), expanded(bound, columns, True{}, False{})),
      Bool.and(Nat.is_eq(Gap.height_word_count(bound, columns, False{}, True{}), expanded(bound, columns, False{}, True{})),
        Nat.is_eq(Gap.height_word_count(bound, columns, True{}, True{}), expanded(bound, columns, True{}, True{})))))

def profiles_through(+bound: Nat, +columns: Nat) -> Bool:
  match columns:
    case 0n: profile_matches(bound, 0n)
    case 1n+remaining:
      Bool.and(profile_matches(bound, 1n+remaining), profiles_through(bound, remaining))

def small_oracle(+bound: Nat) -> Bool:
  match bound:
    case 0n: profiles_through(0n, 6n)
    case 1n+remaining:
      Bool.and(profiles_through(1n+remaining, 6n), small_oracle(remaining))

# Independent whole-column expansion: digits 0..bound denote ordinary heights,
# the next digit is the solid cap, and each remaining digit is a distinct
# labelled gapped-cap choice. This does not use the factorized role counter.
def accepted(roles: Gap.Roles, odd: Bool, need_empty: Bool) -> Nat:
  match roles odd need_empty:
    case Gap.Complete{} False{} False{}: 1n
    case _ _ _: 0n

def ordinary_option(bound: Nat, option: Nat) -> Bool:
  Nat.is_lt(option, 1n+bound)

def solid_option(bound: Nat, option: Nat) -> Bool:
  Nat.is_eq(option, 1n+bound)

def gap_option(bound: Nat, option: Nat) -> Bool:
  Nat.is_lt(1n+bound, option)

def option_word_valid(+columns: Nat, +base: Nat, +bound: Nat, +code: Nat,
  +roles: Gap.Roles, +odd: Bool, +need_empty: Bool) -> Nat:
  match columns:
    case 0n: accepted(roles, odd, need_empty)
    case 1n+remaining:
      +option = Nat.mod(code, base)
      +tail = Nat.div(code, base)
      Nat.add(
        Bool.pick(Nat, ordinary_option(bound, option),
          option_word_valid(remaining, base, bound, tail, Gap.empty_column(roles),
            flip(odd, Nat.is_eq(Nat.mod(option, 2n), 1n)),
            Bool.and(need_empty, Nat.is_ne(option, 0n))), 0n),
        Nat.add(Bool.pick(Nat, solid_option(bound, option),
            option_word_valid(remaining, base, bound, tail, Gap.solid_column(roles), odd, need_empty), 0n),
          Bool.pick(Nat, gap_option(bound, option),
            option_word_valid(remaining, base, bound, tail, Gap.gap_column(roles), odd, need_empty), 0n)))

def enumerate_option_codes(+codes: Nat, +columns: Nat, +base: Nat, +bound: Nat,
  +roles: Gap.Roles, +odd: Bool, +need_empty: Bool) -> Nat:
  match codes:
    case 0n: 0n
    case 1n+remaining:
      Nat.add(enumerate_option_codes(remaining, columns, base, bound,
          roles, odd, need_empty),
        option_word_valid(columns, base, bound, remaining, roles, odd, need_empty))

def expanded_options(+columns: Nat, +bound: Nat, +gap_choices: Nat,
  roles: Gap.Roles, odd: Bool, need_empty: Bool) -> Nat:
  +base = Nat.add(Nat.add(bound, 2n), gap_choices)
  enumerate_option_codes(Nat.pow(base, columns), columns, base, bound,
    roles, odd, need_empty)

def option_profile_matches(+bound: Nat, +gap_choices: Nat, +columns: Nat,
  +roles: Gap.Roles) -> Bool:
  Bool.and(Nat.is_eq(Gap.height_completion_weight(bound, gap_choices, columns,
      roles, False{}, False{}), expanded_options(columns, bound, gap_choices, roles, False{}, False{})),
    Bool.and(Nat.is_eq(Gap.height_completion_weight(bound, gap_choices, columns,
        roles, False{}, True{}), expanded_options(columns, bound, gap_choices, roles, False{}, True{})),
      Bool.and(Nat.is_eq(Gap.height_completion_weight(bound, gap_choices, columns,
          roles, True{}, False{}), expanded_options(columns, bound, gap_choices, roles, True{}, False{})),
        Nat.is_eq(Gap.height_completion_weight(bound, gap_choices, columns,
          roles, True{}, True{}), expanded_options(columns, bound, gap_choices, roles, True{}, True{})))))

def option_all_roles(+bound: Nat, +gap_choices: Nat, +columns: Nat) -> Bool:
  Bool.and(option_profile_matches(bound, gap_choices, columns, Gap.NeedBoth{}),
    Bool.and(option_profile_matches(bound, gap_choices, columns, Gap.NeedSolid{False{}}),
      Bool.and(option_profile_matches(bound, gap_choices, columns, Gap.NeedSolid{True{}}),
        Bool.and(option_profile_matches(bound, gap_choices, columns, Gap.NeedGap{False{}}),
          Bool.and(option_profile_matches(bound, gap_choices, columns, Gap.NeedGap{True{}}),
            Bool.and(option_profile_matches(bound, gap_choices, columns, Gap.Complete{}),
              option_profile_matches(bound, gap_choices, columns, Gap.Rejected{})))))))

def options_through_columns(+bound: Nat, +gap_choices: Nat, +columns: Nat) -> Bool:
  match columns:
    case 0n: option_all_roles(bound, gap_choices, columns)
    case 1n+remaining:
      Bool.and(option_all_roles(bound, gap_choices, columns),
        options_through_columns(bound, gap_choices, remaining))

def options_through_gaps(+bound: Nat, +gap_choices: Nat) -> Bool:
  match gap_choices:
    case 0n: options_through_columns(bound, gap_choices, 4n)
    case 1n+remaining:
      Bool.and(options_through_columns(bound, gap_choices, 4n),
        options_through_gaps(bound, remaining))

def options_through_bounds(+bound: Nat) -> Bool:
  match bound:
    case 0n: options_through_gaps(bound, 2n)
    case 1n+remaining:
      Bool.and(options_through_gaps(bound, 2n), options_through_bounds(remaining))

def open_option_valid(+columns: Nat, +base: Nat, +bound: Nat, +max_height: Nat,
  +code: Nat, +roles: Gap.Roles, +odd: Bool, +need_empty: Bool) -> Nat:
  +height = Nat.mod(code, base)
  +tail = Nat.div(code, base)
  Bool.pick(Nat, Bool.and(ordinary_option(bound, height), Nat.is_le(height, max_height)),
    option_word_valid(columns, base, bound, tail, Gap.empty_column(roles),
      flip(odd, Nat.is_eq(Nat.mod(height, 2n), 1n)),
      Bool.and(need_empty, Nat.is_ne(height, 0n))), 0n)

def enumerate_open_codes(+codes: Nat, +columns: Nat, +base: Nat, +bound: Nat, +max_height: Nat,
  +roles: Gap.Roles, +odd: Bool, +need_empty: Bool) -> Nat:
  match codes:
    case 0n: 0n
    case 1n+remaining:
      Nat.add(enumerate_open_codes(remaining, columns, base, bound, max_height,
          roles, odd, need_empty),
        open_option_valid(columns, base, bound, max_height, remaining, roles, odd, need_empty))

def expanded_open(+columns: Nat, +bound: Nat, +max_height: Nat, +gap_choices: Nat,
  +roles: Gap.Roles, +odd: Bool, +need_empty: Bool) -> Nat:
  +base = Nat.add(Nat.add(bound, 2n), gap_choices)
  enumerate_open_codes(Nat.pow(base, 1n+columns), columns, base, bound, max_height,
    roles, odd, need_empty)

def open_profile_matches(+bound: Nat, +max_height: Nat, +gap_choices: Nat,
  +columns: Nat, +roles: Gap.Roles) -> Bool:
  Bool.and(Nat.is_eq(Gap.open_column_weight(max_height, bound, gap_choices, columns,
      roles, False{}, False{}), expanded_open(columns, bound, max_height, gap_choices,
        roles, False{}, False{})),
    Bool.and(Nat.is_eq(Gap.open_column_weight(max_height, bound, gap_choices, columns,
        roles, False{}, True{}), expanded_open(columns, bound, max_height, gap_choices,
          roles, False{}, True{})),
      Bool.and(Nat.is_eq(Gap.open_column_weight(max_height, bound, gap_choices, columns,
          roles, True{}, False{}), expanded_open(columns, bound, max_height, gap_choices,
            roles, True{}, False{})),
        Nat.is_eq(Gap.open_column_weight(max_height, bound, gap_choices, columns,
          roles, True{}, True{}), expanded_open(columns, bound, max_height, gap_choices,
            roles, True{}, True{})))))

def open_role_profiles_through(+bound: Nat, +max_height: Nat, +gap_choices: Nat,
  +columns: Nat, +roles: Gap.Roles) -> Bool:
  match max_height:
    case 0n: open_profile_matches(bound, 0n, gap_choices, columns, roles)
    case 1n+remaining:
      Bool.and(open_profile_matches(bound, 1n+remaining, gap_choices, columns, roles),
        open_role_profiles_through(bound, remaining, gap_choices, columns, roles))

def open_all_roles(+bound: Nat, +gap_choices: Nat, +columns: Nat) -> Bool:
  Bool.and(open_role_profiles_through(bound, bound, gap_choices, columns, Gap.NeedBoth{}),
    Bool.and(open_role_profiles_through(bound, bound, gap_choices, columns, Gap.NeedSolid{False{}}),
      Bool.and(open_role_profiles_through(bound, bound, gap_choices, columns, Gap.NeedSolid{True{}}),
        Bool.and(open_role_profiles_through(bound, bound, gap_choices, columns, Gap.NeedGap{False{}}),
          Bool.and(open_role_profiles_through(bound, bound, gap_choices, columns, Gap.NeedGap{True{}}),
            Bool.and(open_role_profiles_through(bound, bound, gap_choices, columns, Gap.Complete{}),
              open_role_profiles_through(bound, bound, gap_choices, columns, Gap.Rejected{})))))))

def open_through_columns(+bound: Nat, +gap_choices: Nat, +columns: Nat) -> Bool:
  match columns:
    case 0n: open_all_roles(bound, gap_choices, columns)
    case 1n+remaining:
      Bool.and(open_all_roles(bound, gap_choices, columns),
        open_through_columns(bound, gap_choices, remaining))

def open_through_gaps(+bound: Nat, +gap_choices: Nat) -> Bool:
  match gap_choices:
    case 0n: open_through_columns(bound, gap_choices, 4n)
    case 1n+remaining:
      Bool.and(open_through_columns(bound, gap_choices, 4n),
        open_through_gaps(bound, remaining))

def open_through_bounds(+bound: Nat) -> Bool:
  match bound:
    case 0n: open_through_gaps(bound, 2n)
    case 1n+remaining:
      Bool.and(open_through_gaps(bound, 2n), open_through_bounds(remaining))

# Independent oracle: count zeros in concrete 0/1 prefix and suffix masks,
# then accept exactly the completions with one lower zero in total.
def lower_zero_count(+bits: Nat, +code: Nat) -> Nat:
  match bits:
    case 0n: 0n
    case 1n+remaining:
      +zero = Bool.pick(Nat, Nat.is_eq(Nat.mod(code, 2n), 0n), 1n, 0n)
      Nat.add(zero, lower_zero_count(remaining, Nat.div(code, 2n)))

def enumerate_lower_completions(+codes: Nat, +suffix_bits: Nat, +prefix_zeros: Nat,
  +already_found: Bool) -> Nat:
  match codes:
    case 0n: 0n
    case 1n+remaining:
      +before_suffix = Nat.add(prefix_zeros, Bool.pick(Nat, already_found, 1n, 0n))
      +all_zeros = Nat.add(before_suffix, lower_zero_count(suffix_bits, remaining))
      Nat.add(enumerate_lower_completions(remaining, suffix_bits, prefix_zeros, already_found),
        Bool.pick(Nat, Nat.is_eq(all_zeros, 1n), 1n, 0n))

def expected_lower_completions(+suffix_bits: Nat, +prefix_zeros: Nat, already_found: Bool) -> Nat:
  match prefix_zeros already_found:
    case 0n False{}: Gap.fixed_highest_hole_lower_suffix_count(suffix_bits, False{})
    case 1n False{}: Gap.fixed_highest_hole_lower_suffix_count(suffix_bits, True{})
    case _ False{}: 0n
    case 0n True{}: Gap.fixed_highest_hole_lower_suffix_count(suffix_bits, True{})
    case _ True{}: 0n

def lower_prefix_matches(+prefix_bits: Nat, +prefix_code: Nat, +remaining_bits: Nat,
  +already_found: Bool) -> Bool:
  +prefix_zeros = lower_zero_count(prefix_bits, prefix_code)
  Nat.is_eq(enumerate_lower_completions(Nat.pow(2n, remaining_bits), remaining_bits,
      prefix_zeros, already_found),
    expected_lower_completions(remaining_bits, prefix_zeros, already_found))

def lower_prefix_codes_match(+codes: Nat, +prefix_bits: Nat, +remaining_bits: Nat,
  +already_found: Bool) -> Bool:
  match codes:
    case 0n: True{}
    case 1n+remaining:
      Bool.and(lower_prefix_matches(prefix_bits, remaining, remaining_bits, already_found),
        lower_prefix_codes_match(remaining, prefix_bits, remaining_bits, already_found))

def lower_prefix_states_match(+prefix_bits: Nat, +remaining_bits: Nat) -> Bool:
  +codes = Nat.pow(2n, prefix_bits)
  Bool.and(lower_prefix_codes_match(codes, prefix_bits, remaining_bits, False{}),
    lower_prefix_codes_match(codes, prefix_bits, remaining_bits, True{}))

def fixed_gap_prefix_oracle(+prefix_bits: Nat, +remaining_bits: Nat) -> Bool:
  match prefix_bits:
    case 0n: lower_prefix_states_match(0n, remaining_bits)
    case 1n+remaining:
      Bool.and(lower_prefix_states_match(1n+remaining, remaining_bits),
        fixed_gap_prefix_oracle(remaining, 1n+remaining_bits))

# Cap controls use direct shape weights. The existing lower-prefix oracle
# independently enumerates concrete masks for the one-lower-zero suffix.
def fixed_cap_control(+lower_rows: Nat, +upper_rows: Nat,
  +solid_weight: Nat, +gap_weight: Nat) -> Bool:
  +root = Gap.fixed_y_cap_weight(lower_rows, Gap.Above{upper_rows}, solid_weight, gap_weight)
  +expected = Nat.add(solid_weight, Nat.mul(gap_weight, lower_rows))
  +empty_at_y = Gap.fixed_y_cap_weight(lower_rows,
    Gap.fixed_y_cap_step(lower_rows, Gap.Above{0n}, False{}), solid_weight, gap_weight)
  +filled_at_y = Gap.fixed_y_cap_weight(lower_rows,
    Gap.fixed_y_cap_step(lower_rows, Gap.Above{0n}, True{}), solid_weight, gap_weight)
  +forced_empty = Gap.fixed_y_cap_weight(lower_rows,
    Gap.fixed_y_cap_step(lower_rows, Gap.Above{1n+upper_rows}, False{}), solid_weight, gap_weight)
  +forced_filled = Gap.fixed_y_cap_weight(lower_rows,
    Gap.fixed_y_cap_step(lower_rows, Gap.Above{1n+upper_rows}, True{}), solid_weight, gap_weight)
  Bool.and(Nat.is_eq(root, expected),
    Bool.and(Nat.is_eq(empty_at_y, Nat.mul(gap_weight, lower_rows)),
      Bool.and(Nat.is_eq(filled_at_y, solid_weight),
        Bool.and(Nat.is_eq(forced_empty, 0n), Nat.is_eq(forced_filled, expected)))))

def fixed_cap_controls(+lower_rows: Nat, +upper_rows: Nat,
  +solid_weight: Nat, +gap_weight: Nat) -> Bool:
  match lower_rows:
    case 0n: fixed_cap_control(0n, upper_rows, solid_weight, gap_weight)
    case 1n+remaining:
      Bool.and(fixed_cap_control(1n+remaining, upper_rows, solid_weight, gap_weight),
        fixed_cap_controls(remaining, upper_rows, solid_weight, gap_weight))

def fixed_cap_controls_upper(+upper_rows: Nat, +lower_rows: Nat,
  +solid_weight: Nat, +gap_weight: Nat) -> Bool:
  match upper_rows:
    case 0n: fixed_cap_controls(lower_rows, 0n, solid_weight, gap_weight)
    case 1n+remaining:
      Bool.and(fixed_cap_controls(lower_rows, 1n+remaining, solid_weight, gap_weight),
        fixed_cap_controls_upper(remaining, lower_rows, solid_weight, gap_weight))

def fixed_cap_small_controls() -> Bool:
  Bool.and(fixed_cap_controls_upper(3n, 6n, 3n, 5n),
    Bool.and(fixed_cap_controls_upper(3n, 6n, 0n, 4n),
      fixed_cap_controls_upper(3n, 6n, 2n, 0n)))

# Decimal ground values are written once here. Large outputs use bounded
# literals and Nat operations because Bend source Nat literals are U32-sized.
def expected_lower(+highest_hole: Nat) -> Nat:
  match highest_hole:
    case 16n: 1340395073n
    case 17n: 2022101567n
    case 18n: 2981801233n
    case _: 0n

def expected_bucket(+highest_hole: Nat) -> Nat:
  match highest_hole:
    case 16n: Nat.add(Nat.mul(15441n, 100000000n), 35124096n)
    case 17n: Nat.add(Nat.mul(24750n, 100000000n), 52318008n)
    case 18n: Nat.add(Nat.mul(38644n, 100000000n), 14397968n)
    case _: 0n

def fixed_y_top_bit_partition_matches(+y: Nat) -> Bool:
  +roles: Gap.Roles = Gap.NeedBoth{}
  +remaining_upper_rows = Nat.sub(18n, y)
  +solid_weight = Gap.height_completion_weight(y, y, 9n,
    Gap.solid_column(roles), False{}, True{})
  +gap_weight = Gap.height_completion_weight(y, y, 9n,
    Gap.gap_column(roles), False{}, True{})
  +partition = Nat.add(Gap.open_column_weight(y, y, y, 9n, roles, False{}, True{}),
    Gap.fixed_y_cap_weight(y, Gap.Above{remaining_upper_rows}, solid_weight, gap_weight))
  Nat.is_eq(Gap.height_family_bucket(y), partition)

def expected_total() -> Nat:
  Nat.add(expected_bucket(16n), Nat.add(expected_bucket(17n), expected_bucket(18n)))

def lower_roots() -> Bool:
  Bool.and(Nat.is_eq(Gap.height_word_count(16n, 8n, False{}, True{}), expected_lower(16n)),
    Bool.and(Nat.is_eq(Gap.height_word_count(17n, 8n, False{}, True{}), expected_lower(17n)),
      Nat.is_eq(Gap.height_word_count(18n, 8n, False{}, True{}), expected_lower(18n))))

def bucket_roots() -> Bool:
  Bool.and(Nat.is_eq(Gap.height_family_bucket(16n), expected_bucket(16n)),
    Bool.and(Nat.is_eq(Gap.height_family_bucket(17n), expected_bucket(17n)),
      Bool.and(Nat.is_eq(Gap.height_family_bucket(18n), expected_bucket(18n)),
        Bool.and(fixed_y_top_bit_partition_matches(16n),
          Bool.and(fixed_y_top_bit_partition_matches(17n),
            fixed_y_top_bit_partition_matches(18n))))))

def total_root() -> Bool:
  Nat.is_eq(Nat.add(Gap.height_family_bucket(16n),
    Nat.add(Gap.height_family_bucket(17n), Gap.height_family_bucket(18n))), expected_total())

def edge_cases() -> Bool:
  Bool.and(Nat.is_eq(Gap.height_word_count(7n, 0n, False{}, False{}), 1n),
    Bool.and(Nat.is_eq(Gap.height_word_count(7n, 0n, False{}, True{}), 0n),
      Bool.and(Nat.is_eq(Gap.height_word_count(7n, 0n, True{}, False{}), 0n),
        Bool.and(Nat.is_eq(Gap.height_word_count(0n, 0n, False{}, True{}), 0n),
          Bool.and(Nat.is_eq(Gap.height_word_count(0n, 6n, False{}, False{}), 1n),
            Bool.and(Nat.is_eq(Gap.height_word_count(0n, 6n, False{}, True{}), 1n),
              Bool.and(Nat.is_eq(Gap.height_word_count(0n, 6n, True{}, False{}), 0n),
                Nat.is_eq(Gap.height_word_count(0n, 6n, True{}, True{}), 0n))))))))

def show_bucket(+height: Nat) -> IO(Unit):
  do IO<Unit>:
    IO.print(String.concat(["y=", Nat.show(height), " lower=", Nat.show(Gap.height_word_count(height, 8n, False{}, True{})),
      " weighted=", Nat.show(Gap.height_family_bucket(height))]))

def finish(check: Bool) -> IO(Unit):
  match check:
    case True{}: IO.print(String.concat(["height, role-option, open-column, fixed-gap oracle and fixed-cap controls agree; 10x20 total=", Nat.show(expected_total())]))
    case False{}: IO.die(Unit, 1, "Height-count differential failed")

def main() -> IO(Unit):
  do IO<Unit>:
    show_bucket(16n)
    show_bucket(17n)
    show_bucket(18n)
    finish(Bool.and(small_oracle(4n), Bool.and(options_through_bounds(2n),
      Bool.and(open_through_bounds(2n), Bool.and(edge_cases(),
        Bool.and(fixed_gap_prefix_oracle(6n, 0n),
          Bool.and(fixed_cap_small_controls(),
            Bool.and(lower_roots(), Bool.and(bucket_roots(), total_root())))))))))
