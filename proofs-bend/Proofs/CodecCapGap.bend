import Base
import ../Tetris/CodecCapGap.bend as Gap
import ./Arithmetic.bend as A
import ./GameHistory.bend as History
import ./CodecFactorOrder.bend as FactorOrder
import ./CodecConvolution.bend as Conv
import ./CodecWide.bend as Wide
import ./CodecArithmetic.bend as ArithmeticProofs
import ./CodecArithmeticLaws.bend as HeightLaws
import ../Tetris/CodecArithmetic.bend as HeightArithmetic
import ../Tetris/CodecHoleFree.bend as HoleFree

import ./CodecCapGapLaws.bend as Laws

def exchange(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(c, a), Nat.add(b, d)) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))),
    A.add_assoc(a, b, Nat.add(c, d))) : {_ == Nat.add(Nat.add(c, a), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(b, Nat.add(c, d)), Nat.add(c, Nat.add(b, d)),
    A.add_swap(b, c, d)) : {Nat.add(a, _) == Nat.add(Nat.add(c, a), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(a, Nat.add(c, Nat.add(b, d))), Nat.add(c, Nat.add(a, Nat.add(b, d))),
    A.add_swap(a, c, Nat.add(b, d))) : {_ == Nat.add(Nat.add(c, a), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(c, a), Nat.add(b, d)), Nat.add(c, Nat.add(a, Nat.add(b, d))), A.add_assoc(c, a, Nat.add(b, d))) : {Nat.add(c, Nat.add(a, Nat.add(b, d))) == _ : Nat}
  {==}

def Laws.codec_cap_gap_pair_count_exact(upper, lower):
  match upper:
    case 0n: {==}
    case 1n++left:
      +added = Nat.add(left, lower)
      %Laws.codec_cap_gap_pair_count_exact(left, lower) : {Gap.gap_pairs(1n+left, lower) == Nat.add(added, _) : Nat}
      exchange(lower, Nat.mul(left, lower), left, Gap.pair_count(left))

def Laws.codec_cap_gap_20_hole_masks():
  {==}

def double_add(+a: Nat, +b: Nat) -> {Nat.double(Nat.add(a, b)) == Nat.add(Nat.double(a), Nat.double(b)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+k:
      %double_add(k, b) : {2n+Nat.double(Nat.add(k, b)) == 2n+_ : Nat}
      {==}

def Laws.codec_cap_gap_placement_count_exact(columns):
  match columns:
    case 0n: {==}
    case 1n: {==}
    case 2n++left:
      %Laws.codec_cap_gap_placement_count_exact(1n+left) :
        {Gap.placements(2n+left) == Nat.add(Nat.double(left), _) : Nat}
      double_add(left, Gap.pair_count(left))

def Laws.codec_cap_gap_10x20_family_count():
  {==}

def Laws.codec_cap_gap_10_role_placements():
  {==}

def Laws.codec_cap_gap_shifted_positions_exact(left, right, remaining):
  {==}

def Laws.codec_cap_gap_suffix_terminal_exact(need, seen):
  match need seen:
    case Gap.Impossible{} _: {==}
    case Gap.NoneLeft{} False{}: {==}
    case Gap.NoneLeft{} True{}: {==}
    case Gap.OneLeft{} False{}: {==}
    case Gap.OneLeft{} True{}: {==}
    case Gap.TwoLeft{} False{}: {==}
    case Gap.TwoLeft{} True{}: {==}

def Laws.codec_cap_gap_suffix_upper_step_exact(upper, lower, need, seen):
  match need seen:
    case Gap.Impossible{} _: {==}
    case Gap.NoneLeft{} False{}: {==}
    case Gap.NoneLeft{} True{}: {==}
    case Gap.OneLeft{} False{}: {==}
    case Gap.OneLeft{} True{}: {==}
    case Gap.TwoLeft{} False{}:
      exchange(lower, Nat.mul(upper, lower), upper, Gap.pair_count(upper))
    case Gap.TwoLeft{} True{}: {==}

def Laws.codec_cap_gap_suffix_lower_step_exact(lower, need, seen):
  match need seen:
    case Gap.Impossible{} _: {==}
    case Gap.NoneLeft{} False{}: {==}
    case Gap.NoneLeft{} True{}: {==}
    case Gap.OneLeft{} False{}: {==}
    case Gap.OneLeft{} True{}: {==}
    case Gap.TwoLeft{} False{}: {==}
    case Gap.TwoLeft{} True{}: {==}

def double_as_sum(+value: Nat) -> {Nat.double(value) == Nat.add(value, value) : Nat}:
  match value:
    case 0n: {==}
    case 1n++left:
      %Equal.sym(Nat, Nat.add(left, 1n+left), 1n+Nat.add(left, left), A.add_succ(left, left)) :
        {2n+Nat.double(left) == 1n+_ : Nat}
      Equal.cong(Nat, Nat, value => 2n+value, Nat.double(left), Nat.add(left, left), double_as_sum(left))

def first_column(+columns: Nat, +weight: Nat) ->
  {Nat.mul(Gap.placements(1n+columns), weight) ==
    Nat.add(Nat.add(Nat.mul(Gap.available(True{}, columns), weight), Nat.mul(Gap.available(True{}, columns), weight)),
      Nat.mul(Gap.placements(columns), weight)) : Nat}:
  match columns:
    case 0n: {==}
    case 1n++left:
      +a = Nat.double(left)
      +b = Nat.double(Gap.pair_count(left))
      %Equal.sym(Nat, Nat.double(Nat.add(left, Gap.pair_count(left))), Nat.add(a, b),
        double_add(left, Gap.pair_count(left))) : {Nat.mul(_, weight) ==
          Nat.add(Nat.add(Nat.mul(left, weight), Nat.mul(left, weight)), Nat.mul(b, weight)) : Nat}
      %Equal.sym(Nat, Nat.mul(Nat.add(a, b), weight), Nat.add(Nat.mul(a, weight), Nat.mul(b, weight)),
        History.mul_add(a, b, weight)) : {_ ==
          Nat.add(Nat.add(Nat.mul(left, weight), Nat.mul(left, weight)), Nat.mul(b, weight)) : Nat}
      %Equal.sym(Nat, a, Nat.add(left, left), double_as_sum(left)) : {Nat.add(Nat.mul(_, weight), Nat.mul(b, weight)) ==
        Nat.add(Nat.add(Nat.mul(left, weight), Nat.mul(left, weight)), Nat.mul(b, weight)) : Nat}
      Equal.cong(Nat, Nat, scaled => Nat.add(scaled, Nat.mul(b, weight)), Nat.mul(Nat.add(left, left), weight),
        Nat.add(Nat.mul(left, weight), Nat.mul(left, weight)), History.mul_add(left, left, weight))

def Laws.codec_cap_gap_columns_terminal(roles, weight):
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedSolid{True{}}: {==}
    case Gap.NeedSolid{False{}}: {==}
    case Gap.NeedGap{True{}}: {==}
    case Gap.NeedGap{False{}}: {==}
    case Gap.Complete{}: {==}
    case Gap.Rejected{}: {==}

def Laws.codec_cap_gap_columns_step(columns, roles, weight):
  match roles:
    case Gap.NeedBoth{}: first_column(columns, weight)
    case Gap.NeedSolid{False{}}: {==}
    case Gap.NeedSolid{True{}}: {==}
    case Gap.NeedGap{False{}}:
      Equal.cong(Nat, Nat, coeff => Nat.add(coeff, Nat.mul(columns, weight)), weight,
        Nat.add(weight, 0n), Equal.sym(Nat, Nat.add(weight, 0n), weight, A.add_zero(weight)))
    case Gap.NeedGap{True{}}: {==}
    case Gap.Complete{}: {==}
    case Gap.Rejected{}: {==}

def opened_gap_at_end(+columns: Nat, +roles: Gap.Roles, +gap_masks: Nat, +need: Gap.Holes, +seen: Bool) ->
  {Gap.open_count(0n, 0n, Gap.continuation_weights(columns, roles, gap_masks), Gap.GappedRun{need, seen}) ==
    Gap.column_count(columns, Gap.close(roles, Gap.GappedRun{need, seen}), gap_masks) : Nat}:
  match need seen:
    case Gap.NoneLeft{} True{}: A.add_zero(Gap.column_count(columns, Gap.gap_column(roles), gap_masks))
    case Gap.NoneLeft{} False{}: {==}
    case Gap.OneLeft{} True{}: {==}
    case Gap.OneLeft{} False{}: {==}
    case Gap.TwoLeft{} True{}: {==}
    case Gap.TwoLeft{} False{}: {==}
    case Gap.Impossible{} _: {==}

def Laws.codec_cap_gap_open_close_exact(columns, roles, gap_masks, prefix):
  match prefix:
    case Gap.EmptyRun{}: {==}
    case Gap.SolidRun{}: A.add_zero(Gap.column_count(columns, Gap.solid_column(roles), gap_masks))
    case Gap.GappedRun{need, seen}: opened_gap_at_end(columns, roles, gap_masks, need, seen)
    case Gap.InvalidRun{}: {==}

def weighted_split(+total: Nat, +a: Nat, +b: Nat, +weight: Nat, split: {total == Nat.add(a, b) : Nat}) ->
  {Nat.mul(total, weight) == Nat.add(Nat.mul(a, weight), Nat.mul(b, weight)) : Nat}:
  %Equal.sym(Nat, total, Nat.add(a, b), split) : {Nat.mul(_, weight) == Nat.add(Nat.mul(a, weight), Nat.mul(b, weight)) : Nat}
  History.mul_add(a, b, weight)

def solid_split(+total: Nat, +a: Nat, +b: Nat, +solid: Nat, +weight: Nat,
  split: {total == Nat.add(a, b) : Nat}) ->
  {Nat.add(solid, Nat.mul(total, weight)) == Nat.add(Nat.mul(a, weight), Nat.add(solid, Nat.mul(b, weight))) : Nat}:
  %Equal.sym(Nat, Nat.mul(total, weight), Nat.add(Nat.mul(a, weight), Nat.mul(b, weight)), weighted_split(total, a, b, weight, split)) :
    {Nat.add(solid, _) == Nat.add(Nat.mul(a, weight), Nat.add(solid, Nat.mul(b, weight))) : Nat}
  A.add_swap(solid, Nat.mul(a, weight), Nat.mul(b, weight))

def Laws.codec_cap_gap_open_upper_exact(upper, lower, weights, prefix):
  Gap.Weights{+empty, solid, +gapped} = weights
  match prefix:
    case Gap.EmptyRun{}: Equal.sym(Nat, Nat.add(empty, 0n), empty, A.add_zero(empty))
    case Gap.SolidRun{}:
      solid_split(Gap.gap_pairs(1n+upper, lower), Nat.add(upper, lower), Gap.gap_pairs(upper, lower), solid, gapped,
        Laws.codec_cap_gap_suffix_upper_step_exact(upper, lower, Gap.TwoLeft{}, False{}))
    case Gap.GappedRun{+need, +seen}:
      weighted_split(Gap.suffix_count(1n+upper, lower, need, seen),
        Gap.suffix_count(upper, lower, Gap.after_hole(need), True{}), Gap.suffix_count(upper, lower, need, seen), gapped,
        Laws.codec_cap_gap_suffix_upper_step_exact(upper, lower, need, seen))
    case Gap.InvalidRun{}: {==}

def Laws.codec_cap_gap_open_lower_exact(lower, weights, prefix):
  Gap.Weights{+empty, solid, +gapped} = weights
  match prefix:
    case Gap.EmptyRun{}: Equal.sym(Nat, Nat.add(empty, 0n), empty, A.add_zero(empty))
    case Gap.SolidRun{}: {==}
    case Gap.GappedRun{+need, +seen}:
      weighted_split(Gap.suffix_count(0n, 1n+lower, need, seen),
        Gap.suffix_count(0n, lower, Gap.after_hole(need), seen), Gap.suffix_count(0n, lower, need, seen), gapped,
        Laws.codec_cap_gap_suffix_lower_step_exact(lower, need, seen))
    case Gap.InvalidRun{}: {==}

def Laws.codec_cap_gap_open_first_exact(upper, lower, columns, roles):
  +masks = Gap.gap_pairs(upper, lower)
  +gaps = Gap.column_count(columns, Gap.gap_column(roles), masks)
  +solids = Gap.column_count(columns, Gap.solid_column(roles), masks)
  +empties = Gap.column_count(columns, Gap.empty_column(roles), masks)
  %Equal.sym(Nat, Gap.column_count(1n+columns, roles, masks), Nat.add(Nat.add(solids, Nat.mul(gaps, masks)), empties), Laws.codec_cap_gap_columns_step(columns, roles, masks)) :
    {_ == Nat.add(Nat.add(solids, Nat.mul(masks, gaps)), empties) : Nat}
  Equal.cong(Nat, Nat, g => Nat.add(Nat.add(solids, g), empties), Nat.mul(gaps, masks),
    Nat.mul(masks, gaps), FactorOrder.mul_comm(gaps, masks))

def open_or_close_exact(+upper: Nat, +lower: Nat, +columns: Nat, +roles: Gap.Roles,
  +u: Nat, +l: Nat, +column: Gap.Column) ->
  {Gap.open_count(u, l, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), column) ==
    Gap.cursor_count(upper, lower, Gap.open_or_close(columns, roles, u, l, column)) : Nat}:
  match u l:
    case 0n 0n: Laws.codec_cap_gap_open_close_exact(columns, roles, Gap.gap_pairs(upper, lower), column)
    case 0n 1n+left: {==}
    case 1n+left _: {==}

def replace_children(+total: Nat, +empty: Nat, +filled: Nat, +new_empty: Nat, +new_filled: Nat,
  equation: {total == Nat.add(empty, filled) : Nat}, left: {empty == new_empty : Nat},
  right: {filled == new_filled : Nat}) -> {total == Nat.add(new_empty, new_filled) : Nat}:
  %left : {total == Nat.add(_, new_filled) : Nat}
  %right : {total == Nat.add(empty, _) : Nat}
  equation

def open_or_close_split(+upper: Nat, +lower: Nat, +columns: Nat, +roles: Gap.Roles, +u: Nat, +l: Nat,
  +empty: Gap.Column, +filled: Gap.Column, +total: Nat,
  split: {total == Nat.add(Gap.open_count(u, l, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), empty),
    Gap.open_count(u, l, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), filled)) : Nat}) ->
  {total == Nat.add(Gap.cursor_count(upper, lower, Gap.open_or_close(columns, roles, u, l, empty)),
    Gap.cursor_count(upper, lower, Gap.open_or_close(columns, roles, u, l, filled))) : Nat}:
  +weights = Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower))
  replace_children(total, Gap.open_count(u, l, weights, empty), Gap.open_count(u, l, weights, filled),
    Gap.cursor_count(upper, lower, Gap.open_or_close(columns, roles, u, l, empty)),
    Gap.cursor_count(upper, lower, Gap.open_or_close(columns, roles, u, l, filled)), split,
    open_or_close_exact(upper, lower, columns, roles, u, l, empty),
    open_or_close_exact(upper, lower, columns, roles, u, l, filled))

def Laws.codec_cap_gap_cursor_start_exact(upper, lower, columns, roles):
  +weights = Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower))
  +empty = Gap.open_count(upper, lower, weights, Gap.first_bit(False{}))
  +solid = Gap.open_count(upper, lower, weights, Gap.first_bit(True{}))
  +total = Gap.cursor_count(upper, lower, Gap.Across{1n+columns, roles})
  open_or_close_split(upper, lower, columns, roles, upper, lower, Gap.first_bit(False{}), Gap.first_bit(True{}),
    total, Equal.trans(Nat, total, Nat.add(solid, empty), Nat.add(empty, solid),
      Laws.codec_cap_gap_open_first_exact(upper, lower, columns, roles), A.add_comm(solid, empty)))

def Laws.codec_cap_gap_cursor_upper_exact(upper, lower, columns, roles, u, l, column):
  open_or_close_split(upper, lower, columns, roles, u, l,
    Gap.next_bit(column, True{}, False{}), Gap.next_bit(column, True{}, True{}),
    Gap.cursor_count(upper, lower, Gap.Within{columns, roles, 1n+u, l, column}),
    Laws.codec_cap_gap_open_upper_exact(u, l, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), column))

def Laws.codec_cap_gap_cursor_lower_exact(upper, lower, columns, roles, l, column):
  open_or_close_split(upper, lower, columns, roles, 0n, l,
    Gap.next_bit(column, False{}, False{}), Gap.next_bit(column, False{}, True{}),
    Gap.cursor_count(upper, lower, Gap.Within{columns, roles, 0n, 1n+l, column}),
    Laws.codec_cap_gap_open_lower_exact(l, Gap.continuation_weights(columns, roles, Gap.gap_pairs(upper, lower)), column))

def Laws.codec_cap_gap_cursor_terminal_exact(upper, lower, roles):
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedSolid{False{}}: {==}
    case Gap.NeedSolid{True{}}: {==}
    case Gap.NeedGap{False{}}: {==}
    case Gap.NeedGap{True{}}: {==}
    case Gap.Complete{}: {==}
    case Gap.Rejected{}: {==}

def zero_scaled_zero(+factor: Nat) -> {Nat.add(Nat.mul(factor, 0n), 0n) == 0n : Nat}:
  Equal.trans(Nat, Nat.add(Nat.mul(factor, 0n), 0n), Nat.mul(factor, 0n), 0n,
    A.add_zero(Nat.mul(factor, 0n)), Conv.mul_zero(factor))

def Laws.codec_cap_gap_weighted_height_count_exact(bound, cap_choices, ordinary_columns, odd, need_empty):
  match cap_choices:
    case 0n: {==}
    case 1n+remaining: {==}

def height_weight_at_factor_exact(+ordinary_prefix_count: Nat, +bound: Nat, +gap_choices: Nat,
  +columns: Nat, +roles: Gap.Roles, +odd: Bool, +need_empty: Bool) ->
  {Gap.height_weight_at(ordinary_prefix_count, bound, gap_choices, columns, roles, odd, need_empty) ==
    Laws.factorized_height_weight_at(ordinary_prefix_count, bound, gap_choices, columns,
      roles, odd, need_empty) : Nat}:
  match columns roles:
    case 0n Gap.NeedBoth{}: {==}
    case 1n Gap.NeedBoth{}: {==}
    case 2n+remaining Gap.NeedBoth{}:
      Laws.codec_cap_gap_weighted_height_count_exact(bound,
        Gap.column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, remaining), odd, need_empty)
    case 0n Gap.NeedSolid{_}: {==}
    case 1n+remaining Gap.NeedSolid{_}:
      Laws.codec_cap_gap_weighted_height_count_exact(bound,
        Gap.column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, remaining), odd, need_empty)
    case 0n Gap.NeedGap{_}: {==}
    case 1n+remaining Gap.NeedGap{_}:
      Laws.codec_cap_gap_weighted_height_count_exact(bound,
        Gap.column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, remaining), odd, need_empty)
    case _ Gap.Complete{}:
      Laws.codec_cap_gap_weighted_height_count_exact(bound,
        Gap.column_count(columns, roles, gap_choices),
        Nat.add(ordinary_prefix_count, columns), odd, need_empty)
    case _ Gap.Rejected{}: {==}

def height_sum_step_exact(+remaining: Nat, +zero: Nat, +even: Nat, +odd: Nat) ->
  {HeightArithmetic.height_sum(1n+remaining, zero, even, odd) ==
    Nat.add(HeightArithmetic.height_sum(remaining, zero, even, odd),
      ArithmeticProofs.by_parity(HoleFree.parity(1n+remaining), even, odd)) : Nat}:
  +whole_flag = HoleFree.parity(1n+remaining)
  +tail_flag = HoleFree.parity(remaining)
  +tail_toggle = Equal.trans(Bool, Bool.not(whole_flag), Bool.not(Bool.not(tail_flag)), tail_flag,
    Equal.cong(Bool, Bool, bit => Bool.not(bit), whole_flag, Bool.not(tail_flag), {==}),
    ArithmeticProofs.involution(tail_flag))
  +tail_scan = Equal.trans(Nat,
    ArithmeticProofs.scan(remaining, zero, even, odd, Bool.not(whole_flag)),
    ArithmeticProofs.scan(remaining, zero, even, odd, tail_flag),
    HeightArithmetic.height_sum(remaining, zero, even, odd),
    Equal.cong(Bool, Nat, bit => ArithmeticProofs.scan(remaining, zero, even, odd, bit),
      Bool.not(whole_flag), tail_flag, tail_toggle),
    ArithmeticProofs.pairs_exact(remaining, zero, even, odd))
  +expanded = Equal.trans(Nat,
    HeightArithmetic.height_sum(1n+remaining, zero, even, odd),
    ArithmeticProofs.scan(1n+remaining, zero, even, odd, whole_flag),
    Nat.add(ArithmeticProofs.scan(remaining, zero, even, odd, Bool.not(whole_flag)),
      ArithmeticProofs.by_parity(whole_flag, even, odd)),
    Equal.sym(Nat, ArithmeticProofs.scan(1n+remaining, zero, even, odd, whole_flag),
      HeightArithmetic.height_sum(1n+remaining, zero, even, odd),
      ArithmeticProofs.pairs_exact(1n+remaining, zero, even, odd)),
    {==})
  Equal.trans(Nat,
    HeightArithmetic.height_sum(1n+remaining, zero, even, odd),
    Nat.add(ArithmeticProofs.scan(remaining, zero, even, odd, Bool.not(whole_flag)),
      ArithmeticProofs.by_parity(whole_flag, even, odd)),
    Nat.add(HeightArithmetic.height_sum(remaining, zero, even, odd),
      ArithmeticProofs.by_parity(whole_flag, even, odd)),
    expanded,
    Equal.cong(Nat, Nat, value => Nat.add(value, ArithmeticProofs.by_parity(whole_flag, even, odd)),
      ArithmeticProofs.scan(remaining, zero, even, odd, Bool.not(whole_flag)),
      HeightArithmetic.height_sum(remaining, zero, even, odd), tail_scan))

def gap_scale_swap(+a: Nat, +b: Nat, +c: Nat) ->
  {Nat.mul(a, Nat.mul(b, c)) == Nat.mul(b, Nat.mul(a, c)) : Nat}:
  Equal.trans(Nat, Nat.mul(a, Nat.mul(b, c)), Nat.mul(Nat.mul(a, b), c), Nat.mul(b, Nat.mul(a, c)),
    Equal.sym(Nat, Nat.mul(Nat.mul(a, b), c), Nat.mul(a, Nat.mul(b, c)), Wide.mul_assoc(a, b, c)),
    Equal.trans(Nat, Nat.mul(Nat.mul(a, b), c), Nat.mul(Nat.mul(b, a), c), Nat.mul(b, Nat.mul(a, c)),
      Equal.cong(Nat, Nat, value => Nat.mul(value, c), Nat.mul(a, b), Nat.mul(b, a), FactorOrder.mul_comm(a, b)),
      Wide.mul_assoc(b, a, c)))

def scaled_column_split(+columns: Nat, +roles: Gap.Roles, +gap_choices: Nat, +weight: Nat) ->
  {Nat.mul(Gap.column_count(1n+columns, roles, gap_choices), weight) ==
    Nat.add(Nat.mul(Gap.column_count(columns, Gap.solid_column(roles), gap_choices), weight),
      Nat.add(Nat.mul(gap_choices,
        Nat.mul(Gap.column_count(columns, Gap.gap_column(roles), gap_choices), weight)),
        Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight))) : Nat}:
  +solid = Gap.column_count(columns, Gap.solid_column(roles), gap_choices)
  +gapped = Gap.column_count(columns, Gap.gap_column(roles), gap_choices)
  +empty = Gap.column_count(columns, Gap.empty_column(roles), gap_choices)
  +base = Nat.add(solid, Nat.mul(gapped, gap_choices))
  +rest = Nat.mul(empty, weight)
  +weighted = weighted_split(Gap.column_count(1n+columns, roles, gap_choices), base, empty, weight,
    Laws.codec_cap_gap_columns_step(columns, roles, gap_choices))
  +distributed = Equal.cong(Nat, Nat, value => Nat.add(value, rest),
    Nat.mul(base, weight), Nat.add(Nat.mul(solid, weight), Nat.mul(Nat.mul(gapped, gap_choices), weight)),
    History.mul_add(solid, Nat.mul(gapped, gap_choices), weight))
  +gap_product = Equal.trans(Nat, Nat.mul(Nat.mul(gapped, gap_choices), weight),
    Nat.mul(gapped, Nat.mul(gap_choices, weight)), Nat.mul(gap_choices, Nat.mul(gapped, weight)),
    Wide.mul_assoc(gapped, gap_choices, weight), gap_scale_swap(gapped, gap_choices, weight))
  +ordered = Equal.cong(Nat, Nat,
    value => Nat.add(Nat.add(Nat.mul(solid, weight), value), rest),
    Nat.mul(Nat.mul(gapped, gap_choices), weight), Nat.mul(gap_choices, Nat.mul(gapped, weight)), gap_product)
  Equal.trans(Nat,
    Nat.mul(Gap.column_count(1n+columns, roles, gap_choices), weight),
    Nat.add(Nat.add(Nat.mul(solid, weight), Nat.mul(Nat.mul(gapped, gap_choices), weight)), rest),
    Nat.add(Nat.mul(solid, weight), Nat.add(Nat.mul(gap_choices, Nat.mul(gapped, weight)), rest)),
    Equal.trans(Nat,
      Nat.mul(Gap.column_count(1n+columns, roles, gap_choices), weight),
      Nat.add(Nat.mul(base, weight), rest),
      Nat.add(Nat.add(Nat.mul(solid, weight), Nat.mul(Nat.mul(gapped, gap_choices), weight)), rest),
      weighted, distributed),
    Equal.trans(Nat,
      Nat.add(Nat.add(Nat.mul(solid, weight), Nat.mul(Nat.mul(gapped, gap_choices), weight)), rest),
      Nat.add(Nat.add(Nat.mul(solid, weight), Nat.mul(gap_choices, Nat.mul(gapped, weight))), rest),
      Nat.add(Nat.mul(solid, weight), Nat.add(Nat.mul(gap_choices, Nat.mul(gapped, weight)), rest)),
      ordered, A.add_assoc(Nat.mul(solid, weight), Nat.mul(gap_choices, Nat.mul(gapped, weight)), rest)))

def sum_branch_cong(+solid_left: Nat, +gap_left: Nat, +ordinary_left: Nat,
  +solid_right: Nat, +gap_right: Nat, +ordinary_right: Nat, +gap_choices: Nat,
  solid_eq: {solid_left == solid_right : Nat}, gap_eq: {gap_left == gap_right : Nat},
  ordinary_eq: {ordinary_left == ordinary_right : Nat}) ->
  {Nat.add(solid_left, Nat.add(Nat.mul(gap_choices, gap_left), ordinary_left)) ==
    Nat.add(solid_right, Nat.add(Nat.mul(gap_choices, gap_right), ordinary_right)) : Nat}:
  +gap_scaled = Equal.cong(Nat, Nat, value => Nat.mul(gap_choices, value), gap_left, gap_right, gap_eq)
  +inner = Equal.trans(Nat, Nat.add(Nat.mul(gap_choices, gap_left), ordinary_left),
    Nat.add(Nat.mul(gap_choices, gap_right), ordinary_left),
    Nat.add(Nat.mul(gap_choices, gap_right), ordinary_right),
    Equal.cong(Nat, Nat, value => Nat.add(value, ordinary_left),
      Nat.mul(gap_choices, gap_left), Nat.mul(gap_choices, gap_right), gap_scaled),
    Equal.cong(Nat, Nat, value => Nat.add(Nat.mul(gap_choices, gap_right), value),
      ordinary_left, ordinary_right, ordinary_eq))
  Equal.trans(Nat, Nat.add(solid_left, Nat.add(Nat.mul(gap_choices, gap_left), ordinary_left)),
    Nat.add(solid_right, Nat.add(Nat.mul(gap_choices, gap_left), ordinary_left)),
    Nat.add(solid_right, Nat.add(Nat.mul(gap_choices, gap_right), ordinary_right)),
    Equal.cong(Nat, Nat, value => Nat.add(value, Nat.add(Nat.mul(gap_choices, gap_left), ordinary_left)),
      solid_left, solid_right, solid_eq),
    Equal.cong(Nat, Nat, value => Nat.add(solid_right, value),
      Nat.add(Nat.mul(gap_choices, gap_left), ordinary_left),
      Nat.add(Nat.mul(gap_choices, gap_right), ordinary_right), inner))

def lifted_completion_split(+bound: Nat, +gap_choices: Nat, +columns: Nat, +roles: Gap.Roles,
  +odd: Bool, +need_empty: Bool, +weight: Nat,
  left_factor: {Gap.height_completion_weight(bound, gap_choices, 1n+columns, roles, odd, need_empty) ==
    Nat.mul(Gap.column_count(1n+columns, roles, gap_choices), weight) : Nat},
  solid_factor: {Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty) ==
    Nat.mul(Gap.column_count(columns, Gap.solid_column(roles), gap_choices), weight) : Nat},
  gap_factor: {Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty) ==
    Nat.mul(Gap.column_count(columns, Gap.gap_column(roles), gap_choices), weight) : Nat},
  ordinary_factor: {Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty) ==
    Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight) : Nat}) ->
  {Gap.height_completion_weight(bound, gap_choices, 1n+columns, roles, odd, need_empty) ==
    Nat.add(Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty),
      Nat.add(Nat.mul(gap_choices,
        Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty))) : Nat}:
  Equal.trans(Nat,
    Gap.height_completion_weight(bound, gap_choices, 1n+columns, roles, odd, need_empty),
    Nat.mul(Gap.column_count(1n+columns, roles, gap_choices), weight),
    Nat.add(Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty),
      Nat.add(Nat.mul(gap_choices,
        Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty))),
    left_factor,
    Equal.trans(Nat,
      Nat.mul(Gap.column_count(1n+columns, roles, gap_choices), weight),
      Nat.add(Nat.mul(Gap.column_count(columns, Gap.solid_column(roles), gap_choices), weight),
        Nat.add(Nat.mul(gap_choices,
          Nat.mul(Gap.column_count(columns, Gap.gap_column(roles), gap_choices), weight)),
          Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight))),
      Nat.add(Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty),
        Nat.add(Nat.mul(gap_choices,
          Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty)),
          Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty))),
      scaled_column_split(columns, roles, gap_choices, weight),
      sum_branch_cong(
        Nat.mul(Gap.column_count(columns, Gap.solid_column(roles), gap_choices), weight),
        Nat.mul(Gap.column_count(columns, Gap.gap_column(roles), gap_choices), weight),
        Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight),
        Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty),
        Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
        gap_choices,
        Equal.sym(Nat,
          Gap.height_completion_weight(bound, gap_choices, columns, Gap.solid_column(roles), odd, need_empty),
          Nat.mul(Gap.column_count(columns, Gap.solid_column(roles), gap_choices), weight), solid_factor),
        Equal.sym(Nat,
          Gap.height_completion_weight(bound, gap_choices, columns, Gap.gap_column(roles), odd, need_empty),
          Nat.mul(Gap.column_count(columns, Gap.gap_column(roles), gap_choices), weight), gap_factor),
        Equal.sym(Nat,
          Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
          Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight), ordinary_factor))))

def Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns, roles, odd, need_empty):
  height_weight_at_factor_exact(0n, bound, gap_choices, columns, roles, odd, need_empty)

def ordinary_first_factor_from_prefix(+bound: Nat, +gap_choices: Nat, +columns: Nat,
  +roles: Gap.Roles, +odd: Bool, +need_empty: Bool, weight: Nat,
  profile_exact: {Laws.factorized_height_weight_at(1n, bound, gap_choices, columns,
    Gap.empty_column(roles), odd, need_empty) ==
    Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight) : Nat}) ->
  {Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty) ==
    Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight) : Nat}:
  +prefix_factor = height_weight_at_factor_exact(1n, bound, gap_choices, columns,
    Gap.empty_column(roles), odd, need_empty)
  Equal.trans(Nat, Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
    Laws.factorized_height_weight_at(1n, bound, gap_choices, columns,
      Gap.empty_column(roles), odd, need_empty),
    Nat.mul(Gap.column_count(columns, Gap.empty_column(roles), gap_choices), weight),
    prefix_factor, profile_exact)

def next_column_count_exact(+bound: Nat, +columns: Nat, +odd: Bool, +need_empty: Bool) ->
  {HeightArithmetic.column_count(bound, HeightArithmetic.count_only(columns, bound), odd, need_empty) ==
    Gap.height_word_count(bound, 1n+columns, odd, need_empty) : Nat}:
  match odd need_empty:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def open_column_mass_at_bound_exact(+bound: Nat, +columns: Nat, +odd: Bool, +need_empty: Bool) ->
  {Gap.open_column_mass(bound, bound, columns, odd, need_empty) ==
    Gap.height_word_count(bound, 1n+columns, odd, need_empty) : Nat}:
  +suffixes = HeightArithmetic.count_only(columns, bound)
  Equal.trans(Nat,
    Gap.open_column_mass(bound, bound, columns, odd, need_empty),
    HeightArithmetic.column_count(bound, suffixes, odd, need_empty),
    Gap.height_word_count(bound, 1n+columns, odd, need_empty),
    {==}, next_column_count_exact(bound, columns, odd, need_empty))

def height_prefix_full_bound_product_exact(+bound: Nat, +columns: Nat, +cap_choices: Nat,
  +odd: Bool, +need_empty: Bool) ->
  {Gap.height_prefix_weight(bound, bound, columns, cap_choices, odd, need_empty) ==
    Nat.mul(cap_choices, Gap.height_word_count(bound, 1n+columns, odd, need_empty)) : Nat}:
  match cap_choices:
    case 0n: {==}
    case 1n+remaining:
      Equal.cong(Nat, Nat, profile => Nat.mul(cap_choices, profile),
        Gap.open_column_mass(bound, bound, columns, odd, need_empty),
        Gap.height_word_count(bound, 1n+columns, odd, need_empty),
        open_column_mass_at_bound_exact(bound, columns, odd, need_empty))

def open_role_full_bound_product_exact(+bound: Nat, +columns: Nat, +cap_choices: Nat,
  +odd: Bool, +need_empty: Bool) ->
  {Gap.open_role_weight(bound, bound, columns, cap_choices, odd, need_empty) ==
    Nat.mul(cap_choices, Gap.height_word_count(bound, 1n+columns, odd, need_empty)) : Nat}:
  match cap_choices:
    case 0n: {==}
    case 1n+remaining:
      height_prefix_full_bound_product_exact(bound, columns, cap_choices, odd, need_empty)

def Laws.codec_cap_gap_open_column_full_bound_exact(bound, gap_choices, columns, roles, odd, need_empty):
  match columns roles:
    case 0n Gap.NeedBoth{}: {==}
    case 1n Gap.NeedBoth{}: {==}
    case 2n+remaining Gap.NeedBoth{}:
      +cap_factor = Gap.column_count(columns, Gap.empty_column(roles), gap_choices)
      +open_exact = open_role_full_bound_product_exact(bound, remaining, cap_factor, odd, need_empty)
      +first_exact = ordinary_first_factor_from_prefix(bound, gap_choices, columns, roles,
        odd, need_empty, Gap.height_word_count(bound, 1n+remaining, odd, need_empty), {==})
      Equal.trans(Nat,
        Gap.open_column_weight(bound, bound, gap_choices, columns, roles, odd, need_empty),
        Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+remaining, odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
        open_exact, Equal.sym(Nat,
          Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
          Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+remaining, odd, need_empty)), first_exact))
    case 0n Gap.NeedSolid{_}: {==}
    case 1n+remaining Gap.NeedSolid{_}:
      +cap_factor = Gap.column_count(columns, Gap.empty_column(roles), gap_choices)
      +open_exact = open_role_full_bound_product_exact(bound, remaining, cap_factor, odd, need_empty)
      +first_exact = ordinary_first_factor_from_prefix(bound, gap_choices, columns, roles,
        odd, need_empty, Gap.height_word_count(bound, 1n+remaining, odd, need_empty), {==})
      Equal.trans(Nat,
        Gap.open_column_weight(bound, bound, gap_choices, columns, roles, odd, need_empty),
        Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+remaining, odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
        open_exact, Equal.sym(Nat,
          Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
          Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+remaining, odd, need_empty)), first_exact))
    case 0n Gap.NeedGap{_}: {==}
    case 1n+remaining Gap.NeedGap{_}:
      +cap_factor = Gap.column_count(columns, Gap.empty_column(roles), gap_choices)
      +open_exact = open_role_full_bound_product_exact(bound, remaining, cap_factor, odd, need_empty)
      +first_exact = ordinary_first_factor_from_prefix(bound, gap_choices, columns, roles,
        odd, need_empty, Gap.height_word_count(bound, 1n+remaining, odd, need_empty), {==})
      Equal.trans(Nat,
        Gap.open_column_weight(bound, bound, gap_choices, columns, roles, odd, need_empty),
        Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+remaining, odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
        open_exact, Equal.sym(Nat,
          Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
          Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+remaining, odd, need_empty)), first_exact))
    case _ Gap.Complete{}:
      +cap_factor = Gap.column_count(columns, Gap.empty_column(roles), gap_choices)
      +open_exact = open_role_full_bound_product_exact(bound, columns, cap_factor, odd, need_empty)
      +first_exact = ordinary_first_factor_from_prefix(bound, gap_choices, columns, roles,
        odd, need_empty, Gap.height_word_count(bound, 1n+columns, odd, need_empty), {==})
      Equal.trans(Nat,
        Gap.open_column_weight(bound, bound, gap_choices, columns, roles, odd, need_empty),
        Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+columns, odd, need_empty)),
        Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
        open_exact, Equal.sym(Nat,
          Gap.ordinary_first_weight(bound, gap_choices, columns, roles, odd, need_empty),
          Nat.mul(cap_factor, Gap.height_word_count(bound, 1n+columns, odd, need_empty)), first_exact))
    case _ Gap.Rejected{}: {==}

def positive_height_choice_exact(+height_odd: Bool, +suffixes: HeightArithmetic.Counts,
  +odd: Bool, +need_empty: Bool) ->
  {ArithmeticProofs.by_parity(height_odd,
      HeightArithmetic.lookup(suffixes, odd, need_empty),
      HeightArithmetic.lookup(suffixes, Bool.not(odd), need_empty)) ==
    HeightArithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty) : Nat}:
  match height_odd:
    case False{}: {==}
    case True{}: {==}

def open_column_positive_height_weight_exact(+height_predecessor: Nat, +bound: Nat,
  +ordinary_columns: Nat, +cap_choices: Nat, +odd: Bool, +need_empty: Bool) ->
  {Gap.open_column_positive_height_weight(height_predecessor, bound, ordinary_columns,
      cap_choices, odd, need_empty) ==
    Nat.mul(cap_choices, HeightArithmetic.lookup(HeightArithmetic.count_only(ordinary_columns, bound),
      HoleFree.flip(odd, HoleFree.parity(1n+height_predecessor)), need_empty)) : Nat}:
  match cap_choices:
    case 0n: {==}
    case 1n+remaining:
      Equal.cong(Bool, Nat,
        height_odd => Nat.mul(cap_choices,
          HeightArithmetic.lookup(HeightArithmetic.count_only(ordinary_columns, bound),
            HoleFree.flip(odd, height_odd), need_empty)),
        HeightArithmetic.odd_rows(1n+height_predecessor),
        HoleFree.parity(1n+height_predecessor),
        HeightLaws.codec_arithmetic_height_parity(1n+height_predecessor))

def Laws.codec_cap_gap_height_prefix_bit_split_exact(remaining, bound, bounded_height,
  ordinary_columns, cap_choices, odd, need_empty):
  +suffixes = HeightArithmetic.count_only(ordinary_columns, bound)
  +zero_weight = HeightArithmetic.lookup(suffixes, odd, False{})
  +even_weight = HeightArithmetic.lookup(suffixes, odd, need_empty)
  +odd_weight = HeightArithmetic.lookup(suffixes, Bool.not(odd), need_empty)
  +height_odd = HoleFree.parity(1n+remaining)
  +choice = ArithmeticProofs.by_parity(height_odd, even_weight, odd_weight)
  +scaled_step = Equal.cong(Nat, Nat, profile => Nat.mul(cap_choices, profile),
    HeightArithmetic.height_sum(1n+remaining, zero_weight, even_weight, odd_weight),
    Nat.add(HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight), choice),
    height_sum_step_exact(remaining, zero_weight, even_weight, odd_weight))
  +distributed = Wide.mul_right_sum(cap_choices,
    HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight), choice)
  +choice_exact = positive_height_choice_exact(height_odd, suffixes, odd, need_empty)
  +fixed_weight = Equal.cong(Nat, Nat, value => Nat.mul(cap_choices, value), choice,
    HeightArithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty), choice_exact)
  +scaled_prefix_split = Equal.trans(Nat,
    Gap.height_prefix_weight(1n+remaining, bound, ordinary_columns, cap_choices, odd, need_empty),
    Nat.mul(cap_choices, HeightArithmetic.height_sum(1n+remaining, zero_weight, even_weight, odd_weight)),
    Nat.add(Nat.mul(cap_choices, HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)),
      Nat.mul(cap_choices, choice)),
    {==},
    Equal.trans(Nat,
      Nat.mul(cap_choices, HeightArithmetic.height_sum(1n+remaining, zero_weight, even_weight, odd_weight)),
      Nat.mul(cap_choices, Nat.add(HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight), choice)),
      Nat.add(Nat.mul(cap_choices, HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)),
        Nat.mul(cap_choices, choice)),
      scaled_step, distributed))
  +open_prefix_split = Equal.trans(Nat,
    Gap.height_prefix_weight(1n+remaining, bound, ordinary_columns, cap_choices, odd, need_empty),
    Nat.add(Nat.mul(cap_choices, HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)),
      Nat.mul(cap_choices, choice)),
    Nat.add(Nat.mul(cap_choices, HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)),
      Nat.mul(cap_choices, HeightArithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty))),
    scaled_prefix_split,
    Equal.cong(Nat, Nat, value => Nat.add(Nat.mul(cap_choices,
        HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)), value),
      Nat.mul(cap_choices, choice),
      Nat.mul(cap_choices, HeightArithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty)),
      fixed_weight))
  Equal.trans(Nat,
    Gap.height_prefix_weight(1n+remaining, bound, ordinary_columns, cap_choices, odd, need_empty),
    Nat.add(Nat.mul(cap_choices, HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)),
      Nat.mul(cap_choices, HeightArithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty))),
    Nat.add(Gap.height_prefix_weight(remaining, bound, ordinary_columns, cap_choices, odd, need_empty),
      Gap.open_column_positive_height_weight(remaining, bound, ordinary_columns, cap_choices, odd, need_empty)),
    open_prefix_split,
    Equal.sym(Nat,
      Nat.add(Gap.height_prefix_weight(remaining, bound, ordinary_columns, cap_choices, odd, need_empty),
      Gap.open_column_positive_height_weight(remaining, bound, ordinary_columns, cap_choices, odd, need_empty)),
      Nat.add(Nat.mul(cap_choices, HeightArithmetic.height_sum(remaining, zero_weight, even_weight, odd_weight)),
        Nat.mul(cap_choices, HeightArithmetic.lookup(suffixes, HoleFree.flip(odd, height_odd), need_empty))),
      Equal.cong(Nat, Nat,
        positive => Nat.add(Gap.height_prefix_weight(remaining, bound, ordinary_columns,
          cap_choices, odd, need_empty), positive),
        Gap.open_column_positive_height_weight(remaining, bound, ordinary_columns,
          cap_choices, odd, need_empty),
        Nat.mul(cap_choices, HeightArithmetic.lookup(suffixes,
          HoleFree.flip(odd, height_odd), need_empty)),
        open_column_positive_height_weight_exact(remaining, bound, ordinary_columns,
          cap_choices, odd, need_empty))))

def Laws.codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact(remaining_lower_rows, lower_hole_found):
  match lower_hole_found:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_cap_gap_fixed_highest_hole_lower_prefix_split_exact(remaining_lower_rows):
  Laws.codec_cap_gap_suffix_lower_step_exact(remaining_lower_rows, Gap.OneLeft{}, True{})

def Laws.codec_cap_gap_height_completion_first_column_exact(bound, gap_choices, columns, roles, odd, need_empty):
  match columns roles:
    case 0n Gap.NeedBoth{}:
      Equal.sym(Nat, Nat.add(Nat.mul(gap_choices, 0n), 0n), 0n, zero_scaled_zero(gap_choices))
    case 1n Gap.NeedBoth{}:
      Equal.sym(Nat, Nat.add(Nat.mul(gap_choices, 0n), 0n), 0n, zero_scaled_zero(gap_choices))
    case 2n+remaining Gap.NeedBoth{}:
      +weight = Gap.height_word_count(bound, 1n+remaining, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedBoth{}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.NeedBoth{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.NeedGap{True{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.NeedSolid{True{}}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.NeedBoth{}, odd, need_empty, weight, {==}))
    case 0n Gap.NeedSolid{False{}}:
      +weight = Gap.height_word_count(bound, 0n, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedSolid{False{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n,
          Gap.NeedSolid{False{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Complete{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, 0n,
          Gap.NeedSolid{False{}}, odd, need_empty, weight, {==}))
    case 0n Gap.NeedSolid{True{}}:
      +weight = Gap.height_word_count(bound, 0n, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedSolid{True{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n,
          Gap.NeedSolid{True{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, 0n,
          Gap.NeedSolid{True{}}, odd, need_empty, weight, {==}))
    case 1n+remaining Gap.NeedSolid{False{}}:
      +weight = Gap.height_word_count(bound, 1n+remaining, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedSolid{False{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.NeedSolid{False{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Complete{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.NeedSolid{False{}}, odd, need_empty, weight, {==}))
    case 1n+remaining Gap.NeedSolid{True{}}:
      +weight = Gap.height_word_count(bound, 1n+remaining, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedSolid{True{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.NeedSolid{True{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.NeedSolid{True{}}, odd, need_empty, weight, {==}))
    case 0n Gap.NeedGap{False{}}:
      +weight = Gap.height_word_count(bound, 0n, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedGap{False{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n,
          Gap.NeedGap{False{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Complete{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, 0n,
          Gap.NeedGap{False{}}, odd, need_empty, weight, {==}))
    case 0n Gap.NeedGap{True{}}:
      +weight = Gap.height_word_count(bound, 0n, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedGap{True{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n,
          Gap.NeedGap{True{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 0n,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, 0n,
          Gap.NeedGap{True{}}, odd, need_empty, weight, {==}))
    case 1n+remaining Gap.NeedGap{False{}}:
      +weight = Gap.height_word_count(bound, 1n+remaining, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedGap{False{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.NeedGap{False{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Complete{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.NeedGap{False{}}, odd, need_empty, weight, {==}))
    case 1n+remaining Gap.NeedGap{True{}}:
      +weight = Gap.height_word_count(bound, 1n+remaining, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.NeedGap{True{}}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.NeedGap{True{}}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.NeedGap{True{}}, odd, need_empty, weight, {==}))
    case _ Gap.Complete{}:
      +weight = Gap.height_word_count(bound, 1n+columns, odd, need_empty)
      lifted_completion_split(bound, gap_choices, columns, Gap.Complete{}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.Complete{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.Complete{}, odd, need_empty, weight, {==}))
    case _ Gap.Rejected{}:
      +weight = {0n : Nat}
      lifted_completion_split(bound, gap_choices, columns, Gap.Rejected{}, odd, need_empty, weight,
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, 1n+columns,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        Laws.codec_cap_gap_height_completion_factor_exact(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty),
        ordinary_first_factor_from_prefix(bound, gap_choices, columns,
          Gap.Rejected{}, odd, need_empty, weight, {==}))

def cap_zero_add(+value: Nat) -> {Nat.add(0n, value) == value : Nat}:
  Equal.trans(Nat, Nat.add(0n, value), Nat.add(value, 0n), value,
    A.add_comm(0n, value), A.add_zero(value))

def fixed_cap_scaled_lower_split_exact(+remaining_lower_rows: Nat, +gap_weight: Nat) ->
  {Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, False{})) ==
    Nat.add(Nat.mul(gap_weight,
        Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{})),
      Nat.mul(gap_weight,
        Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, False{}))) : Nat}:
  +suffix_split = Laws.codec_cap_gap_fixed_highest_hole_lower_prefix_split_exact(remaining_lower_rows)
  +lifted = Equal.cong(Nat, Nat, count => Nat.mul(gap_weight, count),
    Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, False{}),
    Nat.add(Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}),
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, False{})), suffix_split)
  Equal.trans(Nat,
    Nat.mul(gap_weight, Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, False{})),
    Nat.mul(gap_weight, Nat.add(
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}),
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, False{}))),
    Nat.add(Nat.mul(gap_weight,
        Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{})),
      Nat.mul(gap_weight,
        Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, False{}))),
    lifted,
    Wide.mul_right_sum(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}),
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, False{})))

def fixed_cap_gapped_found_split_exact(+remaining_lower_rows: Nat, +gap_weight: Nat) ->
  {Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, True{})) ==
    Nat.add(0n, Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}))) : Nat}:
  +root_suffix = Laws.codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact(
    1n+remaining_lower_rows, True{})
  +tail_suffix = Laws.codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact(
    remaining_lower_rows, True{})
  +root_product = Equal.cong(Nat, Nat, count => Nat.mul(gap_weight, count),
    Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, True{}), 1n, root_suffix)
  +tail_product = Equal.cong(Nat, Nat, count => Nat.mul(gap_weight, count),
    Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}), 1n, tail_suffix)
  +root_to_gap = Equal.trans(Nat,
    Nat.mul(gap_weight, Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, True{})),
    Nat.mul(gap_weight, 1n), gap_weight, root_product, FactorOrder.mul_one(gap_weight))
  +tail_to_gap = Equal.trans(Nat,
    Nat.mul(gap_weight, Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{})),
    Nat.mul(gap_weight, 1n), gap_weight, tail_product, FactorOrder.mul_one(gap_weight))
  +right_to_gap = Equal.trans(Nat,
    Nat.add(0n, Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}))),
    Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{})),
    gap_weight, cap_zero_add(Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}))), tail_to_gap)
  Equal.trans(Nat,
    Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(1n+remaining_lower_rows, True{})),
    gap_weight,
    Nat.add(0n, Nat.mul(gap_weight,
      Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}))),
    root_to_gap, Equal.sym(Nat,
      Nat.add(0n, Nat.mul(gap_weight,
        Gap.fixed_highest_hole_lower_suffix_count(remaining_lower_rows, True{}))),
      gap_weight, right_to_gap))

def Laws.codec_cap_gap_fixed_y_cap_bit_split_exact(lower_rows, prefix, solid_weight, gap_weight, readable):
  match prefix:
    case Gap.Above{0n}: {==}
    case Gap.Above{1n+remaining}:
      +whole = Gap.fixed_y_cap_weight(lower_rows, Gap.Above{1n+remaining}, solid_weight, gap_weight)
      Equal.trans(Nat, whole,
        Nat.add(Gap.fixed_y_cap_weight(lower_rows, Gap.CapDead{}, solid_weight, gap_weight), whole),
        Nat.add(Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, Gap.Above{1n+remaining}, False{}), solid_weight, gap_weight),
          Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, Gap.Above{1n+remaining}, True{}), solid_weight, gap_weight)),
        cap_zero_add(whole), {==})
    case Gap.Solid{0n}:
      Empty.absurd({Gap.fixed_y_cap_weight(lower_rows, prefix, solid_weight, gap_weight) ==
        Nat.add(Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, prefix, False{}), solid_weight, gap_weight),
          Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, prefix, True{}), solid_weight, gap_weight)) : Nat},
        A.false_true(readable))
    case Gap.Solid{1n+remaining}:
      +whole = Gap.fixed_y_cap_weight(lower_rows, Gap.Solid{1n+remaining}, solid_weight, gap_weight)
      Equal.trans(Nat, whole,
        Nat.add(Gap.fixed_y_cap_weight(lower_rows, Gap.CapDead{}, solid_weight, gap_weight), whole),
        Nat.add(Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, Gap.Solid{1n+remaining}, False{}), solid_weight, gap_weight),
          Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, Gap.Solid{1n+remaining}, True{}), solid_weight, gap_weight)),
        cap_zero_add(whole), {==})
    case Gap.Gapped{0n, _}:
      Empty.absurd({Gap.fixed_y_cap_weight(lower_rows, prefix, solid_weight, gap_weight) ==
        Nat.add(Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, prefix, False{}), solid_weight, gap_weight),
          Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, prefix, True{}), solid_weight, gap_weight)) : Nat},
        A.false_true(readable))
    case Gap.Gapped{1n+remaining, False{}}:
      fixed_cap_scaled_lower_split_exact(remaining, gap_weight)
    case Gap.Gapped{1n+remaining, True{}}:
      fixed_cap_gapped_found_split_exact(remaining, gap_weight)
    case Gap.CapDead{}:
      Empty.absurd({Gap.fixed_y_cap_weight(lower_rows, prefix, solid_weight, gap_weight) ==
        Nat.add(Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, prefix, False{}), solid_weight, gap_weight),
          Gap.fixed_y_cap_weight(lower_rows,
            Gap.fixed_y_cap_step(lower_rows, prefix, True{}), solid_weight, gap_weight)) : Nat},
        A.false_true(readable))

def Laws.codec_cap_gap_fixed_y_cap_solid_terminal_exact(lower_rows, solid_weight, gap_weight):
  {==}

def Laws.codec_cap_gap_fixed_y_cap_gapped_terminal_exact(lower_rows, lower_hole_found,
  solid_weight, gap_weight):
  match lower_hole_found:
    case False{}:
      Equal.trans(Nat,
        Gap.fixed_y_cap_weight(lower_rows, Gap.Gapped{0n, False{}}, solid_weight, gap_weight),
        Nat.mul(gap_weight, 0n), 0n,
        Equal.cong(Nat, Nat, count => Nat.mul(gap_weight, count),
          Gap.fixed_highest_hole_lower_suffix_count(0n, False{}), 0n,
          Laws.codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact(0n, False{})),
        Conv.mul_zero(gap_weight))
    case True{}:
      Equal.trans(Nat,
        Gap.fixed_y_cap_weight(lower_rows, Gap.Gapped{0n, True{}}, solid_weight, gap_weight),
        Nat.mul(gap_weight, 1n), gap_weight,
        Equal.cong(Nat, Nat, count => Nat.mul(gap_weight, count),
          Gap.fixed_highest_hole_lower_suffix_count(0n, True{}), 1n,
          Laws.codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact(0n, True{})),
        FactorOrder.mul_one(gap_weight))

def Laws.codec_cap_gap_fixed_y_cap_dead_terminal_exact(lower_rows, solid_weight, gap_weight):
  {==}

def fixed_cap_root_weight_exact(+y: Nat, +remaining_upper_rows: Nat,
  +solid_weight: Nat, +gap_weight: Nat) ->
  {Gap.fixed_y_cap_weight(y, Gap.Above{remaining_upper_rows}, solid_weight, gap_weight) ==
    Nat.add(Nat.mul(y, gap_weight), solid_weight) : Nat}:
  +suffix_exact = Laws.codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact(y, False{})
  +scaled = Equal.cong(Nat, Nat, count => Nat.mul(gap_weight, count),
    Gap.fixed_highest_hole_lower_suffix_count(y, False{}), y, suffix_exact)
  +cap_exact = Equal.cong(Nat, Nat, count => Nat.add(count, solid_weight),
    Nat.mul(gap_weight, Gap.fixed_highest_hole_lower_suffix_count(y, False{})),
    Nat.mul(gap_weight, y), scaled)
  Equal.trans(Nat,
    Gap.fixed_y_cap_weight(y, Gap.Above{remaining_upper_rows}, solid_weight, gap_weight),
    Nat.add(Nat.mul(gap_weight, Gap.fixed_highest_hole_lower_suffix_count(y, False{})),
      solid_weight),
    Nat.add(Nat.mul(y, gap_weight), solid_weight),
    {==},
    Equal.trans(Nat,
      Nat.add(Nat.mul(gap_weight, Gap.fixed_highest_hole_lower_suffix_count(y, False{})),
        solid_weight),
      Nat.add(Nat.mul(gap_weight, y), solid_weight),
      Nat.add(Nat.mul(y, gap_weight), solid_weight),
      cap_exact,
      Equal.cong(Nat, Nat, value => Nat.add(value, solid_weight),
        Nat.mul(gap_weight, y), Nat.mul(y, gap_weight), FactorOrder.mul_comm(gap_weight, y))))

def Laws.codec_cap_gap_fixed_y_top_bit_partition_exact(y, remaining_upper_rows,
  columns, roles, odd, need_empty):
  +solid = Gap.height_completion_weight(y, y, columns, Gap.solid_column(roles), odd, need_empty)
  +gapped = Gap.height_completion_weight(y, y, columns, Gap.gap_column(roles), odd, need_empty)
  +ordinary = Gap.ordinary_first_weight(y, y, columns, roles, odd, need_empty)
  +gap_scale = Nat.mul(y, gapped)
  +whole = Gap.height_completion_weight(y, y, 1n+columns, roles, odd, need_empty)
  +ordinary_branch = Gap.open_column_weight(y, y, y, columns, roles, odd, need_empty)
  +cap_branch = Gap.fixed_y_cap_weight(y, Gap.Above{remaining_upper_rows}, solid, gapped)
  +first_column = Laws.codec_cap_gap_height_completion_first_column_exact(y, y,
    columns, roles, odd, need_empty)
  +ordinary_full = Laws.codec_cap_gap_open_column_full_bound_exact(y, y,
    columns, roles, odd, need_empty)
  +top_reorder = Equal.trans(Nat,
    Nat.add(solid, Nat.add(gap_scale, ordinary)),
    Nat.add(gap_scale, Nat.add(solid, ordinary)),
    Nat.add(ordinary, Nat.add(gap_scale, solid)),
    A.add_swap(solid, gap_scale, ordinary),
    Equal.trans(Nat,
      Nat.add(gap_scale, Nat.add(solid, ordinary)),
      Nat.add(gap_scale, Nat.add(ordinary, solid)),
      Nat.add(ordinary, Nat.add(gap_scale, solid)),
      Equal.cong(Nat, Nat, value => Nat.add(gap_scale, value),
        Nat.add(solid, ordinary), Nat.add(ordinary, solid), A.add_comm(solid, ordinary)),
      A.add_swap(gap_scale, ordinary, solid)))
  +ordinary_to_open = Equal.cong(Nat, Nat,
    value => Nat.add(value, Nat.add(gap_scale, solid)),
    ordinary, ordinary_branch, Equal.sym(Nat, ordinary_branch, ordinary, ordinary_full))
  +cap_exact = fixed_cap_root_weight_exact(y, remaining_upper_rows, solid, gapped)
  +cap_to_branch = Equal.cong(Nat, Nat, value => Nat.add(ordinary_branch, value),
    Nat.add(gap_scale, solid), cap_branch, Equal.sym(Nat, cap_branch,
      Nat.add(gap_scale, solid), cap_exact))
  +ordinary_cap = Nat.add(ordinary, Nat.add(gap_scale, solid))
  +partition = Equal.trans(Nat,
    ordinary_cap,
    Nat.add(ordinary_branch, Nat.add(gap_scale, solid)),
    Nat.add(ordinary_branch, cap_branch),
    ordinary_to_open, cap_to_branch)
  +reordered_partition = Equal.trans(Nat,
    Nat.add(solid, Nat.add(gap_scale, ordinary)),
    ordinary_cap,
    Nat.add(ordinary_branch, cap_branch),
    top_reorder, partition)
  Equal.trans(Nat, whole,
    Nat.add(solid, Nat.add(gap_scale, ordinary)),
    Nat.add(ordinary_branch, cap_branch),
    first_column, reordered_partition)
