import Base
import ../Tetris/CodecCapGap.bend as Gap
import ./Arithmetic.bend as A
import ./GameHistory.bend as History
import ./CodecFactorOrder.bend as FactorOrder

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
