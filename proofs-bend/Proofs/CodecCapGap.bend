import Base
import ../Tetris/CodecCapGap.bend as Gap
import ./Arithmetic.bend as A
import ./GameHistory.bend as History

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
