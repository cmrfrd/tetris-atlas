import Base
import ../Tetris/CodecCapGap.bend as Gap
import ./Arithmetic.bend as A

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
