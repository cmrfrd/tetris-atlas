import Base
import ../Examples/RunCodecRowSweep.bend as Native
import ./Arithmetic.bend as N
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecDigits.bend as Digits
import ./CodecFactorOrder.bend as Factor
import ./CodecQuery.bend as Query
import ./CodecWide.bend as Wide
import ./CodecRowSweepLaws.bend as Laws
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCounting.bend as Count
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep

def group_limit(+suffix: Nat) -> Nat:
  1n+Nat.mul(suffix, 2n)

def table_group_limit(+suffix: Nat, +cap: Nat) -> Nat:
  Nat.add(cap, Nat.mul(group_limit(suffix), 1n+cap))

def positive_table_shape(+suffix: Nat, +cap: Nat, +modulus: Nat) ->
  {Sweep.size(Sweep.Limits{suffix, cap, modulus}) == Nat.mul(1n+table_group_limit(suffix, cap), modulus) : Nat}:
  +stride = Nat.mul(1n+cap, modulus)
  +groups = Sweep.groups(suffix)
  +positive = {1n+group_limit(suffix) : Nat}
  Equal.trans(Nat, Nat.mul(groups, stride), Nat.mul(positive, stride), Nat.mul(1n+table_group_limit(suffix, cap), modulus),
    Equal.cong(Nat, Nat, n => Nat.mul(n, stride), groups, positive, Factor.mul_comm(2n, 1n+suffix)),
    Equal.sym(Nat, Nat.mul(Nat.mul(positive, 1n+cap), modulus), Nat.mul(positive, stride), Wide.mul_assoc(positive, 1n+cap, modulus)))

def decoded_group(+suffix: Nat, +cap: Nat, +modulus_tail: Nat, +holes: Nat, +residue: Nat, group: Nat & Nat,
  active_ok: {Nat.is_le(Nat.div.go(group), suffix) == True{} : Bool},
  hole_ok: {Nat.is_le(holes, cap) == True{} : Bool}, residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}) ->
  Laws.decoded_bounds(suffix, cap, modulus_tail, Sweep.recover_group(holes, residue, group)):
  (active, first) = group
  (active_ok, (hole_ok, residue_ok))

def decoded_holes(+suffix: Nat, +cap: Nat, +modulus_tail: Nat, +residue: Nat, parts: Nat & Nat,
  group_ok: {Nat.is_le(Nat.div.go(parts), group_limit(suffix)) == True{} : Bool},
  hole_ok: {Nat.is_le(Nat.mod.go(parts), cap) == True{} : Bool}, residue_ok: {Nat.is_le(residue, modulus_tail) == True{} : Bool}) ->
  Laws.decoded_bounds(suffix, cap, modulus_tail, Sweep.recover_holes(residue, parts)):
  (+group, holes) = parts
  decoded_group(suffix, cap, modulus_tail, holes, residue, Nat.divmod(group, 2n),
    Digits.bounded_quotient(2n, suffix, group, Nat.divmod(group, 2n), Wide.division_exact(1n, group), group_ok), hole_ok, residue_ok)

def decoded_entry(+suffix: Nat, +cap: Nat, +modulus_tail: Nat, parts: Nat & Nat,
  base_ok: {Nat.is_le(Nat.div.go(parts), table_group_limit(suffix, cap)) == True{} : Bool},
  residue_ok: {Nat.is_le(Nat.mod.go(parts), modulus_tail) == True{} : Bool}) ->
  Laws.decoded_bounds(suffix, cap, modulus_tail, Sweep.recover(cap, parts)):
  (+base, residue) = parts
  decoded_holes(suffix, cap, modulus_tail, residue, Nat.divmod(base, 1n+cap),
    Digits.bounded_quotient(1n+cap, group_limit(suffix), base, Nat.divmod(base, 1n+cap), Wide.division_exact(cap, base), base_ok),
    Wide.division_remainder_fits(cap, base), residue_ok)

def Laws.codec_row_sweep_recovered_state_bounded(suffix, cap, modulus_tail, index, fits):
  +modulus = {1n+modulus_tail : Nat}
  +quota = table_group_limit(suffix, cap)
  within = N.le_right(1n+index, Sweep.size(Sweep.Limits{suffix, cap, modulus}), Nat.mul(1n+quota, modulus),
    positive_table_shape(suffix, cap, modulus), fits)
  decoded_entry(suffix, cap, modulus_tail, Nat.divmod(index, modulus),
    Digits.bounded_quotient(modulus, quota, index, Nat.divmod(index, modulus), Wide.division_exact(modulus_tail, index), within),
    Wide.division_remainder_fits(modulus_tail, index))

def rejected_mass(n: Nat) -> {Board.count(n, Residual.rejected(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k:
      +mass = Board.count(k, Residual.rejected(k))
      +rejected = rejected_mass(k)
      Query.sum_exact(mass, mass, 0n, 0n, rejected, rejected)

def attached_mass(+right: Nat, bit: Bool, +tail: Board.Table<right>) ->
  {Board.count(right, Laws.attach(bit, right, tail)) == Nat.mul(Board.size(bit), Board.count(right, tail)) : Nat}:
  match bit:
    case False{}: rejected_mass(right)
    case True{}: Equal.sym(Nat, Nat.add(Board.count(right, tail), 0n), Board.count(right, tail), N.add_zero(Board.count(right, tail)))

def paired_mass(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool,
  +left: Nat, +right: Nat, +state: D, +tail: Board.Table<right>) ->
  {Board.count(Nat.add(left, right), Laws.paired(~D, ~step, ~accept, left, right, state, tail)) ==
    Nat.mul(Board.count(left, Count.expand(~D, ~step, ~accept, left, state)), Board.count(right, tail)) : Nat}:
  match left:
    case 0n: attached_mass(right, accept(state), tail)
    case 1n++k:
      +length = Nat.add(k, right)
      +zero = step(k, state, False{})
      +one = step(k, state, True{})
      +choose_zero = Board.count(k, Count.expand(~D, ~step, ~accept, k, zero))
      +choose_one = Board.count(k, Count.expand(~D, ~step, ~accept, k, one))
      +rest = Board.count(right, tail)
      +more_zero = Board.count(length, Laws.paired(~D, ~step, ~accept, k, right, zero, tail))
      +more_one = Board.count(length, Laws.paired(~D, ~step, ~accept, k, right, one, tail))
      +split = Nat.add(Nat.mul(choose_zero, rest), Nat.mul(choose_one, rest))
      +together = Nat.mul(Nat.add(choose_zero, choose_one), rest)
      Equal.trans(Nat, Nat.add(more_zero, more_one), split, together,
        Query.sum_exact(more_zero, more_one, Nat.mul(choose_zero, rest), Nat.mul(choose_one, rest),
          paired_mass(~D, ~step, ~accept, k, right, zero, tail), paired_mass(~D, ~step, ~accept, k, right, one, tail)),
        Equal.sym(Nat, together, split, Wide.mul_left_sum(choose_zero, choose_one, rest)))

def Laws.codec_row_sweep_choose_exact(picked, spare):
  Equal.cong(Nat & Nat, Nat, Nat.div.go,
    Nat.divmod(Nat.mul(Binomial.choices(picked, 1n+spare), 1n+spare), 1n+picked),
    (Binomial.choices(1n+picked, spare), 0n), Binomial.codec_binomial_step_exact(picked, spare))

def Laws.codec_row_sweep_group_weight(old_zero, old_one, new_zero, new_one):
  +left = Nat.add(old_zero, old_one)
  +right = Nat.add(new_zero, new_one)
  +a = Board.count(left, Binomial.choice_table(left, old_zero))
  +b = Board.count(right, Binomial.choice_table(right, new_zero))
  +old = Binomial.choices(old_zero, old_one)
  +new = Binomial.choices(new_zero, new_one)
  Equal.trans(Nat, Board.count(Nat.add(left, right), Laws.row_words(old_zero, old_one, new_zero, new_one)),
    Nat.mul(a, b), Nat.mul(old, new),
    paired_mass(~Binomial.HoleChoice, ~Binomial.pick_step, ~Binomial.pick_done,
      left, right, Binomial.PickHoles{old_zero}, Binomial.choice_table(right, new_zero)),
    Equal.trans(Nat, Nat.mul(a, b), Nat.mul(old, b), Nat.mul(old, new),
      Equal.cong(Nat, Nat, x => Nat.mul(x, b), a, old, Binomial.codec_binomial_choice_count(old_zero, old_one)),
      Equal.cong(Nat, Nat, x => Nat.mul(old, x), b, new, Binomial.codec_binomial_choice_count(new_zero, new_one))))

def Laws.codec_row_sweep_empty_row(remaining, above, completed_full):
  match above completed_full:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def eq_refl(+n: Nat) -> {Nat.is_eq(n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: eq_refl(k)

def Laws.codec_row_sweep_full_row(remaining, above, completed_occupied):
  %Equal.sym(Bool, Nat.is_eq(remaining, remaining), True{}, eq_refl(remaining)) :
    {Bool.and(Bool.not(Bool.and(True{}, _)),
      Bool.or(Bool.or(completed_occupied, True{}), Bool.not(above))) == False{} : Bool}
  {==}
