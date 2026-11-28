import Base
import ../Examples/RunCodecRowSweep.bend as Native
import ./Arithmetic.bend as N
import ./CodecBinomial.bend as BinomialProof
import ./CodecBinomialLaws.bend as Binomial
import ./CodecQuery.bend as Query
import ./CodecWide.bend as Wide
import ./CodecRowSweepLaws.bend as Laws
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCounting.bend as Count
import ../Tetris/CodecResidual.bend as Residual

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
