import Base
import ./CodecBinomialLaws.bend as Binomial
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep

# 38. Row-sweep counting

def attach(allowed: Bool, +width: Nat, right: Board.Table<width>) -> Board.Table<width>:
  match allowed:
    case False{}: Residual.rejected(width)
    case True{}: right

def paired(~D: Data, ~step: Nat -> D -> Bool -> D, ~accept: D -> Bool,
  +left: Nat, +right: Nat, +state: D, +tail: Board.Table<right>) -> Board.Table<Nat.add(left, right)>:
  match left:
    case 0n: attach(accept(state), right, tail)
    case 1n+k:
      Board.fork(Nat.add(k, right),
        paired(~D, ~step, ~accept, k, right, step(k, state, False{}), tail),
        paired(~D, ~step, ~accept, k, right, step(k, state, True{}), tail))

def row_words(+old_zero: Nat, +old_one: Nat, +new_zero: Nat, +new_one: Nat) ->
  Board.Table<Nat.add(Nat.add(old_zero, old_one), Nat.add(new_zero, new_one))>:
  +width = Nat.add(new_zero, new_one)
  paired(~Binomial.HoleChoice, ~Binomial.pick_step, ~Binomial.pick_done, Nat.add(old_zero, old_one),
    width, Binomial.PickHoles{old_zero}, Binomial.choice_table(width, new_zero))

# Guarantees: the column-subset loop advances to the next exact choice count.
# Why it matters: the row transfer reuses the checked algebraic recurrence from the column generator.
law codec_row_sweep_choose_exact:
  for +picked: Nat
  for +spare: Nat
  {Factors.next_choose(Binomial.choices(picked, 1n+spare), 1n+spare, picked) ==
    Binomial.choices(1n+picked, spare) : Nat}

# Guarantees: two disjoint groups of labelled columns have precisely the product number of row choices.
# Why it matters: a row transfer can carry one group count while preserving multiplicity.
law codec_row_sweep_group_weight:
  for +old_zero: Nat
  for +old_one: Nat
  for +new_zero: Nat
  for +new_one: Nat
  {Board.count(Nat.add(Nat.add(old_zero, old_one), Nat.add(new_zero, new_one)),
    row_words(old_zero, old_one, new_zero, new_one)) ==
    Nat.mul(Binomial.choices(old_zero, old_one), Binomial.choices(new_zero, new_one)) : Nat}

# Guarantees: a row with no cells anywhere is allowed exactly when all higher rows were empty.
# Why it matters: leading empty rows are possible and internal empty rows are forbidden.
law codec_row_sweep_empty_row:
  for +remaining: Nat
  for +above: Bool
  for +completed_full: Bool
  {Sweep.allows_row(1n+remaining, 0n, completed_full, False{}, above) == Bool.not(above) : Bool}

# Guarantees: a row with every column occupied is rejected.
# Why it matters: completed boards have already cleared every full row.
law codec_row_sweep_full_row:
  for +remaining: Nat
  for +above: Bool
  for +completed_occupied: Bool
  {Sweep.allows_row(1n+remaining, 1n+remaining, True{}, completed_occupied, above) == False{} : Bool}
