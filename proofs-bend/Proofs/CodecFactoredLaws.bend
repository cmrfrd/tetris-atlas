import Base
import ../Tetris/CodecFactored.bend as F

# 32. Algebraic row constraints for dense codecs

type RowCase is Data:
  MixedRow{}
  EmptyRow{}
  FullRow{}

def weights(result: RowCase, +prior: F.SignedMass) -> F.SignedMass:
  match result:
    case MixedRow{}: F.filter_row(prior, F.Tally{0n, 0n}, F.Tally{0n, 0n})
    case EmptyRow{}: F.filter_row(prior, prior, F.Tally{0n, 0n})
    case FullRow{}: F.filter_row(prior, F.Tally{0n, 0n}, prior)

def sieve(rows: +List<RowCase>, amount: Nat) -> F.SignedMass:
  match rows:
    case Nil{}: F.Tally{amount, 0n}
    case Con{first, rest}: weights(first, sieve(rest, amount))

def retained(rows: +List<RowCase>, amount: Nat) -> Nat:
  match rows:
    case Nil{}: amount
    case Con{MixedRow{}, rest}: retained(rest, amount)
    case Con{EmptyRow{}, rest}: 0n
    case Con{FullRow{}, rest}: 0n

def balanced(tally: F.SignedMass, expected: Nat) -> Type:
  F.Tally{p, n} = tally
  {p == Nat.add(n, expected) : Nat}

# Guarantees: for any completion and nonnegative weight, the row filter contributes that exact weight if every row is mixed and zero otherwise.
# Why it matters: the sum over forbidden row assignments enforces both kinds of row exclusion, regardless of the column-counting backend.
law codec_factored_row_cancellation:
  for +rows: +List<RowCase>
  for +amount: Nat
  balanced(sieve(rows, amount), retained(rows, amount))

type WeightedCompletion is Data:
  Weighted{rows: +List<RowCase>, amount: Nat}

def all_weights(completions: +List<WeightedCompletion>) -> F.SignedMass:
  match completions:
    case []: F.Tally{0n, 0n}
    case Con{Weighted{rows, amount}, tail}:
      F.sum_terms(sieve(rows, amount), all_weights(tail))

def legal_weight(completions: +List<WeightedCompletion>) -> Nat:
  match completions:
    case []: 0n
    case Con{Weighted{rows, amount}, tail}:
      Nat.add(retained(rows, amount), legal_weight(tail))

# Guarantees: summing signed row-filter weights counts exactly the total weight of the completions with only mixed rows.
# Why it matters: summation over constrained column products may be evaluated before row cancellation without changing the answer.
law codec_factored_weighted_mass:
  for +completions: +List<WeightedCompletion>
  balanced(all_weights(completions), legal_weight(completions))
