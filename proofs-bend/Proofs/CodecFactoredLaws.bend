import Base
import ../Tetris/CodecFactored.bend as F
import ../Tetris/CodecFactors.bend as P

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

# Guarantees: a cached exponent selects the same cumulative coefficients as independently multiplying the factor that many times.
# Why it matters: storing all powers together cannot shift the meaning of the exponent or change the resulting coefficients.
law codec_factored_power_lookup:
  for +exponent: Nat
  for +extra: Nat
  for +length: Nat
  for +modulus: Nat
  for +terms: +List<P.Term>
  for +initial: +List<Nat>
  {List.get(&2, +List<Nat>, P.power_list(Nat.add(exponent, extra), length, modulus, terms, initial), exponent) ==
    Some{P.prefix(length, 0n, modulus, P.power(exponent, length, modulus, terms, initial))} : Maybe<&2, +List<Nat>>}

# Guarantees: the prepared cache reports a coefficient count within the supplied budget.
# Why it matters: deciding to use the table is independent of query values.
law codec_factored_cache_budget:
  for +height: Nat
  for +columns: Nat
  for +modulus: Nat
  for +cap: Nat
  for +budget: Nat
  {Nat.is_le(P.stored(P.prepare(height, columns, modulus, cap, budget)), budget) == True{} : Bool}

def coefficients(vectors: +List<+List<Nat>>) -> Nat:
  match vectors:
    case []: 0n
    case Con{values, rest}: Nat.add(List.length(&2, Nat, values), coefficients(rest))

def tree_coefficients(tree: P.RowFactors) -> Nat:
  match tree:
    case P.WholeColumns{vectors}: coefficients(vectors)
    case P.RowBranches{free, on, off}:
      Nat.add(tree_coefficients(free), Nat.add(tree_coefficients(on), tree_coefficients(off)))

def roots_coefficients(trees: +List<P.RowFactors>) -> Nat:
  match trees:
    case []: 0n
    case Con{first, rest}: Nat.add(tree_coefficients(first), roots_coefficients(rest))

def actual_coefficients(cache: P.Cache) -> Nat:
  match cache:
    case P.OnDemand{}: 0n
    case P.Prepared{roots, reported}: roots_coefficients(roots)

# Guarantees: the cache's reported coefficient count equals the number of coefficient positions it actually stores.
# Why it matters: the resource budget applies to the table's numeric payload rather than just a size field.
law codec_factored_cache_size:
  for +height: Nat
  for +columns: Nat
  for +modulus: Nat
  for +cap: Nat
  for +budget: Nat
  {actual_coefficients(P.prepare(height, columns, modulus, cap, budget)) ==
    P.stored(P.prepare(height, columns, modulus, cap, budget)) : Nat}
