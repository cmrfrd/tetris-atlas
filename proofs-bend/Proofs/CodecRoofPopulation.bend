import Base
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecBinomial.bend as BinomialProofs
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRoofPopulationLaws.bend as Laws

def min_self(+n: Nat) -> {Nat.min(n, n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: Equal.cong(Nat, Nat, x => 1n+x, Nat.min(k, k), k, min_self(k))

def written(+free: Nat, terms: {Factors.write_terms(free, 0n, free, 0n, 1n, []) ==
  Binomial.weighted_fillings(Nat.min(free, Nat.sub(free, 0n)), 0n, free, 0n, 1n, 0n, []) : +List<Factors.Term>}) ->
  {Factors.write_terms(free, 0n, free, 0n, 1n, []) == Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, []) : +List<Factors.Term>}:
  +limit = Nat.min(free, Nat.sub(free, 0n))
  +simple = Equal.trans(Nat, limit, Nat.min(free, free), free,
    Equal.cong(Nat, Nat, n => Nat.min(free, n), Nat.sub(free, 0n), free, A.sub_zero(free)), min_self(free))
  Equal.trans(+List<Factors.Term>, Factors.write_terms(free, 0n, free, 0n, 1n, []),
    Binomial.weighted_fillings(limit, 0n, free, 0n, 1n, 0n, []), Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, []), terms,
    Equal.cong(Nat, +List<Factors.Term>, n => Binomial.weighted_fillings(n, 0n, free, 0n, 1n, 0n, []), limit, free, simple))

def Laws.codec_roof_count_row_factors_exact(width, fixed, free):
  Equal.cong(+List<Factors.Term>, +List<Count.Term>, terms => Count.row_terms(width, fixed, terms),
    Factors.write_terms(free, 0n, free, 0n, 1n, []),
    Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, []),
    written(free, Binomial.codec_factored_written_binomial_terms_exact(free, 0n, free, 0n, 1n, [])))

def population_exact(+width: Nat,row: Count.Row) ->
  {Count.factor(width,row) == Laws.population_factor(width,row) : +List<Count.Term>}:
  Count.Row{fixed,free} = row
  Laws.codec_roof_count_row_factors_exact(width,fixed,free)

def Laws.codec_roof_count_population_factor_exact():
  width => row => population_exact(width,row)
