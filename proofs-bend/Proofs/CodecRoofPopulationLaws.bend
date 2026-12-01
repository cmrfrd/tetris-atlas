import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRoofRowFactor.bend as RowFactor

# 192. Binomial factors of physical lower row populations

# Guarantees: the row generator uses one exact binomial coefficient for each permitted population.
# Why it matters: the width check rejects full and empty rows before multiplying independent row choices.
law codec_roof_count_row_factors_exact:
  for +width: Nat
  for +fixed: Nat
  for +free: Nat
  {Count.factor(width, Count.Row{fixed, free}) ==
    Count.row_terms(width, fixed, Binomial.weighted_fillings(free, 0n, free, 0n, 1n, 0n, [])) : +List<Count.Term>}

def population_factor(width: Nat,row: Count.Row) -> +List<Count.Term>:
  Count.Row{fixed,+free} = row
  Count.row_terms(width,fixed,Binomial.weighted_fillings(free,0n,free,0n,1n,0n,[]))

# Guarantees: the binomial row factors satisfy the exact input contract of the polynomial sweep.
# Why it matters: each row weight is the count of binary fillings at the stated population.
law codec_roof_count_population_factor_exact:
  RowFactor.Exact(~population_factor)
