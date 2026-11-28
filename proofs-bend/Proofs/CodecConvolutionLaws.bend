import Base
import ../Tetris/CodecFactors.bend as P

# 33. Cumulative column convolution

def sum_convolution(holes: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +terms: +List<P.Term>) -> Nat:
  match holes:
    case 0n: P.convolution(modulus, 0n, residue, table, terms)
    case 1n++k:
      Nat.add(P.convolution(modulus, 1n+k, residue, table, terms), sum_convolution(k, modulus, residue, table, terms))

def sum_monomial(holes: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +term: P.Term) -> Nat:
  match holes:
    case 0n: P.convolution_term(modulus, 0n, residue, table, term)
    case 1n++k:
      Nat.add(P.convolution_term(modulus, 1n+k, residue, table, term), sum_monomial(k, modulus, residue, table, term))

def prefix_if(fits: Bool, +modulus: Nat, cap: Nat, residue: Nat, table: +List<Nat>, used: Nat, row: Nat, weight: Nat) -> Nat:
  match fits:
    case False{}: 0n
    case True{}:
      Nat.mul(weight, P.at_most(Nat.sub(cap, used), modulus, P.residue_needed(modulus, residue, row), table))

def prefix_monomial(modulus: Nat, +cap: Nat, residue: Nat, table: +List<Nat>, term: P.Term) -> Nat:
  P.Monomial{+used, row, weight} = term
  prefix_if(Nat.is_le(used, cap), modulus, cap, residue, table, used, row, weight)

def cumulative(+modulus: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>, terms: +List<P.Term>) -> Nat:
  match terms:
    case []: 0n
    case Con{first, rest}:
      Nat.add(prefix_monomial(modulus, holes, residue, table, first), cumulative(modulus, holes, residue, table, rest))

# Guarantees: summing exact-hole contributions through the cap equals applying the monomial weight to the shifted cumulative suffix count.
# Why it matters: it handles the boundary where the first column spends the entire available hole budget.
law codec_factored_cumulative_monomial:
  for +holes: Nat
  for +modulus: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +term: P.Term
  {sum_monomial(holes, modulus, residue, table, term) == prefix_monomial(modulus, holes, residue, table, term) : Nat}

# Guarantees: summing an exact convolution through a hole cap equals convolving against cumulative suffix coefficients.
# Why it matters: it justifies taking the hole prefix sums before evaluating the first column.
law codec_factored_cumulative_convolution:
  for +holes: Nat
  for +modulus: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +terms: +List<P.Term>
  {sum_convolution(holes, modulus, residue, table, terms) == cumulative(modulus, holes, residue, table, terms) : Nat}

# Guarantees: prefixing the stored suffix counts makes the executable dot product equal the sum of exact-hole convolutions through the query cap.
# Why it matters: it connects the arithmetic identity to the flattened table read by the factored codec.
law codec_factored_materialized_convolution:
  for +quota: Nat
  for +table_cap: Nat
  for +holes: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +terms: +List<P.Term>
  for in_range: {Nat.is_le(holes, table_cap) == True{} : Bool}
  {P.convolution(1n+quota, holes, residue, P.prefix(P.buckets(table_cap, 1n+quota), 0n, 1n+quota, table), terms) ==
    sum_convolution(holes, 1n+quota, residue, table, terms) : Nat}

# Guarantees: one column convolution commutes with taking cumulative hole coefficients at every valid bucket.
# Why it matters: a table can accumulate suffix counts directly and reuse them for the first, partially fixed column.
law codec_factored_cumulative_product:
  for +quota: Nat
  for +table_cap: Nat
  for +holes: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +terms: +List<P.Term>
  for +in_range: {Nat.is_le(holes, table_cap) == True{} : Bool}
  for residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  {P.at_most(holes, 1n+quota, residue, P.advance(P.buckets(table_cap, 1n+quota), 1n+quota, terms, table)) ==
    P.convolution(1n+quota, holes, residue, P.prefix(P.buckets(table_cap, 1n+quota), 0n, 1n+quota, table), terms) : Nat}

# Guarantees: prefixing a complete product table equals multiplying the prefixed input table once.
# Why it matters: entire rectangular coefficient tables can be updated in cumulative form.
law codec_factored_cumulative_table:
  for +table_cap: Nat
  for +modulus: Nat
  for +table: +List<Nat>
  for +terms: +List<P.Term>
  {P.advance(P.buckets(table_cap, modulus), modulus, terms,
      P.prefix(P.buckets(table_cap, modulus), 0n, modulus, table)) ==
    P.prefix(P.buckets(table_cap, modulus), 0n, modulus,
      P.advance(P.buckets(table_cap, modulus), modulus, terms, table)) : +List<Nat>}

# Guarantees: every cumulative power table equals the prefix of the same power computed with exact-hole coefficients.
# Why it matters: the cache can build all exponent tables directly from a cumulative seed.
law codec_factored_cumulative_power:
  for +exponent: Nat
  for +table_cap: Nat
  for +modulus: Nat
  for +table: +List<Nat>
  for +terms: +List<P.Term>
  {P.power(exponent, P.buckets(table_cap, modulus), modulus, terms,
      P.prefix(P.buckets(table_cap, modulus), 0n, modulus, table)) ==
    P.prefix(P.buckets(table_cap, modulus), 0n, modulus,
      P.power(exponent, P.buckets(table_cap, modulus), modulus, terms, table)) : +List<Nat>}
