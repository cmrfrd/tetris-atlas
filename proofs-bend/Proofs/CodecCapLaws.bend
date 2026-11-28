import Base
import ./CodecFactoredLaws.bend as Rows
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecFactored.bend as F

# 35. Truncation of column factors and coefficient tables

def keep_term(keep: Bool, term: P.Term, rest: +List<P.Term>) -> +List<P.Term>:
  match keep:
    case True{}: Con{term, rest}
    case False{}: rest

def within_cap(+cap: Nat, terms: +List<P.Term>) -> +List<P.Term>:
  match terms:
    case []: []
    case Con{P.Monomial{+holes, residue, weight}, rest}:
      keep_term(Nat.is_le(holes, cap), P.Monomial{holes, residue, weight}, within_cap(cap, rest))

# Guarantees: lowering a column factor's cap removes exactly the terms whose hole costs exceed the smaller cap.
# Why it matters: the cached factor can include extra terms without changing any smaller-cap query.
law codec_factored_column_trim:
  for +height: Nat
  for +modulus: Nat
  for +small: Nat
  for +large: Nat
  for +on: U32
  for +off: U32
  for +within: {Nat.is_le(small, large) == True{} : Bool}
  {within_cap(small, P.column(height, modulus, large, on, off)) == P.column(height, modulus, small, on, off) : +List<P.Term>}

def coefficients_through(quota: Nat, cap: Nat, table: +List<Nat>) -> +List<Nat>:
  List.take(&2, Nat, table, P.buckets(cap, 1n+quota))

# Guarantees: one column product preserves agreement of all coefficient positions through the smaller cap.
# Why it matters: higher hole counts cannot contribute to a lower hole bucket.
law codec_factored_advance_trim:
  for +quota: Nat
  for +small: Nat
  for +large: Nat
  for +terms: +List<P.Term>
  for +input_small: +List<Nat>
  for +input_large: +List<Nat>
  for +within: {Nat.is_le(small, large) == True{} : Bool}
  for same_input: {coefficients_through(quota, small, input_large) == coefficients_through(quota, small, input_small) : +List<Nat>}
  {coefficients_through(quota, small,
      P.advance(P.buckets(large, 1n+quota), 1n+quota, terms, input_large)) ==
    P.advance(P.buckets(small, 1n+quota), 1n+quota, within_cap(small, terms), input_small) : +List<Nat>}

# Guarantees: restricting the hole cap commutes with every repeated column product, given agreement of the seed coefficients below the cap.
# Why it matters: it applies to every exponent stored in a coefficient cache.
law codec_factored_power_trim:
  for +exponent: Nat
  for +quota: Nat
  for +small: Nat
  for +large: Nat
  for +terms: +List<P.Term>
  for +input_small: +List<Nat>
  for +input_large: +List<Nat>
  for +within: {Nat.is_le(small, large) == True{} : Bool}
  for same_input: {coefficients_through(quota, small, input_large) == coefficients_through(quota, small, input_small) : +List<Nat>}
  {coefficients_through(quota, small,
      P.power(exponent, P.buckets(large, 1n+quota), 1n+quota, terms, input_large)) ==
    coefficients_through(quota, small,
      P.power(exponent, P.buckets(small, 1n+quota), 1n+quota, within_cap(small, terms), input_small)) : +List<Nat>}

def suffix_power(exponent: Nat, height: Nat, +modulus: Nat, +cap: Nat, on: U32, off: U32) -> +List<Nat>:
  +length = P.buckets(cap, modulus)
  P.power(exponent, length, modulus, P.column(height, modulus, cap, on, off), P.unit(length))

def prepared_vector(exponent: Nat, height: Nat, +modulus: Nat, +cap: Nat, on: U32, off: U32) -> +List<Nat>:
  P.prefix(P.buckets(cap, modulus), 0n, modulus, suffix_power(exponent, height, modulus, cap, on, off))

# Guarantees: the executable column product gives the same result on a cache hit with a correct larger-cap vector and on a miss.
# Why it matters: the prepared cache can serve smaller remaining hole budgets without changing the query result.
law codec_factored_cached_cap_exact:
  for +exponent: Nat
  for +height: Nat
  for +quota: Nat
  for +small: Nat
  for +large: Nat
  for +residue: Nat
  for +required: U32
  for +forbidden: U32
  for +on: U32
  for +off: U32
  for +within: {Nat.is_le(small, large) == True{} : Bool}
  for +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  {F.product_mass(height, 1n+quota, exponent, small, residue, on, off,
      P.column(height, 1n+quota, small, required, forbidden),
      Some{prepared_vector(exponent, height, 1n+quota, large, on, off)}) ==
    F.product_mass(height, 1n+quota, exponent, small, residue, on, off,
      P.column(height, 1n+quota, small, required, forbidden), None{}) : Nat}

def profile_product(+height: Nat, +modulus: Nat, exponent: Nat, +cap: Nat, residue: Nat,
  required: U32, forbidden: U32, profile: P.Profile, cached: Maybe<&2, +List<Nat>>) -> Nat:
  P.RowProfile{on, off, node} = profile
  F.product_mass(height, modulus, exponent, cap, residue, on, off,
    P.column(height, modulus, cap, required, forbidden), cached)

def mask_profile(choices: +List<P.RowChoice>) -> P.Profile:
  Rows.scan_rows(choices, P.RowProfile{0, 0, P.MissingFactors{}})

def budgeted_suffix(+choices: +List<P.RowChoice>, extra_height: Nat, +exponent: Nat, extra_columns: Nat,
  modulus: Nat, cap: Nat, budget: Nat) -> Maybe<&2, +List<Nat>>:
  +height = List.length(&2, P.RowChoice, choices)
  Rows.coefficient_result(exponent, Rows.scan_rows(choices, P.start_profile(height,
    P.prepare(Nat.add(extra_height, height), 1n+Nat.add(exponent, extra_columns), modulus, cap, budget))))

# Guarantees: a budgeted row-cache lookup preserves the product for every in-range path at a smaller query cap.
# Why it matters: the cap theorem applies to coefficients obtained from the actual cache constructor and lookup.
law codec_factored_budgeted_cap_exact:
  for +choices: +List<P.RowChoice>
  for +extra_height: Nat
  for +exponent: Nat
  for +extra_columns: Nat
  for +quota: Nat
  for +small: Nat
  for +large: Nat
  for +residue: Nat
  for +required: U32
  for +forbidden: U32
  for +budget: Nat
  for within: {Nat.is_le(small, large) == True{} : Bool}
  for residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  {profile_product(List.length(&2, P.RowChoice, choices), 1n+quota, exponent, small, residue, required, forbidden,
      mask_profile(choices), budgeted_suffix(choices, extra_height, exponent, extra_columns, 1n+quota, large, budget)) ==
    profile_product(List.length(&2, P.RowChoice, choices), 1n+quota, exponent, small, residue, required, forbidden,
      mask_profile(choices), None{}) : Nat}
