import Base
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecFactored.bend as F
import ../Tetris/CodecResidual.bend as R
import ../Tetris/CodecCatalog.bend as Catalog

# 36. Prepared cache coverage and residual queries

# Guarantees: a failed coverage check discards the prepared table before any row lookup.
# Why it matters: a query outside the stored shape or cap can use the exact on-demand calculation.
law codec_factored_uncovered_cache:
  for +height: Nat
  for +exponent: Nat
  for +modulus: Nat
  for +holes: Nat
  for +cache: P.Cache
  for rejected: {P.usable(height, exponent, modulus, holes, cache) == False{} : Bool}
  {P.for_query(height, exponent, modulus, holes, cache) == P.OnDemand{} : P.Cache}

# Guarantees: the production row sieve gives the same signed tally with the correct row trie as it does on demand.
# Why it matters: product equality extends through all enabled row-exclusion branches.
law codec_factored_row_sieve_cache_exact:
  for +rows: Nat
  for +height: Nat
  for +exponent: Nat
  for +extra_columns: Nat
  for +quota: Nat
  for +small: Nat
  for +large: Nat
  for +residue: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +on: U32
  for +off: U32
  for +within: {Nat.is_le(small, large) == True{} : Bool}
  for +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  {F.exclude(rows, F.Factors{height, 1n+quota, exponent, small, residue, ones, zeros}, common, occupied,
      P.RowProfile{on, off, P.row_factors(rows, height, Nat.add(exponent, extra_columns), 1n+quota, large, on, off)}) ==
    F.exclude(rows, F.Factors{height, 1n+quota, exponent, small, residue, ones, zeros}, common, occupied,
      P.RowProfile{on, off, P.MissingFactors{}}) : F.SignedMass}

# Guarantees: a constructed cache gives the same suffix count as the table-free routine on every input state and every preparation budget.
# Why it matters: production queries enforce the cache premises even if the supplied table is too small or has a different modulus.
law codec_factored_cache_count_exact:
  for +rules: R.Rules
  for +remaining: Nat
  for +state: R.State
  for +height: Nat
  for +columns: Nat
  for +modulus: Nat
  for +cap: Nat
  for +budget: Nat
  {F.count_with(rules, remaining, state, P.prepare(height, columns, modulus, cap, budget)) ==
    F.count(rules, remaining, state) : Nat}

type Preparation is Data:
  Preparation{height: Nat, columns: Nat, modulus: Nat, cap: Nat, budget: Nat}

def requested_cache(request: Preparation) -> P.Cache:
  Preparation{height, columns, modulus, cap, budget} = request
  P.prepare(height, columns, modulus, cap, budget)

# Guarantees: substituting any constructed table preserves the published capacity.
# Why it matters: cached, reused, and on-demand plans can use the same dense interval.
law codec_factored_prepared_capacity:
  for +key: Catalog.Key
  for request: Preparation
  {F.capacity(key, F.plan_with(key, requested_cache(request))) ==
    F.capacity(key, F.plan_with(key, P.OnDemand{})) : Nat}

# Guarantees: substituting any constructed table preserves every encoded ID or rejection.
# Why it matters: reusing a larger table cannot change the order at the target cap.
law codec_factored_prepared_encode:
  for +key: Catalog.Key
  for request: Preparation
  for +board: Catalog.Board(key)
  {F.encode(key, F.plan_with(key, requested_cache(request)), board) ==
    F.encode(key, F.plan_with(key, P.OnDemand{}), board) : Maybe<&2, Nat>}

# Guarantees: substituting any constructed table preserves every decoded board or out-of-range rejection.
# Why it matters: cache selection cannot change a valid board or admit an invalid ID.
law codec_factored_prepared_decode:
  for +key: Catalog.Key
  for +request: Preparation
  for +id: Nat
  {F.decode(key, F.plan_with(key, requested_cache(request)), id) ==
    F.decode(key, F.plan_with(key, P.OnDemand{}), id) : Maybe<&2, Catalog.Board(key)>}
