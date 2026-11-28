# Column generating functions. Coefficients track holes and occupied-cell
# residue. A power represents whole columns under the same row constraints.
import Base

type Term is Data:
  Monomial{holes: Nat, residue: Nat, weight: Nat}

def window(rows: Nat) -> U32:
  U32.sub(U32.shln(1, rows), 1)

def next_choose(weight: Nat, remaining: Nat, picked: Nat) -> Nat:
  Nat.div(Nat.mul(weight, remaining), 1n+picked)

# C(free,j+1) from C(free,j). The loop stops before subtraction can go negative.
def binomial_terms(left: Nat, +free: Nat, +height: Nat, +modulus: Nat, +extra: Nat, +holes: Nat,
  +choose: Nat, coefficients: +List<Term>) -> +List<Term>:
  match left:
    case 0n: Con{Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choose}, coefficients}
    case 1n+k:
      next : +List<Term> = Con{Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choose}, coefficients}
      binomial_terms(k, free, height, modulus, 1n+extra, 1n+holes,
        next_choose(choose, Nat.sub(free, extra), extra), next)

def write_terms(+free: Nat, +holes: Nat, cap: Nat, height: Nat, modulus: Nat, prior: +List<Term>) -> +List<Term>:
  binomial_terms(Nat.min(free, Nat.sub(cap, holes)), free, height, modulus, 0n, holes, 1n, prior)

def include_zero(allowed: Bool, prior: +List<Term>) -> +List<Term>:
  match allowed:
    case False{}: prior
    case True{}: Con{Monomial{0n, 0n, 1n}, prior}

def include_height(allowed: Bool, free: Nat, +holes: Nat, cap: Nat, height: Nat, modulus: Nat,
  prior: +List<Term>) -> +List<Term>:
  match allowed:
    case False{}: prior
    case True{}: write_terms(free, holes, cap, height, modulus, prior)

def occupied_height(allowed: Bool, +below: Nat, modulus: Nat, +cap: Nat, required: U32,
  +forbidden: U32, prior: +List<Term>) -> +List<Term>:
  match allowed:
    case False{}: prior
    case True{}:
      +lower = window(below)
      +holes = U32.popcount(U32.and(lower, forbidden))
      free = U32.popcount(U32.and(lower, U32.not(U32.or(required, forbidden))))
      include_height(Nat.is_le(holes, cap), free, holes, cap, 1n+below, modulus, prior)

def at_height(height: Nat, modulus: Nat, cap: Nat, +required: U32, +forbidden: U32, prior: +List<Term>) -> +List<Term>:
  match height:
    case 0n: include_zero(U32.is_zero(required), prior)
    case 1n++below:
      top = U32.shln(1, below)
      occupied_height(Bool.and(U32.is_zero(U32.shrn(required, 1n+below)), U32.is_zero(U32.and(top, forbidden))),
        below, modulus, cap, required, forbidden, prior)

def column(+height: Nat, +modulus: Nat, +cap: Nat, +required: U32, +forbidden: U32) -> +List<Term>:
  match height:
    case 0n: at_height(0n, modulus, cap, required, forbidden, [])
    case 1n+k: at_height(1n+k, modulus, cap, required, forbidden, column(k, modulus, cap, required, forbidden))

def coefficient(found: Maybe<&2, Nat>) -> Nat:
  match found:
    case None{}: 0n
    case Some{value}: value

def residue_needed(+modulus: Nat, residue: Nat, occupied: Nat) -> Nat:
  Nat.mod(Nat.sub(Nat.add(residue, modulus), occupied), modulus)

def bucket_index(modulus: Nat, holes: Nat, residue: Nat) -> Nat:
  Nat.add(Nat.mul(holes, modulus), residue)

def bucket(modulus: Nat, holes: Nat, residue: Nat, table: +List<Nat>) -> Nat:
  coefficient(List.get(&2, Nat, table, bucket_index(modulus, holes, residue)))

def use_term(fits: Bool, +modulus: Nat, holes: Nat, residue: Nat, prior: +List<Nat>, used: Nat, row: Nat, weight: Nat) -> Nat:
  match fits:
    case False{}: 0n
    case True{}:
      Nat.mul(weight, bucket(modulus, Nat.sub(holes, used), residue_needed(modulus, residue, row), prior))

def convolution_term(modulus: Nat, +holes: Nat, residue: Nat, prior: +List<Nat>, term: Term) -> Nat:
  Monomial{+used, row, weight} = term
  use_term(Nat.is_le(used, holes), modulus, holes, residue, prior, used, row, weight)

def convolution(+modulus: Nat, +holes: Nat, +residue: Nat, +prior: +List<Nat>, terms: +List<Term>) -> Nat:
  match terms:
    case Nil{}: 0n
    case Con{term, tail}:
      Nat.add(convolution_term(modulus, holes, residue, prior, term), convolution(modulus, holes, residue, prior, tail))

def tabulate(~D: Data, ~value: Nat -> (Nat & Nat) -> D -> Nat,
  size: Nat, +index: Nat, +modulus: Nat, +context: D) -> +List<Nat>:
  match size:
    case 0n: []
    case 1n+k:
      Con{value(modulus, Nat.divmod(index, modulus), context), tabulate(~D, ~value, k, 1n+index, modulus, context)}

type ProductInputs is Data:
  CoefficientProduct{prior: +List<Nat>, terms: +List<Term>}

def convolve_bucket(modulus: Nat, bucket: Nat & Nat, context: ProductInputs) -> Nat:
  (holes, residue) = bucket
  CoefficientProduct{prior, terms} = context
  convolution(modulus, holes, residue, prior, terms)

def product_table(size: Nat, index: Nat, modulus: Nat, prior: +List<Nat>, terms: +List<Term>) -> +List<Nat>:
  tabulate(~ProductInputs, ~convolve_bucket, size, index, modulus, CoefficientProduct{prior, terms})

def zeroes(size: Nat) -> +List<Nat>:
  match size:
    case 0n: []
    case 1n+k: Con{0n, zeroes(k)}

def power(exponent: Nat, +length: Nat, +modulus: Nat, +terms: +List<Term>, table: +List<Nat>) -> +List<Nat>:
  match exponent:
    case 0n: table
    case 1n+k: power(k, length, modulus, terms, product_table(length, 0n, modulus, table, terms))

def at_most(cap: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>) -> Nat:
  match cap:
    case 0n: bucket(modulus, 0n, residue, table)
    case 1n++k:
      value = bucket(modulus, 1n+k, residue, table)
      Nat.add(value, at_most(k, modulus, residue, table))

def buckets(cap: Nat, modulus: Nat) -> Nat:
  Nat.mul(1n+cap, modulus)

def unit(length: Nat) -> +List<Nat>:
  Con{1n, zeroes(Nat.sub(length, 1n))}

def advance(length: Nat, modulus: Nat, terms: +List<Term>, prior: +List<Nat>) -> +List<Nat>:
  product_table(length, 0n, modulus, prior, terms)

# Prefix sums make an inclusive hole cap a single coefficient lookup.
def prefix_coefficient(modulus: Nat, bucket: Nat & Nat, table: +List<Nat>) -> Nat:
  (holes, residue) = bucket
  at_most(holes, modulus, residue, table)

def prefix(size: Nat, index: Nat, modulus: Nat, table: +List<Nat>) -> +List<Nat>:
  tabulate(~(+List<Nat>), ~prefix_coefficient, size, index, modulus, table)

# A cumulative seed stays cumulative under convolution. Keep every
# resulting power for lookup without materializing exact-hole powers.
def power_list(exponent: Nat, +length: Nat, +modulus: Nat, +terms: +List<Term>, +prior: +List<Nat>) -> +List<+List<Nat>>:
  match exponent:
    case 0n: [prior]
    case 1n+k: Con{prior, power_list(k, length, modulus, terms, advance(length, modulus, terms, prior))}

type RowFactors is Data:
  MissingFactors{}
  WholeColumns{by_exponent: +List<+List<Nat>>}
  RowBranches{free: RowFactors, on: RowFactors, off: RowFactors}

def row_factors_seeded(rows: Nat, +height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat,
  +on: U32, +off: U32, +seed: +List<Nat>) -> RowFactors:
  match rows:
    case 0n:
      WholeColumns{power_list(suffix, buckets(cap, modulus), modulus, column(height, modulus, cap, on, off), seed)}
    case 1n++k:
      +bit = U32.shln(1, k)
      RowBranches{row_factors_seeded(k, height, suffix, modulus, cap, on, off, seed),
        row_factors_seeded(k, height, suffix, modulus, cap, U32.or(on, bit), off, seed),
        row_factors_seeded(k, height, suffix, modulus, cap, on, U32.or(off, bit), seed)}

def row_factors(rows: Nat, height: Nat, suffix: Nat, +modulus: Nat, +cap: Nat, on: U32, off: U32) -> RowFactors:
  +length = buckets(cap, modulus)
  row_factors_seeded(rows, height, suffix, modulus, cap, on, off, prefix(length, 0n, modulus, unit(length)))

def height_factors(height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +acc: +List<RowFactors>) -> +List<RowFactors>:
  match height:
    case 0n: Con{row_factors(0n, 0n, suffix, modulus, cap, 0, 0), acc}
    case 1n++k: height_factors(k, suffix, modulus, cap,
      Con{row_factors(1n+k, 1n+k, suffix, modulus, cap, 0, 0), acc})

type RowChoice is Data:
  UnconstrainedRow{}
  RequireOne{}
  RequireZero{}

def child(choice: RowChoice, node: RowFactors) -> RowFactors:
  match choice node:
    case UnconstrainedRow{} RowBranches{free, on, off}: free
    case RequireOne{} RowBranches{free, on, off}: on
    case RequireZero{} RowBranches{free, on, off}: off
    case _ _: MissingFactors{}

type Profile is Data:
  RowProfile{on: U32, off: U32, node: RowFactors}

def descend(choice: RowChoice, +flag: U32, profile: Profile) -> Profile:
  match choice profile:
    case UnconstrainedRow{} RowProfile{on, off, node}:
      RowProfile{on, off, child(UnconstrainedRow{}, node)}
    case RequireOne{} RowProfile{on, off, node}:
      RowProfile{U32.or(on, flag), off, child(RequireOne{}, node)}
    case RequireZero{} RowProfile{on, off, node}:
      RowProfile{on, U32.or(off, flag), child(RequireZero{}, node)}

def leaf_power(exponent: Nat, node: RowFactors) -> Maybe<&2, +List<Nat>>:
  match node:
    case WholeColumns{powers}: List.get(&2, +List<Nat>, powers, exponent)
    case _: None{}

type Coverage is Data:
  Covers{height: Nat, exponent: Nat, modulus: Nat, holes: Nat}

type Cache is Data:
  OnDemand{}
  Prepared{by_height: +List<RowFactors>, coefficients: Nat, coverage: Coverage}

def row_coefficients(rows: Nat, +per_leaf: Nat) -> Nat:
  match rows:
    case 0n: per_leaf
    case 1n+k:
      +child = row_coefficients(k, per_leaf)
      Nat.add(child, Nat.add(child, child))

def height_coefficients(height: Nat, +per_leaf: Nat, prior: Nat) -> Nat:
  match height:
    case 0n: Nat.add(per_leaf, prior)
    case 1n++k:
      height_coefficients(k, per_leaf, Nat.add(row_coefficients(1n+k, per_leaf), prior))

def prepare_fits(fits: Bool, +rows: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, size: Nat) -> Cache:
  match fits:
    case False{}: OnDemand{}
    case True{}: Prepared{height_factors(rows, suffix, modulus, cap, []), size, Covers{rows, suffix, modulus, cap}}

def required_coefficients(height: Nat, columns: Nat, modulus: Nat, cap: Nat) -> Nat:
  height_coefficients(height, Nat.mul(columns, buckets(cap, modulus)), 0n)

def prepare(+height: Nat, columns: Nat, +modulus: Nat, +cap: Nat, budget: Nat) -> Cache:
  match columns:
    case 0n: OnDemand{}
    case 1n++tail:
      +size = required_coefficients(height, 1n+tail, modulus, cap)
      prepare_fits(Nat.is_le(size, budget), height, tail, modulus, cap, size)

def stored(cache: Cache) -> Nat:
  match cache:
    case OnDemand{}: 0n
    case Prepared{by_height, size, coverage}: size

def available(found: Maybe<&2, RowFactors>) -> RowFactors:
  match found:
    case None{}: MissingFactors{}
    case Some{node}: node

def root(height: Nat, cache: Cache) -> RowFactors:
  match cache:
    case OnDemand{}: MissingFactors{}
    case Prepared{by_height, size, coverage}: available(List.get(&2, RowFactors, by_height, height))

def start_profile(height: Nat, cache: Cache) -> Profile:
  RowProfile{0, 0, root(height, cache)}

# Skip lookup for requests outside the rectangle or modulus of the table.
def covers_query(height: Nat, exponent: Nat, +modulus: Nat, holes: Nat, built: Coverage) -> Bool:
  Covers{rows, suffix, stored_modulus, cap} = built
  Bool.and(Nat.is_lt(0n, modulus), Bool.and(Nat.is_eq(modulus, stored_modulus),
    Bool.and(Nat.is_le(height, rows), Bool.and(Nat.is_le(exponent, suffix), Nat.is_le(holes, cap)))))

def usable(height: Nat, exponent: Nat, modulus: Nat, holes: Nat, cache: Cache) -> Bool:
  match cache:
    case OnDemand{}: False{}
    case Prepared{by_height, size, coverage}: covers_query(height, exponent, modulus, holes, coverage)

def choose_for_query(fits: Bool, cache: Cache) -> Cache:
  match fits:
    case False{}: OnDemand{}
    case True{}: cache

def for_query(height: Nat, exponent: Nat, modulus: Nat, holes: Nat, +cache: Cache) -> Cache:
  choose_for_query(usable(height, exponent, modulus, holes, cache), cache)
