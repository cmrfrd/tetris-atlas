# A table-free compiled plan for positive hole budgets. For each exact board
# height, inclusion-exclusion enforces nonempty rows below it and forbids full
# rows. Each resulting pair of row masks gives a product of column polynomials.
# The degrees track holes and occupied-cell residue. Only one product is live.
import Base
import ./BoardCodec.bend as B
import ./CodecCatalog.bend as C
import ./CodecCounting.bend as F
import ./CodecResidual.bend as R
import ./Game.bend as Game

type Term is Data:
  Monomial{holes: Nat, residue: Nat, weight: Nat}

def window(rows: Nat) -> U32:
  U32.sub(U32.shln(1, rows), 1)

# C(free,j+1) from C(free,j). The loop stops before subtraction can go negative.
def binomial_terms(left: Nat, +free: Nat, +height: Nat, +modulus: Nat, +extra: Nat, +holes: Nat,
  +choose: Nat, coefficients: +List<Term>) -> +List<Term>:
  match left:
    case 0n: Con{Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choose}, coefficients}
    case 1n+k:
      next : +List<Term> = Con{Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choose}, coefficients}
      binomial_terms(k, free, height, modulus, 1n+extra, 1n+holes,
        Nat.div(Nat.mul(choose, Nat.sub(free, extra)), 1n+extra), next)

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

def use_term(fits: Bool, +modulus: Nat, holes: Nat, residue: Nat, prior: +List<Nat>, used: Nat, row: Nat, weight: Nat) -> Nat:
  match fits:
    case False{}: 0n
    case True{}:
      needed = Nat.mod(Nat.sub(Nat.add(residue, modulus), row), modulus)
      index = Nat.add(Nat.mul(Nat.sub(holes, used), modulus), needed)
      Nat.mul(weight, coefficient(List.get(&2, Nat, prior, index)))

def convolution_term(modulus: Nat, +holes: Nat, residue: Nat, prior: +List<Nat>, term: Term) -> Nat:
  Monomial{+used, row, weight} = term
  use_term(Nat.is_le(used, holes), modulus, holes, residue, prior, used, row, weight)

def convolution(+modulus: Nat, +holes: Nat, +residue: Nat, +prior: +List<Nat>, terms: +List<Term>) -> Nat:
  match terms:
    case Nil{}: 0n
    case Con{term, tail}:
      Nat.add(convolution_term(modulus, holes, residue, prior, term), convolution(modulus, holes, residue, prior, tail))

def convolve_bucket(modulus: Nat, prior: +List<Nat>, terms: +List<Term>, parts: Nat & Nat) -> Nat:
  (holes, residue) = parts
  convolution(modulus, holes, residue, prior, terms)

def product_table(size: Nat, +index: Nat, +modulus: Nat, +prior: +List<Nat>, +terms: +List<Term>) -> +List<Nat>:
  match size:
    case 0n: []
    case 1n+k:
      Con{convolve_bucket(modulus, prior, terms, Nat.divmod(index, modulus)), product_table(k, 1n+index, modulus, prior, terms)}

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
    case 0n: coefficient(List.get(&2, Nat, table, residue))
    case 1n++k:
      value = coefficient(List.get(&2, Nat, table, Nat.add(Nat.mul(1n+k, modulus), residue)))
      Nat.add(value, at_most(k, modulus, residue, table))

type Product is Data:
  Factors{height: Nat, modulus: Nat, suffix_columns: Nat, cap: Nat, need_residue: Nat, fixed_ones: U32, fixed_zeros: U32}

def constrained_product(valid: Bool, +height: Nat, +modulus: Nat, columns: Nat, +cap: Nat,
  residue: Nat, required: U32, forbidden: U32, on: U32, off: U32) -> Nat:
  match valid:
    case False{}: 0n
    case True{}:
      +length = Nat.mul(1n+cap, modulus)
      first = column(height, modulus, cap, required, forbidden)
      full = column(height, modulus, cap, on, off)
      prior = product_table(length, 0n, modulus, Con{1n, zeroes(Nat.sub(length, 1n))}, first)
      at_most(cap, modulus, residue, power(columns, length, modulus, full, prior))

def constrained(product: Product, +on: U32, +off: U32) -> Nat:
  Factors{height, modulus, columns, cap, residue, fixed_ones, fixed_zeros} = product
  +required = U32.or(on, fixed_ones)
  +forbidden = U32.or(off, fixed_zeros)
  constrained_product(U32.is_zero(U32.and(required, forbidden)), height, modulus, columns, cap, residue,
    required, forbidden, on, off)

type SignedMass is Data:
  Tally{positive: Nat, negative: Nat}

def sum_terms(a: SignedMass, b: SignedMass) -> SignedMass:
  Tally{p, n} = a
  Tally{q, m} = b
  Tally{Nat.add(p, q), Nat.add(n, m)}

def negate(terms: SignedMass) -> SignedMass:
  Tally{p, n} = terms
  Tally{n, p}

def term_enabled(enabled: Bool, term: Unit -> SignedMass) -> SignedMass:
  match enabled:
    case False{}: Tally{0n, 0n}
    case True{}: term(Unit{})

def filter_row(keep: SignedMass, subtract_empty: SignedMass, subtract_full: SignedMass) -> SignedMass:
  sum_terms(keep, sum_terms(negate(subtract_empty), negate(subtract_full)))

# A row already occupied cannot be empty. A row absent from the completed
# column intersection cannot be full. The two violations are disjoint.
def exclude(rows: Nat, +product: Product, +common: U32, +occupied: U32, +on: U32, +off: U32) -> SignedMass:
  match rows:
    case 0n: Tally{constrained(product, on, off), 0n}
    case 1n++k:
      +flag = U32.shln(1, k)
      regular = exclude(k, product, common, occupied, on, off)
      empty = term_enabled(U32.is_zero(U32.and(occupied, flag)),
        unit => exclude(k, product, common, occupied, on, U32.or(off, flag)))
      full = term_enabled(U32.is_ne(U32.and(common, flag), 0),
        unit => exclude(k, product, common, occupied, U32.or(on, flag), off))
      filter_row(regular, empty, full)

def restrict_height(allowed: Bool, +height: Nat, modulus: Nat, columns: Nat, cap: Nat, residue: Nat, +fixed_ones: U32,
  +fixed_zeros: U32, common: U32, occupied: U32) -> SignedMass:
  match allowed:
    case False{}: Tally{0n, 0n}
    case True{}:
      exclude(height, Factors{height, modulus, columns, cap, residue, fixed_ones, fixed_zeros},
        U32.and(common, U32.not(fixed_zeros)), U32.or(occupied, fixed_ones), 0, 0)

def height_term(+height: Nat, modulus: Nat, columns: Nat, cap: Nat, residue: Nat, +fixed_ones: U32, fixed_zeros: U32,
  common: U32, +occupied: U32) -> SignedMass:
  restrict_height(U32.is_zero(U32.shrn(U32.or(occupied, fixed_ones), height)), height, modulus, columns, cap, residue, fixed_ones,
    fixed_zeros, common, occupied)

type Prefix is Data:
  TailFactors{modulus: Nat, columns: Nat, cap: Nat, need: Nat, ones: U32, zeros: U32, common: U32, occupied: U32}

def one_height(height: Nat, prefix: Prefix) -> SignedMass:
  TailFactors{modulus, columns, cap, need, ones, zeros, common, occupied} = prefix
  height_term(height, modulus, columns, cap, need, ones, zeros, common, occupied)

def heights(height: Nat, +prefix: Prefix) -> SignedMass:
  match height:
    case 0n: one_height(0n, prefix)
    case 1n++k: sum_terms(one_height(1n+k, prefix), heights(k, prefix))

def prefix_factors(+rows: Nat, +modulus: Nat, columns: Nat, +open: Nat, common: U32, occupied: U32,
  +current: U32, left: U32, residue: U32) -> Prefix:
  +seen_cells = U32.popcount(current)
  partial_holes = Nat.sub(Game.height(current), seen_cells)
  +ones = U32.shln(current, open)
  zeros = U32.and(U32.xor(window(rows), window(open)), U32.not(ones))
  need = Nat.mod(Nat.sub(Nat.add(seen_cells, modulus), U32.to_nat(residue)), modulus)
  TailFactors{modulus, columns, Nat.add(U32.to_nat(left), partial_holes), need, ones, zeros, common, occupied}

def net(tally: SignedMass) -> Nat:
  Tally{p, n} = tally
  Nat.sub(p, n)

def in_column(+rows: Nat, modulus: U32, common: U32, occupied: U32, current: U32, left: U32, residue: U32,
  remaining: Nat & Nat) -> Nat:
  (columns, open) = remaining
  net(heights(rows, prefix_factors(rows, U32.to_nat(modulus), columns, 1n+open, common, occupied, current, left, residue)))

def live_count(remaining: Nat, rules: R.Rules, common: U32, occupied: U32, current: U32, left: U32, residue: U32) -> Nat:
  R.Rules{+rows, modulus} = rules
  in_column(rows, modulus, common, occupied, current, left, residue, Nat.divmod(remaining, rows))

def count(rules: R.Rules, remaining: Nat, state: R.State) -> Nat:
  match remaining state:
    case _ R.Rejected{}: 0n
    case 0n live: B.size(R.accepts(live))
    case 1n+k R.Live{common, occupied, current, left, residue}:
      live_count(k, rules, common, occupied, current, left, residue)

type Codec<-key: C.Key> is Data:
  Plan{rules: R.Rules, initial: R.State, size: Nat}

def within_native(+key: C.Key) -> Bool:
  C.CodecKey{game, rows, holes} = key
  Bool.and(C.valid(key), Nat.is_le(Nat.add(C.width(key), Nat.mul(2n, rows)), 48n))

def guarded(+key: C.Key, fits: Bool) -> Maybe<&2, Codec<key>>:
  match fits:
    case False{}: None{}
    case True{}:
      +rules = R.rules(key)
      +initial = R.initial(key)
      Some{Plan{rules, initial, count(rules, C.width(key), initial)}}

def compile(+key: C.Key) -> Maybe<&2, Codec<key>>:
  guarded(key, within_native(key))

def capacity(-key: C.Key, codec: Codec<key>) -> Nat:
  Plan{rules, initial, total} = codec
  total

type Cursor is Data:
  At{rules: R.Rules, state: R.State}

def step(n: Nat, cursor: Cursor, bit: Bool) -> Cursor:
  At{+rules, state} = cursor
  At{rules, R.step(rules, n, state, bit)}

def accepts(cursor: Cursor) -> Bool:
  At{rules, state} = cursor
  R.accepts(state)

def mass(n: Nat, cursor: Cursor) -> Nat:
  At{rules, state} = cursor
  count(rules, n, state)

def encode(+key: C.Key, codec: Codec<key>, word: C.Board(key)) -> Maybe<&2, Nat>:
  Plan{rules, initial, total} = codec
  F.rank(~Cursor, ~step, ~accepts, ~mass, C.width(key), At{rules, initial}, word)

def decode_fits(+n: Nat, cursor: Cursor, id: Nat, fits: Bool) -> Maybe<&2, Word(n)>:
  match fits:
    case False{}: None{}
    case True{}: F.select(~Cursor, ~step, ~accepts, ~mass, n, cursor, id)

def decode(+key: C.Key, codec: Codec<key>, +id: Nat) -> Maybe<&2, C.Board(key)>:
  Plan{rules, initial, total} = codec
  decode_fits(C.width(key), At{rules, initial}, id, Nat.is_lt(id, total))
