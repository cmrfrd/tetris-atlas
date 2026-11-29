# An algebraic compiled plan for positive hole budgets. For each exact board
# height, inclusion-exclusion enforces nonempty rows below it and forbids full
# rows. Each resulting pair of row masks gives a product of column polynomials.
# The degrees track holes and occupied-cell residue. Only one product is live.
import Base
import ./Cells.bend as Cells
import ./BoardCodec.bend as B
import ./CodecCatalog.bend as C
import ./CodecCounting.bend as F
import ./CodecFactors.bend as P
import ./CodecResidual.bend as R
import ./Game.bend as Game

type Product is Data:
  Factors{height: Nat, modulus: Nat, suffix_columns: Nat, cap: Nat, need_residue: Nat, fixed_ones: U32, fixed_zeros: U32}

def uncached_product(cumulative: Bool, +modulus: Nat, +cap: Nat, residue: Nat, columns: Nat,
  first: +List<P.Term>, full: +List<P.Term>) -> Nat:
  match cumulative:
    case False{}:
      +length = P.buckets(cap, modulus)
      initial = P.advance(length, modulus, first, P.unit(length))
      P.at_most(cap, modulus, residue, P.power(columns, length, modulus, full, initial))
    case True{}:
      +length = P.buckets(cap, modulus)
      initial = P.prefix(length, 0n, modulus, P.unit(length))
      P.convolution(modulus, cap, residue, P.power(columns, length, modulus, full, initial), first)

def product_mass(height: Nat, +modulus: Nat, columns: Nat, +cap: Nat, +residue: Nat,
  on: U32, off: U32, first: +List<P.Term>, cached: Maybe<&2, +List<Nat>>) -> Nat:
  match cached:
    case Some{tail}: P.convolution(modulus, cap, residue, tail, first)
    case None{}:
      uncached_product(Nat.is_lt(residue, modulus), modulus, cap, residue, columns, first, P.column(height, modulus, cap, on, off))

def constrained_product(valid: Bool, +height: Nat, +modulus: Nat, +columns: Nat, +cap: Nat,
  residue: Nat, required: U32, forbidden: U32, +on: U32, +off: U32, node: P.RowFactors) -> Nat:
  match valid:
    case False{}: 0n
    case True{}:
      first = P.column(height, modulus, cap, required, forbidden)
      product_mass(height, modulus, columns, cap, residue, on, off, first, P.leaf_power(columns, node))

def constrained(product: Product, profile: P.Profile) -> Nat:
  Factors{height, modulus, columns, cap, residue, fixed_ones, fixed_zeros} = product
  P.RowProfile{+on, +off, node} = profile
  +required = U32.or(on, fixed_ones)
  +forbidden = U32.or(off, fixed_zeros)
  constrained_product(U32.is_zero(U32.and(required, forbidden)), height, modulus, columns, cap, residue,
    required, forbidden, on, off, node)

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
def exclude(rows: Nat, +product: Product, +common: U32, +occupied: U32, +profile: P.Profile) -> SignedMass:
  match rows:
    case 0n: Tally{constrained(product, profile), 0n}
    case 1n++k:
      +flag = U32.shln(1, k)
      regular = exclude(k, product, common, occupied, P.descend(P.UnconstrainedRow{}, flag, profile))
      empty = term_enabled(U32.is_zero(U32.and(occupied, flag)),
        unit => exclude(k, product, common, occupied, P.descend(P.RequireZero{}, flag, profile)))
      full = term_enabled(U32.is_ne(U32.and(common, flag), 0),
        unit => exclude(k, product, common, occupied, P.descend(P.RequireOne{}, flag, profile)))
      filter_row(regular, empty, full)

def restrict_height(allowed: Bool, +height: Nat, modulus: Nat, columns: Nat, cap: Nat, residue: Nat, +fixed_ones: U32,
  +fixed_zeros: U32, common: U32, occupied: U32, cache: P.Cache) -> SignedMass:
  match allowed:
    case False{}: Tally{0n, 0n}
    case True{}:
      exclude(height, Factors{height, modulus, columns, cap, residue, fixed_ones, fixed_zeros},
        U32.and(common, U32.not(fixed_zeros)), U32.or(occupied, fixed_ones), P.start_profile(height, cache))

def height_term(+height: Nat, modulus: Nat, columns: Nat, cap: Nat, residue: Nat, +fixed_ones: U32, fixed_zeros: U32,
  common: U32, +occupied: U32, cache: P.Cache) -> SignedMass:
  restrict_height(U32.is_zero(U32.shrn(U32.or(occupied, fixed_ones), height)), height, modulus, columns, cap, residue, fixed_ones,
    fixed_zeros, common, occupied, cache)

type Prefix is Data:
  TailFactors{modulus: Nat, columns: Nat, cap: Nat, need: Nat, ones: U32, zeros: U32, common: U32, occupied: U32, cache: P.Cache}

def one_height(height: Nat, prefix: Prefix) -> SignedMass:
  TailFactors{modulus, columns, cap, need, ones, zeros, common, occupied, cache} = prefix
  height_term(height, modulus, columns, cap, need, ones, zeros, common, occupied, cache)

def heights(height: Nat, +prefix: Prefix) -> SignedMass:
  match height:
    case 0n: one_height(0n, prefix)
    case 1n++k: sum_terms(one_height(1n+k, prefix), heights(k, prefix))

def checked_heights(+height: Nat, prefix: Prefix) -> SignedMass:
  TailFactors{+modulus, +columns, +cap, need, ones, zeros, common, occupied, cache} = prefix
  heights(height, TailFactors{modulus, columns, cap, need, ones, zeros, common, occupied,
    P.for_query(height, columns, modulus, cap, cache)})

def prefix_factors(+rows: Nat, +modulus: Nat, columns: Nat, +open: Nat, common: U32, occupied: U32,
  +current: U32, left: U32, residue: U32, cache: P.Cache) -> Prefix:
  +seen_cells = Cells.column_count(current)
  partial_holes = Nat.sub(Game.height(current), seen_cells)
  +ones = U32.shln(current, open)
  zeros = U32.and(U32.xor(P.window(rows), P.window(open)), U32.not(ones))
  need = Nat.mod(Nat.sub(Nat.add(seen_cells, modulus), U32.to_nat(residue)), modulus)
  TailFactors{modulus, columns, Nat.add(U32.to_nat(left), partial_holes), need, ones, zeros, common, occupied, cache}

def net(tally: SignedMass) -> Nat:
  Tally{p, n} = tally
  Nat.sub(p, n)

def in_column(+rows: Nat, modulus: U32, common: U32, occupied: U32, current: U32, left: U32, residue: U32,
  remaining: Nat & Nat, cache: P.Cache) -> Nat:
  (columns, open) = remaining
  net(checked_heights(rows, prefix_factors(rows, U32.to_nat(modulus), columns, 1n+open, common, occupied, current, left, residue, cache)))

def live_count(remaining: Nat, rules: R.Rules, common: U32, occupied: U32, current: U32, left: U32, residue: U32, cache: P.Cache) -> Nat:
  R.Rules{+rows, modulus} = rules
  in_column(rows, modulus, common, occupied, current, left, residue, R.split_remaining(rows, remaining), cache)

def count_with(rules: R.Rules, remaining: Nat, state: R.State, cache: P.Cache) -> Nat:
  match remaining state:
    case _ R.Rejected{}: 0n
    case 0n live: B.size(R.accepts(live))
    case 1n+k R.Live{common, occupied, current, left, residue}:
      live_count(k, rules, common, occupied, current, left, residue, cache)

def count(rules: R.Rules, remaining: Nat, state: R.State) -> Nat:
  count_with(rules, remaining, state, P.OnDemand{})

type Codec<-key: C.Key> is Data:
  Plan{rules: R.Rules, initial: R.State, size: Nat, cache: P.Cache}

def within_native(+key: C.Key) -> Bool:
  C.CodecKey{game, rows, holes} = key
  Bool.and(C.valid(key), Nat.is_le(Nat.add(C.width(key), Nat.mul(2n, rows)), 48n))

def prepare(key: C.Key, budget: Nat) -> P.Cache:
  C.CodecKey{C.Dimensions{+columns, playable}, +rows, holes} = key
  modulus = C.cell_modulus(Nat.mod(columns, 4n))
  cap = Nat.min(holes, Nat.mul(columns, rows))
  P.prepare(rows, columns, modulus, cap, budget)

def plan_with(+key: C.Key, +cache: P.Cache) -> Codec<key>:
  +rules = R.rules(key)
  +initial = R.initial(key)
  Plan{rules, initial, count_with(rules, C.width(key), initial, cache), cache}

def guarded(+key: C.Key, fits: Bool, budget: Nat) -> Maybe<&2, Codec<key>>:
  match fits:
    case False{}: None{}
    case True{}: Some{plan_with(key, prepare(key, budget))}

def compile_cached(+key: C.Key, budget: Nat) -> Maybe<&2, Codec<key>>:
  guarded(key, within_native(key), budget)

def compile(key: C.Key) -> Maybe<&2, Codec<key>>:
  compile_cached(key, 0n)

def with_holes(key: C.Key, holes: Nat) -> C.Key:
  C.CodecKey{game, rows, former} = key
  C.CodecKey{game, rows, holes}

def reuse_if(-key: C.Key, allowed: Bool, fit: Unit -> Codec<key>) -> Maybe<&2, Codec<key>>:
  match allowed:
    case False{}: None{}
    case True{}: Some{fit(Unit{})}

# Bind another key to the same table. Query coverage determines when it is usable.
def compile_reusing(+key: C.Key, -source: C.Key, codec: Codec<source>) -> Maybe<&2, Codec<key>>:
  Plan{rules, initial, total, cache} = codec
  reuse_if(key, within_native(key), unit => plan_with(key, cache))

# Reuse a plan built for this geometry at a smaller hole budget.
def restrict_holes(source: C.Key, +holes: Nat, codec: Codec<source>) -> Maybe<&2, Codec<with_holes(source, holes)>>:
  C.CodecKey{game, rows, maximum} = source
  Plan{rules, initial, total, cache} = codec
  +key = {C.CodecKey{game, rows, holes} : C.Key}
  reuse_if(key, Bool.and(Nat.is_le(holes, maximum), within_native(key)), unit => plan_with(key, cache))

def capacity(-key: C.Key, codec: Codec<key>) -> Nat:
  Plan{rules, initial, total, cache} = codec
  total

def coefficients(-key: C.Key, codec: Codec<key>) -> Nat:
  Plan{rules, initial, total, cache} = codec
  P.stored(cache)

type Cursor is Data:
  At{rules: R.Rules, state: R.State, cache: P.Cache}

def step(n: Nat, cursor: Cursor, bit: Bool) -> Cursor:
  At{+rules, state, cache} = cursor
  At{rules, R.step(rules, n, state, bit), cache}

def accepts(cursor: Cursor) -> Bool:
  At{rules, state, cache} = cursor
  R.accepts(state)

def mass(n: Nat, cursor: Cursor) -> Nat:
  At{rules, state, cache} = cursor
  count_with(rules, n, state, cache)

def encode(+key: C.Key, codec: Codec<key>, word: C.Board(key)) -> Maybe<&2, Nat>:
  Plan{rules, initial, total, cache} = codec
  F.rank(~Cursor, ~step, ~accepts, ~mass, C.width(key), At{rules, initial, cache}, word)

def decode_fits(+n: Nat, cursor: Cursor, id: Nat, fits: Bool) -> Maybe<&2, Word(n)>:
  match fits:
    case False{}: None{}
    case True{}: F.select(~Cursor, ~step, ~accepts, ~mass, n, cursor, id)

def decode(+key: C.Key, codec: Codec<key>, +id: Nat) -> Maybe<&2, C.Board(key)>:
  Plan{rules, initial, total, cache} = codec
  decode_fits(C.width(key), At{rules, initial, cache}, id, Nat.is_lt(id, total))
