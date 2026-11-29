import Base
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecFactored.bend as F

# 34. Order of column factors

def retreat(quota: Nat, residue: Nat) -> Nat:
  match residue:
    case 0n: quota
    case 1n+k: k

def retreat_quotient(quotient: Nat, remainder: Nat) -> Nat:
  match remainder:
    case 0n: Nat.sub(quotient, 1n)
    case 1n+k: quotient

# The input pair represents a positive length at radix quota + 1.
def previous_split(quota: Nat, parts: Nat & Nat) -> Nat & Nat:
  (quotient, +remainder) = parts
  (retreat_quotient(quotient, remainder), retreat(quota, remainder))

def rewind(count: Nat, +quota: Nat, residue: Nat) -> Nat:
  match count:
    case 0n: residue
    case 1n+k: rewind(k, quota, retreat(quota, residue))

# Guarantees: a legal residue debit is exactly that many backward unit steps around the residue cycle.
# Why it matters: the executable formula uses natural subtraction, so its cyclic meaning needs the canonical-residue bounds.
law codec_factored_residue_rewind:
  for +quota: Nat
  for +residue: Nat
  for +debit: Nat
  for residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  for debit_ok: {Nat.is_le(debit, quota) == True{} : Bool}
  {P.residue_needed(1n+quota, residue, debit) == rewind(debit, quota, residue) : Nat}

# Guarantees: two bounded residue debits commute, including when either debit or both wrap around zero.
# Why it matters: changing the order of column factors cannot change the adjusted residue.
law codec_factored_residue_commutes:
  for +quota: Nat
  for +residue: Nat
  for +a: Nat
  for +b: Nat
  for +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  for +a_ok: {Nat.is_le(a, quota) == True{} : Bool}
  for +b_ok: {Nat.is_le(b, quota) == True{} : Bool}
  {P.residue_needed(1n+quota, P.residue_needed(1n+quota, residue, a), b) ==
    P.residue_needed(1n+quota, P.residue_needed(1n+quota, residue, b), a) : Nat}

def pair_if(fits: Bool, +modulus: Nat, holes: Nat, residue: Nat, table: +List<Nat>, outer: P.Term, inner: P.Term) -> Nat:
  match fits outer:
    case False{} _: 0n
    case True{} P.Monomial{used, row, weight}:
      Nat.mul(weight, P.convolution_term(modulus, Nat.sub(holes, used), P.residue_needed(modulus, residue, row), table, inner))

def pair(modulus: Nat, +holes: Nat, residue: Nat, table: +List<Nat>, outer: P.Term, inner: P.Term) -> Nat:
  P.Monomial{+used, row, weight} = outer
  pair_if(Nat.is_le(used, holes), modulus, holes, residue, table, P.Monomial{used, row, weight}, inner)

def normalized(quota: Nat, term: P.Term) -> Data:
  P.Monomial{holes, residue, weight} = term
  {Nat.is_le(residue, quota) == True{} : Bool}

# Guarantees: exchanging two monomials preserves the resulting weighted coefficient lookup, including both hole guards.
# Why it matters: the double sum used by two column factors is built from these terms.
law codec_factored_monomial_order:
  for +quota: Nat
  for +holes: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +a: P.Term
  for +b: P.Term
  for residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  for a_ok: normalized(quota, a)
  for b_ok: normalized(quota, b)
  {pair(1n+quota, holes, residue, table, a, b) == pair(1n+quota, holes, residue, table, b, a) : Nat}

type TermChecks<-quota: Nat, -first: P.Term, -rest: +List<P.Term>> is Data:
  CheckedTerms{head: normalized(quota, first), tail: all_normalized(quota, rest)}

def all_normalized(-quota: Nat, terms: +List<P.Term>) -> Data:
  match terms:
    case []: Unit
    case Con{first, rest}: TermChecks<quota, first, rest>

def row_sum(+modulus: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>, +outer: P.Term, terms: +List<P.Term>) -> Nat:
  match terms:
    case []: 0n
    case Con{first, rest}:
      Nat.add(pair(modulus, holes, residue, table, outer, first), row_sum(modulus, holes, residue, table, outer, rest))

def cross_sum(+modulus: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>, left: +List<P.Term>, +right: +List<P.Term>) -> Nat:
  match left:
    case []: 0n
    case Con{first, rest}:
      Nat.add(row_sum(modulus, holes, residue, table, first, right), cross_sum(modulus, holes, residue, table, rest, right))

# Guarantees: two complete column factors commute at each in-range coefficient even when the intermediate product is truncated to the table cap.
# Why it matters: cached and uncached computation can move a column factor across another without changing a queried count.
law codec_factored_column_order:
  for +quota: Nat
  for +cap: Nat
  for +holes: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +left: +List<P.Term>
  for +right: +List<P.Term>
  for +holes_ok: {Nat.is_le(holes, cap) == True{} : Bool}
  for +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  for left_ok: all_normalized(quota, left)
  for right_ok: all_normalized(quota, right)
  {P.convolution(1n+quota, holes, residue, P.advance(P.buckets(cap, 1n+quota), 1n+quota, right, table), left) ==
    P.convolution(1n+quota, holes, residue, P.advance(P.buckets(cap, 1n+quota), 1n+quota, left, table), right) : Nat}

# Guarantees: a factor can move across any number of repeated factors in the whole rectangular coefficient table.
# Why it matters: the partial-column factor can move from the start of the exact product to the end.
law codec_factored_power_order:
  for +exponent: Nat
  for +quota: Nat
  for +cap: Nat
  for +table: +List<Nat>
  for +column: +List<P.Term>
  for +repeated: +List<P.Term>
  for +column_ok: all_normalized(quota, column)
  for +repeated_ok: all_normalized(quota, repeated)
  {P.advance(P.buckets(cap, 1n+quota), 1n+quota, column,
      P.power(exponent, P.buckets(cap, 1n+quota), 1n+quota, repeated, table)) ==
    P.power(exponent, P.buckets(cap, 1n+quota), 1n+quota, repeated,
      P.advance(P.buckets(cap, 1n+quota), 1n+quota, column, table)) : +List<Nat>}

# Guarantees: for the same table cap, the cached cumulative query equals the uncached exact-hole product followed by summation.
# Why it matters: it validates both the change of factor order and the change of coefficient representation together.
law codec_factored_cached_product_order:
  for +exponent: Nat
  for +quota: Nat
  for +cap: Nat
  for +holes: Nat
  for +residue: Nat
  for +table: +List<Nat>
  for +column: +List<P.Term>
  for +repeated: +List<P.Term>
  for holes_ok: {Nat.is_le(holes, cap) == True{} : Bool}
  for residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  for column_ok: all_normalized(quota, column)
  for repeated_ok: all_normalized(quota, repeated)
  {P.convolution(1n+quota, holes, residue,
      P.prefix(P.buckets(cap, 1n+quota), 0n, 1n+quota,
        P.power(exponent, P.buckets(cap, 1n+quota), 1n+quota, repeated, table)), column) ==
    P.at_most(holes, 1n+quota, residue,
      P.power(exponent, P.buckets(cap, 1n+quota), 1n+quota, repeated,
        P.advance(P.buckets(cap, 1n+quota), 1n+quota, column, table))) : Nat}

# Guarantees: every monomial emitted by the executable column generator has a canonical residue.
# Why it matters: generated factors satisfy the residue premises of the reordering laws.
law codec_factored_column_normalized:
  for +height: Nat
  for +quota: Nat
  for +cap: Nat
  for +on: U32
  for +off: U32
  all_normalized(quota, P.column(height, 1n+quota, cap, on, off))

# Guarantees: the two executable table-free products agree when the requested residue and both factors are canonical.
# Why it matters: the faster cumulative path preserves the exact-hole result for a generated column product.
law codec_factored_uncached_cumulative_exact:
  for +exponent: Nat
  for +quota: Nat
  for +cap: Nat
  for +residue: Nat
  for +first: +List<P.Term>
  for +full: +List<P.Term>
  for residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}
  for first_ok: all_normalized(quota, first)
  for full_ok: all_normalized(quota, full)
  {F.uncached_product(True{}, 1n+quota, cap, residue, exponent, first, full) ==
    F.uncached_product(False{}, 1n+quota, cap, residue, exponent, first, full) : Nat}
