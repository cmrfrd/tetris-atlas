import Base
import ./Arithmetic.bend as N
import ./CodecQuery.bend as Q
import ./CodecFactoredLaws.bend as Laws
import ../Tetris/CodecFactored.bend as F
import ../Tetris/CodecFactors.bend as P

def pass_mixed(+prior: F.SignedMass, +expected: Nat, witness: Laws.balanced(prior, expected)) ->
  Laws.balanced(Laws.weights(Laws.MixedRow{}, prior), expected):
  F.Tally{+p, +n} = prior
  %Equal.sym(Nat, Nat.add(p, 0n), p, N.add_zero(p)) : {_ == Nat.add(Nat.add(n, 0n), expected) : Nat}
  %Equal.sym(Nat, Nat.add(n, 0n), n, N.add_zero(n)) : {p == Nat.add(_, expected) : Nat}
  witness

def cancel_empty(prior: F.SignedMass) -> Laws.balanced(Laws.weights(Laws.EmptyRow{}, prior), 0n):
  F.Tally{+p, +n} = prior
  %Equal.sym(Nat, Nat.add(n, 0n), n, N.add_zero(n)) : {Nat.add(p, _) == Nat.add(Nat.add(n, Nat.add(p, 0n)), 0n) : Nat}
  %Equal.sym(Nat, Nat.add(p, 0n), p, N.add_zero(p)) : {Nat.add(p, n) == Nat.add(Nat.add(n, _), 0n) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(n, p), 0n), Nat.add(n, p), N.add_zero(Nat.add(n, p))) : {Nat.add(p, n) == _ : Nat}
  N.add_comm(p, n)

def cancel_full(prior: F.SignedMass) -> Laws.balanced(Laws.weights(Laws.FullRow{}, prior), 0n):
  F.Tally{+p, +n} = prior
  %Equal.sym(Nat, Nat.add(Nat.add(n, p), 0n), Nat.add(n, p), N.add_zero(Nat.add(n, p))) : {Nat.add(p, n) == _ : Nat}
  N.add_comm(p, n)

def Laws.codec_factored_row_cancellation(rows, amount):
  match rows:
    case Nil{}: {==}
    case Con{Laws.MixedRow{}, +tail}:
      pass_mixed(Laws.sieve(tail, amount), Laws.retained(tail, amount), Laws.codec_factored_row_cancellation(tail, amount))
    case Con{Laws.EmptyRow{}, tail}: cancel_empty(Laws.sieve(tail, amount))
    case Con{Laws.FullRow{}, tail}: cancel_full(Laws.sieve(tail, amount))

def add_balanced(+first: F.SignedMass, +second: F.SignedMass, +left: Nat, +right: Nat,
  first_ok: Laws.balanced(first, left), second_ok: Laws.balanced(second, right)) ->
  Laws.balanced(F.sum_terms(first, second), Nat.add(left, right)):
  F.Tally{+p, +n} = first
  F.Tally{+q, +m} = second
  %Equal.sym(Nat, p, Nat.add(n, left), first_ok) :
    {Nat.add(_, q) == Nat.add(Nat.add(n, m), Nat.add(left, right)) : Nat}
  %Equal.sym(Nat, q, Nat.add(m, right), second_ok) :
    {Nat.add(Nat.add(n, left), _) == Nat.add(Nat.add(n, m), Nat.add(left, right)) : Nat}
  N.regroup(n, left, m, right)

def Laws.codec_factored_weighted_mass(completions):
  match completions:
    case []: {==}
    case Con{Laws.Weighted{+rows, +amount}, +tail}:
      add_balanced(Laws.sieve(rows, amount), Laws.all_weights(tail), Laws.retained(rows, amount), Laws.legal_weight(tail),
        Laws.codec_factored_row_cancellation(rows, amount), Laws.codec_factored_weighted_mass(tail))

def Laws.codec_factored_power_lookup(exponent, extra, length, modulus, terms, initial):
  match exponent extra:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+k _:
      Laws.codec_factored_power_lookup(k, extra, length, modulus, terms, P.advance(length, modulus, terms, initial))

def budget_bound(fits: Bool, rows: Nat, suffix: Nat, modulus: Nat, cap: Nat, +size: Nat, +budget: Nat,
  evidence: {Nat.is_le(size, budget) == fits : Bool}) ->
  {Nat.is_le(P.stored(P.prepare_fits(fits, rows, suffix, modulus, cap, size)), budget) == True{} : Bool}:
  match fits:
    case False{}: N.zero_le(budget)
    case True{}: evidence

def Laws.codec_factored_cache_budget(height, columns, modulus, cap, budget):
  match columns:
    case 0n: N.zero_le(budget)
    case 1n++tail:
      +size = P.required_coefficients(height, 1n+tail, modulus, cap)
      budget_bound(Nat.is_le(size, budget), height, tail, modulus, cap, size, budget, {==})

def prefix_slots(+length: Nat, +index: Nat, +modulus: Nat, +table: +List<Nat>) ->
  {List.length(&2, Nat, P.prefix(length, index, modulus, table)) == length : Nat}:
  match length:
    case 0n: {==}
    case 1n+k:
      Equal.cong(Nat, Nat, n => 1n+n, List.length(&2, Nat, P.prefix(k, 1n+index, modulus, table)), k,
        prefix_slots(k, 1n+index, modulus, table))

def power_slots(exponent: Nat, +length: Nat, +modulus: Nat, +terms: +List<P.Term>, +initial: +List<Nat>) ->
  {Laws.coefficients(P.power_list(exponent, length, modulus, terms, initial)) == Nat.mul(1n+exponent, length) : Nat}:
  match exponent:
    case 0n:
      Q.sum_exact(List.length(&2, Nat, P.prefix(length, 0n, modulus, initial)), 0n, length, 0n,
        prefix_slots(length, 0n, modulus, initial), {==})
    case 1n++k:
      +after = P.advance(length, modulus, terms, initial)
      Q.sum_exact(List.length(&2, Nat, P.prefix(length, 0n, modulus, initial)),
        Laws.coefficients(P.power_list(k, length, modulus, terms, after)), length, Nat.mul(1n+k, length),
        prefix_slots(length, 0n, modulus, initial), power_slots(k, length, modulus, terms, after))

def three_slots(-a: Nat, -b: Nat, -c: Nat, -expected: Nat,
  a_size: {a == expected : Nat}, b_size: {b == expected : Nat}, c_size: {c == expected : Nat}) ->
  {Nat.add(a, Nat.add(b, c)) == Nat.add(expected, Nat.add(expected, expected)) : Nat}:
  Q.sum_exact(a, Nat.add(b, c), expected, Nat.add(expected, expected),
    a_size, Q.sum_exact(b, c, expected, expected, b_size, c_size))

def tree_slots(+rows: Nat, +height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +on: U32, +off: U32) ->
  {Laws.tree_coefficients(P.row_factors(rows, height, suffix, modulus, cap, on, off)) ==
    P.row_coefficients(rows, Nat.mul(1n+suffix, P.buckets(cap, modulus))) : Nat}:
  match rows:
    case 0n:
      +length = P.buckets(cap, modulus)
      power_slots(suffix, length, modulus, P.column(height, modulus, cap, on, off), P.unit(length))
    case 1n++k:
      +bit = U32.shln(1, k)
      +ones = U32.or(on, bit)
      +zeros = U32.or(off, bit)
      three_slots(
        Laws.tree_coefficients(P.row_factors(k, height, suffix, modulus, cap, on, off)),
        Laws.tree_coefficients(P.row_factors(k, height, suffix, modulus, cap, ones, off)),
        Laws.tree_coefficients(P.row_factors(k, height, suffix, modulus, cap, on, zeros)),
        P.row_coefficients(k, Nat.mul(1n+suffix, P.buckets(cap, modulus))),
        tree_slots(k, height, suffix, modulus, cap, on, off),
        tree_slots(k, height, suffix, modulus, cap, ones, off),
        tree_slots(k, height, suffix, modulus, cap, on, zeros))

def layer_cost(+height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +acc: +List<P.RowFactors>) ->
  {Laws.roots_coefficients(Con{P.row_factors(height, height, suffix, modulus, cap, 0, 0), acc}) ==
    Nat.add(P.row_coefficients(height, Nat.mul(1n+suffix, P.buckets(cap, modulus))), Laws.roots_coefficients(acc)) : Nat}:
  Q.sum_exact(Laws.tree_coefficients(P.row_factors(height, height, suffix, modulus, cap, 0, 0)), Laws.roots_coefficients(acc),
    P.row_coefficients(height, Nat.mul(1n+suffix, P.buckets(cap, modulus))), Laws.roots_coefficients(acc),
    tree_slots(height, height, suffix, modulus, cap, 0, 0), {==})

def height_slots(+height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +acc: +List<P.RowFactors>) ->
  {Laws.roots_coefficients(P.height_factors(height, suffix, modulus, cap, acc)) ==
    P.height_coefficients(height, Nat.mul(1n+suffix, P.buckets(cap, modulus)), Laws.roots_coefficients(acc)) : Nat}:
  match height:
    case 0n: layer_cost(0n, suffix, modulus, cap, acc)
    case 1n++k:
      +next : +List<P.RowFactors> = Con{P.row_factors(1n+k, 1n+k, suffix, modulus, cap, 0, 0), acc}
      %layer_cost(1n+k, suffix, modulus, cap, acc) :
        {Laws.roots_coefficients(P.height_factors(k, suffix, modulus, cap, next)) ==
          P.height_coefficients(k, Nat.mul(1n+suffix, P.buckets(cap, modulus)), _) : Nat}
      height_slots(k, suffix, modulus, cap, next)

def actual_when(fits: Bool, +height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat) ->
  {Laws.actual_coefficients(P.prepare_fits(fits, height, suffix, modulus, cap, P.required_coefficients(height, 1n+suffix, modulus, cap))) ==
    P.stored(P.prepare_fits(fits, height, suffix, modulus, cap, P.required_coefficients(height, 1n+suffix, modulus, cap))) : Nat}:
  match fits:
    case False{}: {==}
    case True{}: height_slots(height, suffix, modulus, cap, [])

def Laws.codec_factored_cache_size(height, columns, modulus, cap, budget):
  match columns:
    case 0n: {==}
    case 1n++tail:
      actual_when(Nat.is_le(P.required_coefficients(height, 1n+tail, modulus, cap), budget), height, tail, modulus, cap)
