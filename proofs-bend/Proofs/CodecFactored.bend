import Base
import ./Arithmetic.bend as N
import ./CodecFactoredLaws.bend as Laws
import ../Tetris/CodecFactored.bend as F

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
