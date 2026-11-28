import Base
import ./Arithmetic.bend as N
import ./CodecQuery.bend as Q
import ./CodecFactoredLaws.bend as Laws
import ./CodecConvolution.bend as Conv
import ./CodecConvolutionLaws.bend as Convolution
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

def power_slots(exponent: Nat, +length: Nat, +modulus: Nat, +terms: +List<P.Term>, +initial: +List<Nat>,
  seed_slots: {List.length(&2, Nat, initial) == length : Nat}) ->
  {Laws.coefficients(P.power_list(exponent, length, modulus, terms, initial)) == Nat.mul(1n+exponent, length) : Nat}:
  match exponent:
    case 0n: Q.sum_exact(List.length(&2, Nat, initial), 0n, length, 0n, seed_slots, {==})
    case 1n++k:
      +after = P.advance(length, modulus, terms, initial)
      Q.sum_exact(List.length(&2, Nat, initial), Laws.coefficients(P.power_list(k, length, modulus, terms, after)),
        length, Nat.mul(1n+k, length), seed_slots, power_slots(k, length, modulus, terms, after,
          Conv.tabulate_slots(~P.ProductInputs, ~P.convolve_bucket, length, 0n, modulus, P.CoefficientProduct{initial, terms})))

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
      +unit = P.unit(length)
      power_slots(suffix, length, modulus, P.column(height, modulus, cap, on, off), P.prefix(length, 0n, modulus, unit),
        Conv.tabulate_slots(~(+List<Nat>), ~P.prefix_coefficient, length, 0n, modulus, unit))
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

def height_suffix(+built: Nat, +index: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +acc: +List<P.RowFactors>) ->
  {List.get(&2, P.RowFactors, P.height_factors(built, suffix, modulus, cap, acc), Nat.add(1n+built, index)) ==
    List.get(&2, P.RowFactors, acc, index) : Maybe<&2, P.RowFactors>}:
  match built:
    case 0n: {==}
    case 1n++k:
      +next : +List<P.RowFactors> = Con{P.row_factors(1n+k, 1n+k, suffix, modulus, cap, 0, 0), acc}
      %N.add_succ(1n+k, index) :
        {List.get(&2, P.RowFactors, P.height_factors(k, suffix, modulus, cap, next), _) ==
          List.get(&2, P.RowFactors, acc, index) : Maybe<&2, P.RowFactors>}
      height_suffix(k, 1n+index, suffix, modulus, cap, next)

def highest(+height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, acc: +List<P.RowFactors>) ->
  {List.get(&2, P.RowFactors, P.height_factors(height, suffix, modulus, cap, acc), height) ==
    Some{P.row_factors(height, height, suffix, modulus, cap, 0, 0)} : Maybe<&2, P.RowFactors>}:
  match height:
    case 0n: {==}
    case 1n++k:
      +next : +List<P.RowFactors> = Con{P.row_factors(1n+k, 1n+k, suffix, modulus, cap, 0, 0), acc}
      %N.add_zero(1n+k) :
        {List.get(&2, P.RowFactors, P.height_factors(k, suffix, modulus, cap, next), _) ==
          Some{P.row_factors(1n+k, 1n+k, suffix, modulus, cap, 0, 0)} : Maybe<&2, P.RowFactors>}
      height_suffix(k, 0n, suffix, modulus, cap, next)

def stored_height(extra: Nat, +height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, acc: +List<P.RowFactors>) ->
  {List.get(&2, P.RowFactors, P.height_factors(Nat.add(extra, height), suffix, modulus, cap, acc), height) ==
    Some{P.row_factors(height, height, suffix, modulus, cap, 0, 0)} : Maybe<&2, P.RowFactors>}:
  match extra:
    case 0n: highest(height, suffix, modulus, cap, acc)
    case 1n++k:
      +upper = Nat.add(k, height)
      stored_height(k, height, suffix, modulus, cap, Con{P.row_factors(1n+upper, 1n+upper, suffix, modulus, cap, 0, 0), acc})

def Laws.codec_factored_height_lookup(height, extra_height, suffix, modulus, cap, size):
  Equal.cong(Maybe<&2, P.RowFactors>, P.RowFactors, P.available,
    List.get(&2, P.RowFactors, P.height_factors(Nat.add(extra_height, height), suffix, modulus, cap, []), height),
    Some{P.row_factors(height, height, suffix, modulus, cap, 0, 0)}, stored_height(extra_height, height, suffix, modulus, cap, []))

def rebuild(rows: Nat, height: Nat, suffix: Nat, modulus: Nat, cap: Nat, profile: P.Profile) -> P.Profile:
  P.RowProfile{+on, +off, node} = profile
  P.RowProfile{on, off, P.row_factors(rows, height, suffix, modulus, cap, on, off)}

def descend_agrees(+choice: P.RowChoice, +rows: Nat, +height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +profile: P.Profile) ->
  {P.descend(choice, U32.shln(1, rows), rebuild(1n+rows, height, suffix, modulus, cap, profile)) ==
    rebuild(rows, height, suffix, modulus, cap, P.descend(choice, U32.shln(1, rows), profile)) : P.Profile}:
  match choice profile:
    case P.UnconstrainedRow{} P.RowProfile{on, off, node}: {==}
    case P.RequireOne{} P.RowProfile{on, off, node}: {==}
    case P.RequireZero{} P.RowProfile{on, off, node}: {==}

def scan_agrees(+choices: +List<P.RowChoice>, +height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +profile: P.Profile) ->
  {Laws.scan_rows(choices, rebuild(List.length(&2, P.RowChoice, choices), height, suffix, modulus, cap, profile)) ==
    rebuild(0n, height, suffix, modulus, cap, Laws.scan_rows(choices, profile)) : P.Profile}:
  match choices:
    case []: {==}
    case Con{+choice, +more}:
      +rows = List.length(&2, P.RowChoice, more)
      +flag = U32.shln(1, rows)
      +next = P.descend(choice, flag, profile)
      %Equal.sym(P.Profile, P.descend(choice, flag, rebuild(1n+rows, height, suffix, modulus, cap, profile)),
        rebuild(rows, height, suffix, modulus, cap, next), descend_agrees(choice, rows, height, suffix, modulus, cap, profile)) :
        {Laws.scan_rows(more, _) == rebuild(0n, height, suffix, modulus, cap, Laws.scan_rows(more, next)) : P.Profile}
      scan_agrees(more, height, suffix, modulus, cap, next)

def power_ready(+height: Nat, +exponent: Nat, +extra: Nat, +modulus: Nat, +cap: Nat, +profile: P.Profile) ->
  {Laws.coefficient_result(exponent, rebuild(0n, height, Nat.add(exponent, extra), modulus, cap, profile)) ==
    Some{Laws.direct_power(height, exponent, modulus, cap, profile)} : Maybe<&2, +List<Nat>>}:
  P.RowProfile{on, off, node} = profile
  +length = P.buckets(cap, modulus)
  +term_list = P.column(height, modulus, cap, on, off)
  +unit = P.unit(length)
  +seed = P.prefix(length, 0n, modulus, unit)
  +got = P.power(exponent, length, modulus, term_list, seed)
  +want = Laws.direct_power(height, exponent, modulus, cap, P.RowProfile{on, off, node})
  Equal.trans(Maybe<&2, +List<Nat>>, List.get(&2, +List<Nat>, P.power_list(Nat.add(exponent, extra), length, modulus, term_list, seed), exponent),
    Some{got}, Some{want}, Laws.codec_factored_power_lookup(exponent, extra, length, modulus, term_list, seed),
    Equal.cong(+List<Nat>, Maybe<&2, +List<Nat>>, xs => Some{xs}, got, want,
      Convolution.codec_factored_cumulative_power(exponent, cap, modulus, unit, term_list)))

def path_power(+choices: +List<P.RowChoice>, +height: Nat, +exponent: Nat, +extra: Nat, +modulus: Nat, +cap: Nat, +profile: P.Profile) ->
  {Laws.coefficient_result(exponent, Laws.scan_rows(choices,
    rebuild(List.length(&2, P.RowChoice, choices), height, Nat.add(exponent, extra), modulus, cap, profile))) ==
    Some{Laws.direct_power(height, exponent, modulus, cap, Laws.scan_rows(choices, profile))} : Maybe<&2, +List<Nat>>}:
  +suffix = Nat.add(exponent, extra)
  +scanned = Laws.scan_rows(choices, profile)
  %Equal.sym(P.Profile,
    Laws.scan_rows(choices, rebuild(List.length(&2, P.RowChoice, choices), height, suffix, modulus, cap, profile)),
    rebuild(0n, height, suffix, modulus, cap, scanned), scan_agrees(choices, height, suffix, modulus, cap, profile)) :
    {Laws.coefficient_result(exponent, _) == Some{Laws.direct_power(height, exponent, modulus, cap, scanned)} : Maybe<&2, +List<Nat>>}
  power_ready(height, exponent, extra, modulus, cap, scanned)

def Laws.codec_factored_prepared_lookup(choices, extra_height, exponent, extra_columns, modulus, cap, size):
  +height = List.length(&2, P.RowChoice, choices)
  +suffix = Nat.add(exponent, extra_columns)
  +empty = {P.RowProfile{0, 0, P.MissingFactors{}} : P.Profile}
  +built = P.prepare_fits(True{}, Nat.add(extra_height, height), suffix, modulus, cap, size)
  %Equal.sym(P.RowFactors, P.root(height, built), P.row_factors(height, height, suffix, modulus, cap, 0, 0),
    Laws.codec_factored_height_lookup(height, extra_height, suffix, modulus, cap, size)) :
    {Laws.coefficient_result(exponent, Laws.scan_rows(choices, P.RowProfile{0, 0, _})) ==
      Some{Laws.direct_power(height, exponent, modulus, cap, Laws.scan_rows(choices, empty))} : Maybe<&2, +List<Nat>>}
  path_power(choices, height, exponent, extra_columns, modulus, cap, empty)

def missing_path(choices: +List<P.RowChoice>, +exponent: Nat, +on: U32, +off: U32) ->
  {Laws.coefficient_result(exponent, Laws.scan_rows(choices, P.RowProfile{on, off, P.MissingFactors{}})) ==
    None{} : Maybe<&2, +List<Nat>>}:
  match choices:
    case []: {==}
    case Con{P.UnconstrainedRow{}, more}: missing_path(more, exponent, on, off)
    case Con{P.RequireOne{}, +more}:
      missing_path(more, exponent, U32.or(on, U32.shln(1, List.length(&2, P.RowChoice, more))), off)
    case Con{P.RequireZero{}, +more}:
      missing_path(more, exponent, on, U32.or(off, U32.shln(1, List.length(&2, P.RowChoice, more))))

def fitted_path(fits: Bool, +choices: +List<P.RowChoice>, +extra_height: Nat, +exponent: Nat, +extra_columns: Nat,
  +modulus: Nat, +cap: Nat, +size: Nat) ->
  {Laws.coefficient_result(exponent, Laws.scan_rows(choices,
      P.start_profile(List.length(&2, P.RowChoice, choices),
        P.prepare_fits(fits, Nat.add(extra_height, List.length(&2, P.RowChoice, choices)),
          Nat.add(exponent, extra_columns), modulus, cap, size)))) ==
    Laws.prepared_answer(fits, List.length(&2, P.RowChoice, choices), exponent, modulus, cap,
      Laws.scan_rows(choices, P.RowProfile{0, 0, P.MissingFactors{}})) : Maybe<&2, +List<Nat>>}:
  match fits:
    case False{}: missing_path(choices, exponent, 0, 0)
    case True{}: Laws.codec_factored_prepared_lookup(choices, extra_height, exponent, extra_columns, modulus, cap, size)

def Laws.codec_factored_budgeted_lookup(choices, height, extra_height, exponent, extra_columns, modulus, cap, budget, length_ok):
  %length_ok : Laws.budgeted_claim(choices, _, extra_height, exponent, extra_columns, modulus, cap, budget)
  +size = P.required_coefficients(Nat.add(extra_height, List.length(&2, P.RowChoice, choices)),
    1n+Nat.add(exponent, extra_columns), modulus, cap)
  fitted_path(Nat.is_le(size, budget), choices, extra_height, exponent, extra_columns, modulus, cap, size)
