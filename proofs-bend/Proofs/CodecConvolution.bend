import Base
import ./Arithmetic.bend as N
import ./CodecQuery.bend as Q
import ./CodecWide.bend as W
import ./CodecPacked.bend as K
import ./CodecPackedLaws.bend as Packed
import ./CodecConvolutionLaws.bend as Laws
import ../Tetris/CodecFactors.bend as P

def impossible(-test: Bool, yes: {test == True{} : Bool}, no: {test == False{} : Bool}) -> Empty:
  N.false_true(Equal.trans(Bool, False{}, test, True{}, Equal.sym(Bool, test, False{}, no), yes))

def advancing_sub(+older: Nat, +used: Nat, fits: {Nat.is_le(used, older) == True{} : Bool}) ->
  {Nat.sub(1n+older, used) == 1n+Nat.sub(older, used) : Nat}:
  match older used:
    case 0n 0n: {==}
    case 1n+k 0n: {==}
    case 0n 1n+u: Empty.absurd({Nat.sub(1n, 1n+u) == 1n+Nat.sub(0n, 1n+u) : Nat}, N.false_true(fits))
    case 1n+k 1n+u: advancing_sub(k, u, fits)

def entering(+older: Nat, +used: Nat, before: {Nat.is_le(used, older) == False{} : Bool},
  after: {Nat.is_le(used, 1n+older) == True{} : Bool}) -> {Nat.sub(1n+older, used) == 0n : Nat}:
  match older used:
    case k 0n: Empty.absurd({Nat.sub(1n+k, 0n) == 0n : Nat}, impossible(Nat.is_le(0n, k), N.zero_le(k), before))
    case 0n 1n+u: {==}
    case 1n+k 1n+u: entering(k, u, before, after)

def append_claim(+remaining: Nat, older: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +weight: Nat) -> Type:
  {Nat.add(Nat.mul(weight, P.bucket(modulus, remaining, residue, table)),
      Nat.mul(weight, P.at_most(older, modulus, residue, table))) ==
    Nat.mul(weight, P.at_most(remaining, modulus, residue, table)) : Nat}

def append_bucket(+remaining: Nat, +older: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +weight: Nat,
  grows: {remaining == 1n+older : Nat}) -> append_claim(remaining, older, modulus, residue, table, weight):
  %Equal.sym(Nat, remaining, 1n+older, grows) : append_claim(_, older, modulus, residue, table, weight)
  +head = P.bucket(modulus, 1n+older, residue, table)
  +tail = P.at_most(older, modulus, residue, table)
  Equal.sym(Nat, Nat.mul(weight, Nat.add(head, tail)), Nat.add(Nat.mul(weight, head), Nat.mul(weight, tail)),
    W.mul_right_sum(weight, head, tail))

def first_claim(+remaining: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +weight: Nat) -> Type:
  {Nat.add(Nat.mul(weight, P.bucket(modulus, remaining, residue, table)), 0n) ==
    Nat.mul(weight, P.at_most(remaining, modulus, residue, table)) : Nat}

def first_bucket(+remaining: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +weight: Nat,
  at_zero: {remaining == 0n : Nat}) -> first_claim(remaining, modulus, residue, table, weight):
  %Equal.sym(Nat, remaining, 0n, at_zero) : first_claim(_, modulus, residue, table, weight)
  N.add_zero(Nat.mul(weight, P.bucket(modulus, 0n, residue, table)))

def monomial_step(+old_fit: Bool, +new_fit: Bool, +older: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>,
  +used: Nat, +row: Nat, +weight: Nat,
  before: {Nat.is_le(used, older) == old_fit : Bool}, after: {Nat.is_le(used, 1n+older) == new_fit : Bool},
  smaller: {Laws.sum_monomial(older, modulus, residue, table, P.Monomial{used, row, weight}) ==
    Laws.prefix_if(old_fit, modulus, older, residue, table, used, row, weight) : Nat}) ->
  {Nat.add(P.use_term(new_fit, modulus, 1n+older, residue, table, used, row, weight),
    Laws.sum_monomial(older, modulus, residue, table, P.Monomial{used, row, weight})) ==
    Laws.prefix_if(new_fit, modulus, 1n+older, residue, table, used, row, weight) : Nat}:
  match old_fit new_fit:
    case False{} False{}: smaller
    case False{} True{}:
      %Equal.sym(Nat, Laws.sum_monomial(older, modulus, residue, table, P.Monomial{used, row, weight}), 0n, smaller) :
        {Nat.add(P.use_term(True{}, modulus, 1n+older, residue, table, used, row, weight), _) ==
          Laws.prefix_if(True{}, modulus, 1n+older, residue, table, used, row, weight) : Nat}
      first_bucket(Nat.sub(1n+older, used), modulus, P.residue_needed(modulus, residue, row), table, weight,
        entering(older, used, before, after))
    case True{} True{}:
      +prior = Laws.prefix_if(True{}, modulus, older, residue, table, used, row, weight)
      %Equal.sym(Nat, Laws.sum_monomial(older, modulus, residue, table, P.Monomial{used, row, weight}), prior, smaller) :
        {Nat.add(P.use_term(True{}, modulus, 1n+older, residue, table, used, row, weight), _) ==
          Laws.prefix_if(True{}, modulus, 1n+older, residue, table, used, row, weight) : Nat}
      append_bucket(Nat.sub(1n+older, used), Nat.sub(older, used), modulus, P.residue_needed(modulus, residue, row), table, weight,
        advancing_sub(older, used, before))
    case True{} False{}:
      Empty.absurd({Laws.sum_monomial(older, modulus, residue, table, P.Monomial{used, row, weight}) == 0n : Nat},
        impossible(Nat.is_le(used, 1n+older), N.le_step(used, older, before), after))

def Laws.codec_factored_cumulative_monomial(holes, modulus, residue, table, term):
  match holes term:
    case 0n P.Monomial{0n, row, weight}: {==}
    case 0n P.Monomial{1n+u, row, weight}: {==}
    case 1n++k P.Monomial{+used, +row, +weight}:
      monomial_step(Nat.is_le(used, k), Nat.is_le(used, 1n+k), k, modulus, residue, table, used, row, weight,
        {==}, {==}, Laws.codec_factored_cumulative_monomial(k, modulus, residue, table, P.Monomial{used, row, weight}))

def empty_sum(holes: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>) ->
  {Laws.sum_convolution(holes, modulus, residue, table, []) == 0n : Nat}:
  match holes:
    case 0n: {==}
    case 1n+k: empty_sum(k, modulus, residue, table)

def split_sum(holes: Nat, +modulus: Nat, +residue: Nat, +table: +List<Nat>, +term: P.Term, +rest: +List<P.Term>) ->
  {Laws.sum_convolution(holes, modulus, residue, table, Con{term, rest}) ==
    Nat.add(Laws.sum_monomial(holes, modulus, residue, table, term), Laws.sum_convolution(holes, modulus, residue, table, rest)) : Nat}:
  match holes:
    case 0n: {==}
    case 1n++k:
      +here = P.convolution_term(modulus, 1n+k, residue, table, term)
      +others = P.convolution(modulus, 1n+k, residue, table, rest)
      +below = Laws.sum_monomial(k, modulus, residue, table, term)
      +remainder = Laws.sum_convolution(k, modulus, residue, table, rest)
      %Equal.sym(Nat, Laws.sum_convolution(k, modulus, residue, table, Con{term, rest}), Nat.add(below, remainder),
        split_sum(k, modulus, residue, table, term, rest)) :
        {Nat.add(Nat.add(here, others), _) == Nat.add(Nat.add(here, below), Nat.add(others, remainder)) : Nat}
      N.regroup(here, others, below, remainder)

def Laws.codec_factored_cumulative_convolution(holes, modulus, residue, table, terms):
  match terms:
    case []: empty_sum(holes, modulus, residue, table)
    case Con{+term, +rest}:
      +first = Laws.sum_monomial(holes, modulus, residue, table, term)
      +remaining = Laws.sum_convolution(holes, modulus, residue, table, rest)
      +head = Laws.prefix_monomial(modulus, holes, residue, table, term)
      +tail = Laws.cumulative(modulus, holes, residue, table, rest)
      Equal.trans(Nat, Laws.sum_convolution(holes, modulus, residue, table, Con{term, rest}),
        Nat.add(first, remaining), Nat.add(head, tail), split_sum(holes, modulus, residue, table, term, rest),
        Q.sum_exact(first, remaining, head, tail,
          Laws.codec_factored_cumulative_monomial(holes, modulus, residue, table, term),
          Laws.codec_factored_cumulative_convolution(holes, modulus, residue, table, rest)))

def tabulate_at(~D: Data, ~value: Nat -> (Nat & Nat) -> D -> Nat,
  +offset: Nat, +extra: Nat, +start: Nat, +modulus: Nat, +context: D) ->
  {List.get(&2, Nat, P.tabulate(~D, ~value, Nat.add(1n+offset, extra), start, modulus, context), offset) ==
    Some{value(modulus, Nat.divmod(Nat.add(offset, start), modulus), context)} : Maybe<&2, Nat>}:
  match offset:
    case 0n: {==}
    case 1n+k:
      %N.add_succ(k, start) :
        {List.get(&2, Nat, P.tabulate(~D, ~value, Nat.add(1n+k, extra), 1n+start, modulus, context), k) ==
          Some{value(modulus, Nat.divmod(_, modulus), context)} : Maybe<&2, Nat>}
      tabulate_at(~D, ~value, k, extra, 1n+start, modulus, context)

def bucket_fits(+quota: Nat, +maximum: Nat, +holes: Nat, +residue: Nat, holes_ok: {Nat.is_le(holes, maximum) == True{} : Bool},
  row_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {Nat.is_le(1n+P.bucket_index(1n+quota, holes, residue), P.buckets(maximum, 1n+quota)) == True{} : Bool}:
  +base = {1n+quota : Nat}
  +lo = Nat.mul(holes, base)
  +hi = Nat.mul(maximum, base)
  %N.add_comm(hi, base) : {Nat.is_le(1n+Nat.add(lo, residue), _) == True{} : Bool}
  N.le_left(Nat.add(lo, 1n+residue), 1n+Nat.add(lo, residue), Nat.add(hi, base), N.add_succ(lo, residue),
    N.le_trans(Nat.add(lo, 1n+residue), Nat.add(lo, base), Nat.add(hi, base),
      K.add_left(lo, 1n+residue, base, row_ok), K.add_right(lo, hi, base, K.mul_right(holes, maximum, base, holes_ok))))

def gap(+offset: Nat, +size: Nat, fits: {Nat.is_le(1n+offset, size) == True{} : Bool}) ->
  {Nat.add(1n+offset, Nat.sub(size, 1n+offset)) == size : Nat}:
  +extra = Nat.sub(size, 1n+offset)
  Equal.trans(Nat, Nat.add(1n+offset, extra), Nat.add(extra, 1n+offset), size,
    N.add_comm(1n+offset, extra), W.sub_restore(size, 1n+offset, fits))

def unpack_bucket(+quota: Nat, +holes: Nat, +residue: Nat, fits: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {Nat.divmod(Nat.add(P.bucket_index(1n+quota, holes, residue), 0n), 1n+quota) == (holes, residue) : Nat & Nat}:
  +base = {1n+quota : Nat}
  +offset = P.bucket_index(base, holes, residue)
  Equal.trans(Nat & Nat, Nat.divmod(Nat.add(offset, 0n), base), Nat.divmod(offset, base), (holes, residue),
    Equal.cong(Nat, Nat & Nat, i => Nat.divmod(i, base), Nat.add(offset, 0n), offset, N.add_zero(offset)),
    Packed.codec_packed_links_exact(quota, residue, holes, fits))

def tabulate_bucket(~D: Data, ~value: Nat -> (Nat & Nat) -> D -> Nat,
  +quota: Nat, +maximum: Nat, +holes: Nat, +residue: Nat, +context: D,
  holes_ok: {Nat.is_le(holes, maximum) == True{} : Bool}, +row_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {P.bucket(1n+quota, holes, residue, P.tabulate(~D, ~value, P.buckets(maximum, 1n+quota), 0n, 1n+quota, context)) ==
    value(1n+quota, (holes, residue), context) : Nat}:
  +base = {1n+quota : Nat}
  +offset = P.bucket_index(base, holes, residue)
  +size = P.buckets(maximum, base)
  +extra = Nat.sub(size, 1n+offset)
  %gap(offset, size, bucket_fits(quota, maximum, holes, residue, holes_ok, row_ok)) :
    {P.bucket(base, holes, residue, P.tabulate(~D, ~value, _, 0n, base, context)) ==
      value(base, (holes, residue), context) : Nat}
  %Equal.sym(Maybe<&2, Nat>, List.get(&2, Nat, P.tabulate(~D, ~value, Nat.add(1n+offset, extra), 0n, base, context), offset),
    Some{value(base, Nat.divmod(Nat.add(offset, 0n), base), context)}, tabulate_at(~D, ~value, offset, extra, 0n, base, context)) :
    {P.coefficient(_) == value(base, (holes, residue), context) : Nat}
  Equal.cong(Nat & Nat, Nat, bucket => value(base, bucket, context), Nat.divmod(Nat.add(offset, 0n), base),
    (holes, residue), unpack_bucket(quota, holes, residue, row_ok))

def prefix_column(+fits: Bool, +quota: Nat, +table_cap: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>,
  +used: Nat, +row: Nat, +weight: Nat, in_range: {Nat.is_le(holes, table_cap) == True{} : Bool}) ->
  {P.use_term(fits, 1n+quota, holes, residue, P.prefix(P.buckets(table_cap, 1n+quota), 0n, 1n+quota, table), used, row, weight) ==
    Laws.prefix_if(fits, 1n+quota, holes, residue, table, used, row, weight) : Nat}:
  match fits:
    case False{}: {==}
    case True{}:
      +base = {1n+quota : Nat}
      +spent = Nat.sub(holes, used)
      +before_wrap = Nat.sub(Nat.add(residue, base), row)
      +needed = P.residue_needed(base, residue, row)
      +prefix = P.prefix(P.buckets(table_cap, base), 0n, base, table)
      Equal.cong(Nat, Nat, value => Nat.mul(weight, value),
        P.bucket(base, spent, needed, prefix), P.at_most(spent, base, needed, table),
        tabulate_bucket(~(+List<Nat>), ~P.prefix_coefficient, quota, table_cap, spent, needed, table,
          N.le_trans(spent, holes, table_cap, N.sub_le(holes, used), in_range),
          W.low_bound(before_wrap, quota, 0n, 0n, quota, N.add_zero(quota))))

def prefix_dot(+quota: Nat, +table_cap: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>, +terms: +List<P.Term>,
  +in_range: {Nat.is_le(holes, table_cap) == True{} : Bool}) ->
  {P.convolution(1n+quota, holes, residue, P.prefix(P.buckets(table_cap, 1n+quota), 0n, 1n+quota, table), terms) ==
    Laws.cumulative(1n+quota, holes, residue, table, terms) : Nat}:
  match terms:
    case []: {==}
    case Con{P.Monomial{+used, +row, +weight}, +rest}:
      +base = {1n+quota : Nat}
      +term = {P.Monomial{used, row, weight} : P.Term}
      +prefix = P.prefix(P.buckets(table_cap, base), 0n, base, table)
      Q.sum_exact(P.convolution_term(base, holes, residue, prefix, term),
        P.convolution(base, holes, residue, prefix, rest),
        Laws.prefix_monomial(base, holes, residue, table, term), Laws.cumulative(base, holes, residue, table, rest),
        prefix_column(Nat.is_le(used, holes), quota, table_cap, holes, residue, table, used, row, weight, in_range),
        prefix_dot(quota, table_cap, holes, residue, table, rest, in_range))

def Laws.codec_factored_materialized_convolution(quota, table_cap, holes, residue, table, terms, in_range):
  +base = {1n+quota : Nat}
  +summed = Laws.sum_convolution(holes, base, residue, table, terms)
  +cumulative = Laws.cumulative(base, holes, residue, table, terms)
  Equal.trans(Nat, P.convolution(base, holes, residue, P.prefix(P.buckets(table_cap, base), 0n, base, table), terms),
    cumulative, summed, prefix_dot(quota, table_cap, holes, residue, table, terms, in_range),
    Equal.sym(Nat, summed, cumulative, Laws.codec_factored_cumulative_convolution(holes, base, residue, table, terms)))

def exact_bucket(+quota: Nat, +table_cap: Nat, +holes: Nat, +residue: Nat, +table: +List<Nat>, +terms: +List<P.Term>,
  in_range: {Nat.is_le(holes, table_cap) == True{} : Bool}, residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {P.bucket(1n+quota, holes, residue, P.advance(P.buckets(table_cap, 1n+quota), 1n+quota, terms, table)) ==
    P.convolution(1n+quota, holes, residue, table, terms) : Nat}:
  tabulate_bucket(~P.ProductInputs, ~P.convolve_bucket, quota, table_cap, holes, residue,
    P.CoefficientProduct{table, terms}, in_range, residue_ok)

def exact_sum(+holes: Nat, +quota: Nat, +table_cap: Nat, +residue: Nat, +table: +List<Nat>, +terms: +List<P.Term>,
  +in_range: {Nat.is_le(holes, table_cap) == True{} : Bool}, +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {P.at_most(holes, 1n+quota, residue, P.advance(P.buckets(table_cap, 1n+quota), 1n+quota, terms, table)) ==
    Laws.sum_convolution(holes, 1n+quota, residue, table, terms) : Nat}:
  match holes:
    case 0n: exact_bucket(quota, table_cap, 0n, residue, table, terms, in_range, residue_ok)
    case 1n++k:
      +base = {1n+quota : Nat}
      +product = P.advance(P.buckets(table_cap, base), base, terms, table)
      Q.sum_exact(P.bucket(base, 1n+k, residue, product), P.at_most(k, base, residue, product),
        P.convolution(base, 1n+k, residue, table, terms), Laws.sum_convolution(k, base, residue, table, terms),
        exact_bucket(quota, table_cap, 1n+k, residue, table, terms, in_range, residue_ok),
        exact_sum(k, quota, table_cap, residue, table, terms,
          N.le_trans(k, 1n+k, table_cap, N.le_step(k, k, N.le_refl(k)), in_range), residue_ok))

def Laws.codec_factored_cumulative_product(quota, table_cap, holes, residue, table, terms, in_range, residue_ok):
  +base = {1n+quota : Nat}
  +length = P.buckets(table_cap, base)
  +summed = Laws.sum_convolution(holes, base, residue, table, terms)
  +cut = P.convolution(base, holes, residue, P.prefix(length, 0n, base, table), terms)
  Equal.trans(Nat, P.at_most(holes, base, residue, P.advance(length, base, terms, table)), summed, cut,
    exact_sum(holes, quota, table_cap, residue, table, terms, in_range, residue_ok),
    Equal.sym(Nat, cut, summed, Laws.codec_factored_materialized_convolution(quota, table_cap, holes, residue, table, terms, in_range)))
