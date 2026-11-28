import Base
import ./Arithmetic.bend as N
import ./CodecQuery.bend as Q
import ./CodecPacked.bend as K
import ./CodecWide.bend as W
import ./CodecConvolution.bend as Conv
import ./CodecConvolutionLaws.bend as Cumulative
import ./CodecFactorOrder.bend as Order
import ./CodecFactorOrderLaws.bend as FactorOrder
import ./CodecFactored.bend as Factored
import ./CodecFactoredLaws.bend as Rows
import ./CodecCapLaws.bend as Laws
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecFactored.bend as F

def left_stays(+used: Nat, +room: Nat) -> {Nat.is_le(used, Nat.add(used, room)) == True{} : Bool}:
  match used:
    case 0n: N.zero_le(room)
    case 1n+k: left_stays(k, room)

def outside(test: Bool, +holes: Nat, +cap: Nat, seen: {Nat.is_le(holes, cap) == test : Bool},
  higher: {Nat.is_le(1n+cap, holes) == True{} : Bool}) -> {Nat.is_le(holes, cap) == False{} : Bool}:
  match test:
    case False{}: seen
    case True{}:
      Empty.absurd({Nat.is_le(holes, cap) == False{} : Bool},
        Conv.impossible(Nat.is_le(1n+cap, cap), N.le_trans(1n+cap, holes, cap, higher, seen), Conv.no_successor_le(cap)))

def misses_next(+holes: Nat, +cap: Nat, misses: {Nat.is_le(holes, cap) == False{} : Bool}) ->
  {Nat.is_le(1n+holes, cap) == False{} : Bool}:
  outside(Nat.is_le(1n+holes, cap), 1n+holes, cap, {==}, N.le_step(1n+cap, holes, Conv.above_cap(holes, cap, misses)))

def past_boundary(+holes: Nat) -> {Nat.is_le(1n+holes, Nat.add(holes, 0n)) == False{} : Bool}:
  %Equal.sym(Nat, Nat.add(holes, 0n), holes, N.add_zero(holes)) :
    {Nat.is_le(1n+holes, _) == False{} : Bool}
  Conv.no_successor_le(holes)

def trim_head(+kept: Bool, +cap: Nat, +holes: Nat, +row: Nat, +weight: Nat, +prior: +List<P.Term>,
  seen: {Nat.is_le(holes, cap) == kept : Bool}) ->
  {Laws.within_cap(cap, Con{P.Monomial{holes, row, weight}, prior}) ==
    Laws.keep_term(kept, P.Monomial{holes, row, weight}, Laws.within_cap(cap, prior)) : +List<P.Term>}:
  Equal.cong(Bool, +List<P.Term>, fits => Laws.keep_term(fits, P.Monomial{holes, row, weight}, Laws.within_cap(cap, prior)),
    Nat.is_le(holes, cap), kept, seen)

def binomial_skipped(left: Nat, +cutoff: Nat, +free: Nat, +height: Nat, +modulus: Nat, +extra: Nat, +holes: Nat, +choose: Nat,
  +prior: +List<P.Term>, +misses: {Nat.is_le(holes, cutoff) == False{} : Bool}) ->
  {Laws.within_cap(cutoff, P.binomial_terms(left, free, height, modulus, extra, holes, choose, prior)) ==
    Laws.within_cap(cutoff, prior) : +List<P.Term>}:
  match left:
    case 0n: trim_head(False{}, cutoff, holes, Nat.mod(Nat.sub(height, holes), modulus), choose, prior, misses)
    case 1n++k:
      +row = Nat.mod(Nat.sub(height, holes), modulus)
      +next : +List<P.Term> = Con{P.Monomial{holes, row, choose}, prior}
      +weight = Nat.div(Nat.mul(choose, Nat.sub(free, extra)), 1n+extra)
      Equal.trans(+List<P.Term>, Laws.within_cap(cutoff, P.binomial_terms(k, free, height, modulus, 1n+extra, 1n+holes, weight, next)),
        Laws.within_cap(cutoff, next), Laws.within_cap(cutoff, prior),
        binomial_skipped(k, cutoff, free, height, modulus, 1n+extra, 1n+holes, weight, next, misses_next(holes, cutoff, misses)),
        trim_head(False{}, cutoff, holes, row, choose, prior, misses))

def binomial_claim(+cutoff: Nat, left: Nat, visible: Nat, +free: Nat, +height: Nat, +modulus: Nat, +extra: Nat, +holes: Nat,
  +choose: Nat, +prior: +List<P.Term>) -> Type:
  {Laws.within_cap(cutoff, P.binomial_terms(left, free, height, modulus, extra, holes, choose, prior)) ==
    P.binomial_terms(visible, free, height, modulus, extra, holes, choose, Laws.within_cap(cutoff, prior)) : +List<P.Term>}

def binomial_visible(+left: Nat, +room: Nat, +free: Nat, +height: Nat, +modulus: Nat, +extra: Nat, +holes: Nat,
  +choose: Nat, +prior: +List<P.Term>) ->
  binomial_claim(Nat.add(holes, room), left, Nat.min(left, room), free, height, modulus, extra, holes, choose, prior):
  match left room:
    case 0n _:
      trim_head(True{}, Nat.add(holes, room), holes, Nat.mod(Nat.sub(height, holes), modulus), choose, prior, left_stays(holes, room))
    case 1n++k 0n:
      +limit = Nat.add(holes, 0n)
      +row = Nat.mod(Nat.sub(height, holes), modulus)
      +term = {P.Monomial{holes, row, choose} : P.Term}
      +next : +List<P.Term> = Con{term, prior}
      +weight = Nat.div(Nat.mul(choose, Nat.sub(free, extra)), 1n+extra)
      Equal.trans(+List<P.Term>, Laws.within_cap(limit, P.binomial_terms(k, free, height, modulus, 1n+extra, 1n+holes, weight, next)),
        Laws.within_cap(limit, next), Con{term, Laws.within_cap(limit, prior)},
        binomial_skipped(k, limit, free, height, modulus, 1n+extra, 1n+holes, weight, next, past_boundary(holes)),
        trim_head(True{}, limit, holes, row, choose, prior, left_stays(holes, 0n)))
    case 1n++k 1n++r:
      +limit = Nat.add(holes, 1n+r)
      +row = Nat.mod(Nat.sub(height, holes), modulus)
      +term = {P.Monomial{holes, row, choose} : P.Term}
      +next : +List<P.Term> = Con{term, prior}
      +weight = Nat.div(Nat.mul(choose, Nat.sub(free, extra)), 1n+extra)
      %trim_head(True{}, limit, holes, row, choose, prior, left_stays(holes, 1n+r)) :
        {Laws.within_cap(limit, P.binomial_terms(k, free, height, modulus, 1n+extra, 1n+holes, weight, next)) ==
          P.binomial_terms(Nat.min(k, r), free, height, modulus, 1n+extra, 1n+holes, weight, _) : +List<P.Term>}
      %Equal.sym(Nat, limit, Nat.add(1n+holes, r), N.add_succ(holes, r)) :
        binomial_claim(_, k, Nat.min(k, r), free, height, modulus, 1n+extra, 1n+holes, weight, next)
      binomial_visible(k, r, free, height, modulus, 1n+extra, 1n+holes, weight, next)

def sub_monotone(+used: Nat, +small: Nat, +large: Nat, below: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(small, used), Nat.sub(large, used)) == True{} : Bool}:
  match used small large:
    case 0n 0n _: N.zero_le(Nat.sub(large, 0n))
    case 0n 1n+s 0n: Empty.absurd({Nat.is_le(1n+s, 0n) == True{} : Bool}, N.false_true(below))
    case 0n 1n+s 1n+b: below
    case 1n+k 0n _: N.zero_le(Nat.sub(large, 1n+k))
    case 1n+k 1n+s 0n: Empty.absurd({Nat.is_le(Nat.sub(s, k), 0n) == True{} : Bool}, N.false_true(below))
    case 1n+k 1n+s 1n+b: sub_monotone(k, s, b, below)

def min_clip(+free: Nat, +large: Nat, +small: Nat, below: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Nat.min(Nat.min(free, large), small) == Nat.min(free, small) : Nat}:
  match free large small:
    case 0n _ _: {==}
    case 1n+f 0n 0n: {==}
    case 1n+f 0n 1n+s: Empty.absurd({0n == 1n+Nat.min(f, s) : Nat}, N.false_true(below))
    case 1n+f 1n+b 0n: {==}
    case 1n+f 1n+b 1n+s:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.min(Nat.min(f, b), s), Nat.min(f, s), min_clip(f, b, s, below))

def visible_cap(+free: Nat, +height: Nat, +modulus: Nat, +holes: Nat, +small: Nat, +large: Nat, +prior: +List<P.Term>,
  fits: {Nat.is_le(holes, small) == True{} : Bool}, below: {Nat.is_le(small, large) == True{} : Bool}) ->
  binomial_claim(small, Nat.min(free, Nat.sub(large, holes)), Nat.min(free, Nat.sub(small, holes)),
    free, height, modulus, 0n, holes, 1n, prior):
  +room = Nat.sub(small, holes)
  +left = Nat.min(free, Nat.sub(large, holes))
  %Equal.trans(Nat, Nat.add(holes, room), Nat.add(room, holes), small, N.add_comm(holes, room), W.sub_restore(small, holes, fits)) :
    binomial_claim(_, left, Nat.min(free, room), free, height, modulus, 0n, holes, 1n, prior)
  %min_clip(free, Nat.sub(large, holes), room, sub_monotone(holes, small, large, below)) :
    binomial_claim(Nat.add(holes, room), left, _, free, height, modulus, 0n, holes, 1n, prior)
  binomial_visible(left, room, free, height, modulus, 0n, holes, 1n, prior)

def trim_occupied(+small_ok: Bool, +large_ok: Bool, +free: Nat, +holes: Nat, +small: Nat, +large: Nat, +height: Nat, +modulus: Nat,
  +prior: +List<P.Term>, s_ok: {Nat.is_le(holes, small) == small_ok : Bool}, l_ok: {Nat.is_le(holes, large) == large_ok : Bool},
  below: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Laws.within_cap(small, P.include_height(large_ok, free, holes, large, height, modulus, prior)) ==
    P.include_height(small_ok, free, holes, small, height, modulus, Laws.within_cap(small, prior)) : +List<P.Term>}:
  match small_ok large_ok:
    case False{} False{}: {==}
    case False{} True{}: binomial_skipped(Nat.min(free, Nat.sub(large, holes)), small, free, height, modulus, 0n, holes, 1n, prior, s_ok)
    case True{} True{}: visible_cap(free, height, modulus, holes, small, large, prior, s_ok, below)
    case True{} False{}:
      Empty.absurd({Laws.within_cap(small, prior) == P.write_terms(free, holes, small, height, modulus, Laws.within_cap(small, prior)) : +List<P.Term>},
        Conv.impossible(Nat.is_le(holes, large), N.le_trans(holes, small, large, s_ok, below), l_ok))

def trim_allowed(allowed: Bool, +bottom: Nat, +modulus: Nat, +small: Nat, +large: Nat, required: U32, +forbidden: U32,
  +prior: +List<P.Term>, below: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Laws.within_cap(small, P.occupied_height(allowed, bottom, modulus, large, required, forbidden, prior)) ==
    P.occupied_height(allowed, bottom, modulus, small, required, forbidden, Laws.within_cap(small, prior)) : +List<P.Term>}:
  match allowed:
    case False{}: {==}
    case True{}:
      +lower = P.window(bottom)
      +holes = U32.popcount(U32.and(lower, forbidden))
      free = U32.popcount(U32.and(lower, U32.not(U32.or(required, forbidden))))
      trim_occupied(Nat.is_le(holes, small), Nat.is_le(holes, large), free, holes, small, large, 1n+bottom, modulus, prior, {==}, {==}, below)

def empty_column(allowed: Bool, +small: Nat, +prior: +List<P.Term>) ->
  {Laws.within_cap(small, P.include_zero(allowed, prior)) == P.include_zero(allowed, Laws.within_cap(small, prior)) : +List<P.Term>}:
  match allowed:
    case False{}: {==}
    case True{}: trim_head(True{}, small, 0n, 0n, 1n, prior, N.zero_le(small))

def trim_height(height: Nat, +modulus: Nat, +small: Nat, +large: Nat, +on: U32, +off: U32, +prior: +List<P.Term>,
  below: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Laws.within_cap(small, P.at_height(height, modulus, large, on, off, prior)) ==
    P.at_height(height, modulus, small, on, off, Laws.within_cap(small, prior)) : +List<P.Term>}:
  match height:
    case 0n: empty_column(U32.is_zero(on), small, prior)
    case 1n++k:
      top = U32.shln(1, k)
      trim_allowed(Bool.and(U32.is_zero(U32.shrn(on, 1n+k)), U32.is_zero(U32.and(top, off))), k, modulus, small, large, on, off, prior, below)

def Laws.codec_factored_column_trim(height, modulus, small, large, on, off, within):
  match height:
    case 0n: trim_height(0n, modulus, small, large, on, off, [], within)
    case 1n++k:
      +big = P.column(k, modulus, large, on, off)
      %Laws.codec_factored_column_trim(k, modulus, small, large, on, off, within) :
        {Laws.within_cap(small, P.at_height(1n+k, modulus, large, on, off, big)) ==
          P.at_height(1n+k, modulus, small, on, off, _) : +List<P.Term>}
      trim_height(1n+k, modulus, small, large, on, off, big, within)

def get_taken(+size: Nat, +index: Nat, +table: +List<Nat>, within: {Nat.is_le(1n+index, size) == True{} : Bool}) ->
  {List.get(&2, Nat, List.take(&2, Nat, table, size), index) == List.get(&2, Nat, table, index) : Maybe<&2, Nat>}:
  match size index table:
    case 0n i xs:
      Empty.absurd({List.get(&2, Nat, List.take(&2, Nat, xs, 0n), i) == List.get(&2, Nat, xs, i) : Maybe<&2, Nat>}, N.false_true(within))
    case 1n+k _ Nil{}: {==}
    case 1n+k 0n Con{first, rest}: {==}
    case 1n+k 1n+i Con{first, rest}: get_taken(k, i, rest, within)

def get_agrees(+index: Nat, +size: Nat, +left: +List<Nat>, +right: +List<Nat>,
  +within: {Nat.is_le(1n+index, size) == True{} : Bool},
  same: {List.take(&2, Nat, left, size) == List.take(&2, Nat, right, size) : +List<Nat>}) ->
  {List.get(&2, Nat, left, index) == List.get(&2, Nat, right, index) : Maybe<&2, Nat>}:
  +l = List.get(&2, Nat, List.take(&2, Nat, left, size), index)
  +r = List.get(&2, Nat, List.take(&2, Nat, right, size), index)
  Equal.trans(Maybe<&2, Nat>, List.get(&2, Nat, left, index), l, List.get(&2, Nat, right, index),
    Equal.sym(Maybe<&2, Nat>, l, List.get(&2, Nat, left, index), get_taken(size, index, left, within)),
    Equal.trans(Maybe<&2, Nat>, l, r, List.get(&2, Nat, right, index),
      Equal.cong(+List<Nat>, Maybe<&2, Nat>, xs => List.get(&2, Nat, xs, index), List.take(&2, Nat, left, size),
        List.take(&2, Nat, right, size), same),
      get_taken(size, index, right, within)))

def term_local(+fits: Bool, +quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat, +large: +List<Nat>, +small: +List<Nat>,
  +used: Nat, +row: Nat, +weight: Nat, within: {Nat.is_le(holes, cap) == True{} : Bool},
  same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>}) ->
  {P.use_term(fits, 1n+quota, holes, residue, large, used, row, weight) ==
    P.use_term(fits, 1n+quota, holes, residue, small, used, row, weight) : Nat}:
  match fits:
    case False{}: {==}
    case True{}:
      +m = {1n+quota : Nat}
      +remaining = Nat.sub(holes, used)
      +debit = Nat.sub(Nat.add(residue, m), row)
      +shifted = P.residue_needed(m, residue, row)
      +index = P.bucket_index(m, remaining, shifted)
      Equal.cong(Maybe<&2, Nat>, Nat, coeff => Nat.mul(weight, P.coefficient(coeff)),
        List.get(&2, Nat, large, index), List.get(&2, Nat, small, index),
        get_agrees(index, P.buckets(cap, m), large, small,
          Conv.bucket_fits(quota, cap, remaining, shifted,
            N.le_trans(remaining, holes, cap, N.sub_le(holes, used), within),
            W.low_bound(debit, quota, 0n, 0n, quota, N.add_zero(quota))), same))

def filtered_dot(keep: Bool, +quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat, +large: +List<Nat>, +small: +List<Nat>,
  +used: Nat, +row: Nat, +weight: Nat, +rest: +List<P.Term>, +within: {Nat.is_le(holes, cap) == True{} : Bool},
  same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>},
  seen: {Nat.is_le(used, cap) == keep : Bool},
  tail: {P.convolution(1n+quota, holes, residue, large, rest) == P.convolution(1n+quota, holes, residue, small, Laws.within_cap(cap, rest)) : Nat}) ->
  {P.convolution(1n+quota, holes, residue, large, Con{P.Monomial{used, row, weight}, rest}) ==
    P.convolution(1n+quota, holes, residue, small, Laws.keep_term(keep, P.Monomial{used, row, weight}, Laws.within_cap(cap, rest))) : Nat}:
  match keep:
    case False{}:
      +base = {1n+quota : Nat}
      +test = Nat.is_le(used, holes)
      %Equal.sym(Bool, test, False{},
        outside(test, used, holes, {==}, N.le_trans(1n+holes, 1n+cap, used, within, Conv.above_cap(used, cap, seen)))) :
        {Nat.add(P.use_term(_, base, holes, residue, large, used, row, weight), P.convolution(base, holes, residue, large, rest)) ==
          P.convolution(base, holes, residue, small, Laws.within_cap(cap, rest)) : Nat}
      tail
    case True{}:
      +base = {1n+quota : Nat}
      +term = {P.Monomial{used, row, weight} : P.Term}
      Q.sum_exact(P.convolution_term(base, holes, residue, large, term), P.convolution(base, holes, residue, large, rest),
        P.convolution_term(base, holes, residue, small, term), P.convolution(base, holes, residue, small, Laws.within_cap(cap, rest)),
        term_local(Nat.is_le(used, holes), quota, cap, holes, residue, large, small, used, row, weight, within, same), tail)

def trim_dot(terms: +List<P.Term>, +quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat, +large: +List<Nat>, +small: +List<Nat>,
  +within: {Nat.is_le(holes, cap) == True{} : Bool},
  +same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>}) ->
  {P.convolution(1n+quota, holes, residue, large, terms) ==
    P.convolution(1n+quota, holes, residue, small, Laws.within_cap(cap, terms)) : Nat}:
  match terms:
    case []: {==}
    case Con{P.Monomial{+used, row, weight}, +rest}:
      filtered_dot(Nat.is_le(used, cap), quota, cap, holes, residue, large, small, used, row, weight, rest, within, same, {==},
        trim_dot(rest, quota, cap, holes, residue, large, small, within, same))

def take_tabulate(~D: Data, ~value: Nat -> (Nat & Nat) -> D -> Nat, +count: Nat, +length: Nat, +start: Nat, +modulus: Nat, +context: D,
  within: {Nat.is_le(count, length) == True{} : Bool}) ->
  {List.take(&2, Nat, P.tabulate(~D, ~value, length, start, modulus, context), count) ==
    P.tabulate(~D, ~value, count, start, modulus, context) : +List<Nat>}:
  match count length:
    case 0n 0n: {==}
    case 0n 1n+n: {==}
    case 1n+k 0n:
      Empty.absurd({[] == P.tabulate(~D, ~value, 1n+k, start, modulus, context) : +List<Nat>}, N.false_true(within))
    case 1n+k 1n+n:
      +head = value(modulus, Nat.divmod(start, modulus), context)
      Equal.cong(+List<Nat>, +List<Nat>, xs => Con{head, xs},
        List.take(&2, Nat, P.tabulate(~D, ~value, n, 1n+start, modulus, context), k),
        P.tabulate(~D, ~value, k, 1n+start, modulus, context),
        take_tabulate(~D, ~value, k, n, 1n+start, modulus, context, within))

def trim_cell(+quota: Nat, +cap: Nat, +index: Nat, +terms: +List<P.Term>, +large: +List<Nat>, +small: +List<Nat>, bucket: Nat & Nat,
  within: {Nat.is_le(1n+index, P.buckets(cap, 1n+quota)) == True{} : Bool},
  packed: {W.collapse(1n+quota, bucket) == index : Nat},
  same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>}) ->
  {P.convolve_bucket(1n+quota, bucket, P.CoefficientProduct{large, terms}) ==
    P.convolve_bucket(1n+quota, bucket, P.CoefficientProduct{small, Laws.within_cap(cap, terms)}) : Nat}:
  (+holes, +residue) = bucket
  trim_dot(terms, quota, cap, holes, residue, large, small,
    Conv.quotient_bound(Nat.is_le(holes, cap), 1n+quota, cap, holes, residue, index, {==}, within, packed), same)

def trim_table(+size: Nat, +start: Nat, +quota: Nat, +cap: Nat, +terms: +List<P.Term>, +large: +List<Nat>, +small: +List<Nat>,
  +within: {Nat.is_le(Nat.add(size, start), P.buckets(cap, 1n+quota)) == True{} : Bool},
  +same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>}) ->
  {P.product_table(size, start, 1n+quota, large, terms) ==
    P.product_table(size, start, 1n+quota, small, Laws.within_cap(cap, terms)) : +List<Nat>}:
  match size:
    case 0n: {==}
    case 1n++k:
      +base = {1n+quota : Nat}
      +length = P.buckets(cap, base)
      +filtered = Laws.within_cap(cap, terms)
      head_ok = N.le_trans(1n+start, Nat.add(1n+k, start), length, W.le_right_term(k, start), within)
      tail_ok = N.le_left(Nat.add(1n+k, start), Nat.add(k, 1n+start), length,
        Equal.sym(Nat, Nat.add(k, 1n+start), 1n+Nat.add(k, start), N.add_succ(k, start)), within)
      Conv.cons_exact(P.convolve_bucket(base, Nat.divmod(start, base), P.CoefficientProduct{large, terms}),
        P.convolve_bucket(base, Nat.divmod(start, base), P.CoefficientProduct{small, filtered}),
        P.product_table(k, 1n+start, base, large, terms), P.product_table(k, 1n+start, base, small, filtered),
        trim_cell(quota, cap, start, terms, large, small, Nat.divmod(start, base), head_ok, W.division_exact(quota, start), same),
        trim_table(k, 1n+start, quota, cap, terms, large, small, tail_ok, same))

def Laws.codec_factored_advance_trim(quota, small, large, terms, input_small, input_large, within, same_input):
  +base = {1n+quota : Nat}
  +short = P.buckets(small, base)
  +long = P.buckets(large, base)
  +before = P.advance(long, base, terms, input_large)
  +clipped = P.advance(short, base, terms, input_large)
  Equal.trans(+List<Nat>, List.take(&2, Nat, before, short), clipped,
    P.advance(short, base, Laws.within_cap(small, terms), input_small),
    take_tabulate(~P.ProductInputs, ~P.convolve_bucket, short, long, 0n, base, P.CoefficientProduct{input_large, terms},
      K.mul_right(1n+small, 1n+large, base, within)),
    trim_table(short, 0n, quota, small, terms, input_large, input_small,
      N.le_left(short, Nat.add(short, 0n), short,
        Equal.sym(Nat, Nat.add(short, 0n), short, N.add_zero(short)), N.le_refl(short)), same_input))

def Laws.codec_factored_power_trim(exponent, quota, small, large, terms, input_small, input_large, within, same_input):
  match exponent:
    case 0n: same_input
    case 1n+k:
      +base = {1n+quota : Nat}
      +short = P.buckets(small, base)
      +long = P.buckets(large, base)
      +filtered = Laws.within_cap(small, terms)
      +first = P.advance(long, base, terms, input_large)
      +second = P.advance(short, base, filtered, input_small)
      agrees = Equal.trans(+List<Nat>, Laws.coefficients_through(quota, small, first), second,
        Laws.coefficients_through(quota, small, second),
        Laws.codec_factored_advance_trim(quota, small, large, terms, input_small, input_large, within, same_input),
        Equal.sym(+List<Nat>, Laws.coefficients_through(quota, small, second), second,
          take_tabulate(~P.ProductInputs, ~P.convolve_bucket, short, short, 0n, base, P.CoefficientProduct{input_small, filtered},
            N.le_refl(short))))
      Laws.codec_factored_power_trim(k, quota, small, large, terms, second, first, within, agrees)

def take_zeros(+count: Nat, +length: Nat, fits: {Nat.is_le(count, length) == True{} : Bool}) ->
  {List.take(&2, Nat, P.zeroes(length), count) == P.zeroes(count) : +List<Nat>}:
  match count length:
    case 0n 0n: {==}
    case 0n 1n+a: {==}
    case 1n+k 0n: Empty.absurd({[] == P.zeroes(1n+k) : +List<Nat>}, N.false_true(fits))
    case 1n+k 1n+a:
      Equal.cong(+List<Nat>, +List<Nat>, xs => Con{0n, xs}, List.take(&2, Nat, P.zeroes(a), k), P.zeroes(k),
        take_zeros(k, a, fits))

def take_unit(+count: Nat, +length: Nat, fits: {Nat.is_le(count, length) == True{} : Bool}) ->
  {List.take(&2, Nat, P.unit(1n+length), 1n+count) == P.unit(1n+count) : +List<Nat>}:
  %Equal.sym(Nat, Nat.sub(length, 0n), length, Order.sub_zero(length)) :
    {Con{1n, List.take(&2, Nat, P.zeroes(_), count)} == P.unit(1n+count) : +List<Nat>}
  %Equal.sym(Nat, Nat.sub(count, 0n), count, Order.sub_zero(count)) :
    {Con{1n, List.take(&2, Nat, P.zeroes(length), count)} == Con{1n, P.zeroes(_)} : +List<Nat>}
  Equal.cong(+List<Nat>, +List<Nat>, xs => Con{1n, xs}, List.take(&2, Nat, P.zeroes(length), count), P.zeroes(count),
    take_zeros(count, length, fits))

def units_agree(+quota: Nat, +small: Nat, +large: Nat, within: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Laws.coefficients_through(quota, small, P.unit(P.buckets(large, 1n+quota))) ==
    Laws.coefficients_through(quota, small, P.unit(P.buckets(small, 1n+quota))) : +List<Nat>}:
  +base = {1n+quota : Nat}
  +short = Nat.add(quota, Nat.mul(small, base))
  +long = Nat.add(quota, Nat.mul(large, base))
  Equal.trans(+List<Nat>, List.take(&2, Nat, P.unit(1n+long), 1n+short), P.unit(1n+short),
    List.take(&2, Nat, P.unit(1n+short), 1n+short),
    take_unit(short, long, K.mul_right(1n+small, 1n+large, base, within)),
    Equal.sym(+List<Nat>, List.take(&2, Nat, P.unit(1n+short), 1n+short), P.unit(1n+short),
      take_unit(short, short, N.le_refl(short))))

def suffixes_agree(+exponent: Nat, +height: Nat, +quota: Nat, +small: Nat, +large: Nat, +on: U32, +off: U32,
  +within: {Nat.is_le(small, large) == True{} : Bool}) ->
  {Laws.coefficients_through(quota, small, Laws.suffix_power(exponent, height, 1n+quota, large, on, off)) ==
    Laws.coefficients_through(quota, small, Laws.suffix_power(exponent, height, 1n+quota, small, on, off)) : +List<Nat>}:
  +base = {1n+quota : Nat}
  +short = P.buckets(small, base)
  +long = P.buckets(large, base)
  +terms = P.column(height, base, large, on, off)
  %Laws.codec_factored_column_trim(height, base, small, large, on, off, within) :
    {Laws.coefficients_through(quota, small, Laws.suffix_power(exponent, height, base, large, on, off)) ==
      Laws.coefficients_through(quota, small, P.power(exponent, short, base, _, P.unit(short))) : +List<Nat>}
  Laws.codec_factored_power_trim(exponent, quota, small, large, terms, P.unit(short), P.unit(long), within,
    units_agree(quota, small, large, within))

def local_dot(+terms: +List<P.Term>, +quota: Nat, +cap: Nat, +holes: Nat, +residue: Nat, +large: +List<Nat>, +small: +List<Nat>,
  +within: {Nat.is_le(holes, cap) == True{} : Bool},
  same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>}) ->
  {P.convolution(1n+quota, holes, residue, large, terms) == P.convolution(1n+quota, holes, residue, small, terms) : Nat}:
  +base = {1n+quota : Nat}
  +middle = P.convolution(base, holes, residue, small, Laws.within_cap(cap, terms))
  +right = P.convolution(base, holes, residue, small, terms)
  Equal.trans(Nat, P.convolution(base, holes, residue, large, terms), middle, right,
    trim_dot(terms, quota, cap, holes, residue, large, small, within, same),
    Equal.sym(Nat, right, middle, trim_dot(terms, quota, cap, holes, residue, small, small, within, {==})))

def local_sum(+holes: Nat, +quota: Nat, +cap: Nat, +residue: Nat, +large: +List<Nat>, +small: +List<Nat>, +terms: +List<P.Term>,
  +within: {Nat.is_le(holes, cap) == True{} : Bool},
  +same: {Laws.coefficients_through(quota, cap, large) == Laws.coefficients_through(quota, cap, small) : +List<Nat>}) ->
  {Cumulative.sum_convolution(holes, 1n+quota, residue, large, terms) == Cumulative.sum_convolution(holes, 1n+quota, residue, small, terms) : Nat}:
  match holes:
    case 0n: local_dot(terms, quota, cap, 0n, residue, large, small, within, same)
    case 1n++k:
      +base = {1n+quota : Nat}
      Q.sum_exact(P.convolution(base, 1n+k, residue, large, terms), Cumulative.sum_convolution(k, base, residue, large, terms),
        P.convolution(base, 1n+k, residue, small, terms), Cumulative.sum_convolution(k, base, residue, small, terms),
        local_dot(terms, quota, cap, 1n+k, residue, large, small, within, same),
        local_sum(k, quota, cap, residue, large, small, terms,
          N.le_trans(k, 1n+k, cap, N.le_step(k, k, N.le_refl(k)), within), same))

def inside_residue(+residue: Nat, +quota: Nat, within: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {Nat.is_lt(residue, 1n+quota) == True{} : Bool}:
  match residue quota:
    case 0n _: {==}
    case 1n+r 0n: Empty.absurd({Nat.is_lt(1n+r, 1n) == True{} : Bool}, N.false_true(within))
    case 1n+r 1n+q: inside_residue(r, q, within)

def Laws.codec_factored_cached_cap_exact(exponent, height, quota, small, large, residue, required, forbidden, on, off, within, residue_ok):
  +base = {1n+quota : Nat}
  +short = P.buckets(small, base)
  +initial = P.unit(short)
  +first = P.column(height, base, small, required, forbidden)
  +full = P.column(height, base, small, on, off)
  +big = Laws.suffix_power(exponent, height, base, large, on, off)
  +little = Laws.suffix_power(exponent, height, base, small, on, off)
  +narrow = P.convolution(base, small, residue, Laws.prepared_vector(exponent, height, base, small, on, off), first)
  +wide = P.convolution(base, small, residue, Laws.prepared_vector(exponent, height, base, large, on, off), first)
  +first_ok = FactorOrder.codec_factored_column_normalized(height, quota, small, required, forbidden)
  +full_ok = FactorOrder.codec_factored_column_normalized(height, quota, small, on, off)
  %Equal.sym(Bool, Nat.is_lt(residue, base), True{}, inside_residue(residue, quota, residue_ok)) :
    {wide == F.uncached_product(_, base, small, residue, exponent, first, full) : Nat}
  +a = Cumulative.sum_convolution(small, base, residue, big, first)
  +b = Cumulative.sum_convolution(small, base, residue, little, first)
  +direct = F.uncached_product(False{}, base, small, residue, exponent, first, full)
  +fast = F.uncached_product(True{}, base, small, residue, exponent, first, full)
  Equal.trans(Nat, wide, a, fast, Cumulative.codec_factored_materialized_convolution(quota, large, small, residue, big, first, within),
    Equal.trans(Nat, a, b, fast,
      local_sum(small, quota, small, residue, big, little, first, N.le_refl(small),
        suffixes_agree(exponent, height, quota, small, large, on, off, within)),
      Equal.trans(Nat, b, narrow, fast,
        Equal.sym(Nat, narrow, b, Cumulative.codec_factored_materialized_convolution(quota, small, small, residue, little, first, N.le_refl(small))),
        Equal.trans(Nat, narrow, direct, fast,
          FactorOrder.codec_factored_cached_product_order(exponent, quota, small, small, residue, initial, first, full,
            N.le_refl(small), residue_ok, first_ok, full_ok),
          Equal.sym(Nat, fast, direct, FactorOrder.codec_factored_uncached_cumulative_exact(exponent, quota, small, residue,
            first, full, residue_ok, first_ok, full_ok))))))

def profile_comparison(fits: Bool, +profile: P.Profile, +height: Nat, +exponent: Nat, +quota: Nat, +small: Nat, +large: Nat,
  +residue: Nat, +required: U32, +forbidden: U32, within: {Nat.is_le(small, large) == True{} : Bool},
  residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {Laws.profile_product(height, 1n+quota, exponent, small, residue, required, forbidden,
      profile, Rows.prepared_answer(fits, height, exponent, 1n+quota, large, profile)) ==
    Laws.profile_product(height, 1n+quota, exponent, small, residue, required, forbidden, profile, None{}) : Nat}:
  match fits profile:
    case False{} _: {==}
    case True{} P.RowProfile{on, off, node}:
      Laws.codec_factored_cached_cap_exact(exponent, height, quota, small, large, residue, required, forbidden, on, off, within, residue_ok)

def Laws.codec_factored_budgeted_cap_exact(choices, extra_height, exponent, extra_columns, quota, small, large, residue,
  required, forbidden, budget, within, residue_ok):
  +base = {1n+quota : Nat}
  +height = List.length(&2, P.RowChoice, choices)
  +profile = Laws.mask_profile(choices)
  +cost = P.required_coefficients(Nat.add(extra_height, height), 1n+Nat.add(exponent, extra_columns), base, large)
  +fits = Nat.is_le(cost, budget)
  %Equal.sym(Maybe<&2, +List<Nat>>, Laws.budgeted_suffix(choices, extra_height, exponent, extra_columns, base, large, budget),
    Rows.prepared_answer(fits, height, exponent, base, large, profile),
    Rows.codec_factored_budgeted_lookup(choices, height, extra_height, exponent, extra_columns, base, large, budget, {==})) :
    {Laws.profile_product(height, base, exponent, small, residue, required, forbidden, profile, _) ==
      Laws.profile_product(height, base, exponent, small, residue, required, forbidden, profile, None{}) : Nat}
  profile_comparison(fits, profile, height, exponent, quota, small, large, residue, required, forbidden, within, residue_ok)
