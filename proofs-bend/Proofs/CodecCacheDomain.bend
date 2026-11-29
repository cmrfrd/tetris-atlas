import Base
import ../Tetris/Cells.bend as Cells
import ./Arithmetic.bend as N
import ./Equality.bend as E
import ./CodecQuery.bend as Q
import ./CodecWide.bend as W
import ./CodecConvolution.bend as Conv
import ./CodecCap.bend as CapProofs
import ./CodecCapLaws.bend as Caps
import ./CodecFactored.bend as Factored
import ./CodecFactoredLaws.bend as Rows
import ./CodecCacheDomainLaws.bend as Laws
import ../Tetris/CodecFactors.bend as P
import ../Tetris/CodecFactored.bend as F
import ../Tetris/CodecResidual.bend as R
import ../Tetris/Game.bend as Game
import ../Tetris/CodecCounting.bend as D
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as Catalog

def Laws.codec_factored_uncovered_cache(height, exponent, modulus, holes, cache, rejected):
  %Equal.sym(Bool, P.usable(height, exponent, modulus, holes, cache), False{}, rejected) :
    {P.choose_for_query(_, cache) == P.OnDemand{} : P.Cache}
  {==}

def encoded_leaf(valid: Bool, +height: Nat, +exponent: Nat, +extra: Nat, +quota: Nat, +small: Nat, +large: Nat, +residue: Nat,
  +required: U32, +forbidden: U32, +on: U32, +off: U32, within: {Nat.is_le(small, large) == True{} : Bool},
  residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {F.constrained_product(valid, height, 1n+quota, exponent, small, residue, required, forbidden, on, off,
      P.row_factors(0n, height, Nat.add(exponent, extra), 1n+quota, large, on, off)) ==
    F.constrained_product(valid, height, 1n+quota, exponent, small, residue, required, forbidden, on, off, P.MissingFactors{}) : Nat}:
  match valid:
    case False{}: {==}
    case True{}:
      +base = {1n+quota : Nat}
      +ordinary = {P.RowProfile{on, off, P.MissingFactors{}} : P.Profile}
      +trie = P.row_factors(0n, height, Nat.add(exponent, extra), base, large, on, off)
      +first = P.column(height, base, small, required, forbidden)
      %Equal.sym(Maybe<&2, +List<Nat>>, P.leaf_power(exponent, trie),
        Some{Rows.direct_power(height, exponent, base, large, ordinary)},
        Factored.power_ready(height, exponent, extra, base, large, ordinary)) :
        {F.product_mass(height, base, exponent, small, residue, on, off, first, _) ==
          F.product_mass(height, base, exponent, small, residue, on, off, first, None{}) : Nat}
      Caps.codec_factored_cached_cap_exact(exponent, height, quota, small, large, residue, required, forbidden, on, off, within, residue_ok)

def enabled_equal(enabled: Bool, -left: F.SignedMass, -right: F.SignedMass, same: {left == right : F.SignedMass}) ->
  {F.term_enabled(enabled, unit => left) == F.term_enabled(enabled, unit => right) : F.SignedMass}:
  match enabled:
    case False{}: {==}
    case True{}: same

def row_equal(-l: F.SignedMass, -r: F.SignedMass, -le: F.SignedMass, -re: F.SignedMass, -lf: F.SignedMass, -rf: F.SignedMass,
  regular: {l == r : F.SignedMass}, empty: {le == re : F.SignedMass}, full: {lf == rf : F.SignedMass}) ->
  {F.filter_row(l, le, lf) == F.filter_row(r, re, rf) : F.SignedMass}:
  %regular : {F.filter_row(l, le, lf) == F.filter_row(_, re, rf) : F.SignedMass}
  %empty : {F.filter_row(l, le, lf) == F.filter_row(l, _, rf) : F.SignedMass}
  %full : {F.filter_row(l, le, lf) == F.filter_row(l, le, _) : F.SignedMass}
  {==}

def Laws.codec_factored_row_sieve_cache_exact(rows, height, exponent, extra_columns, quota, small, large, residue,
  ones, zeros, common, occupied, on, off, within, residue_ok):
  match rows:
    case 0n:
      +required = U32.or(on, ones)
      +forbidden = U32.or(off, zeros)
      +valid = U32.is_zero(U32.and(required, forbidden))
      +base = {1n+quota : Nat}
      +cached = P.row_factors(0n, height, Nat.add(exponent, extra_columns), base, large, on, off)
      Equal.cong(Nat, F.SignedMass, count => F.Tally{count, 0n},
        F.constrained_product(valid, height, base, exponent, small, residue, required, forbidden, on, off, cached),
        F.constrained_product(valid, height, base, exponent, small, residue, required, forbidden, on, off, P.MissingFactors{}),
        encoded_leaf(valid, height, exponent, extra_columns, quota, small, large, residue, required, forbidden, on, off, within, residue_ok))
    case 1n++k:
      +base = {1n+quota : Nat}
      +flag = U32.shln(1, k)
      +product = {F.Factors{height, base, exponent, small, residue, ones, zeros} : F.Product}
      +armed = {P.RowProfile{on, off, P.row_factors(1n+k, height, Nat.add(exponent, extra_columns), base, large, on, off)} : P.Profile}
      +missing = {P.RowProfile{on, off, P.MissingFactors{}} : P.Profile}
      +regular = F.exclude(k, product, common, occupied, P.descend(P.UnconstrainedRow{}, flag, armed))
      +regular_ref = F.exclude(k, product, common, occupied, P.descend(P.UnconstrainedRow{}, flag, missing))
      +empty = F.exclude(k, product, common, occupied, P.descend(P.RequireZero{}, flag, armed))
      +empty_ref = F.exclude(k, product, common, occupied, P.descend(P.RequireZero{}, flag, missing))
      +full = F.exclude(k, product, common, occupied, P.descend(P.RequireOne{}, flag, armed))
      +full_ref = F.exclude(k, product, common, occupied, P.descend(P.RequireOne{}, flag, missing))
      +test_empty = U32.is_zero(U32.and(occupied, flag))
      +test_full = U32.is_ne(U32.and(common, flag), 0)
      row_equal(regular, regular_ref, F.term_enabled(test_empty, unit => empty), F.term_enabled(test_empty, unit => empty_ref),
        F.term_enabled(test_full, unit => full), F.term_enabled(test_full, unit => full_ref),
        Laws.codec_factored_row_sieve_cache_exact(k, height, exponent, extra_columns, quota, small, large, residue,
          ones, zeros, common, occupied, on, off, within, residue_ok),
        enabled_equal(test_empty, empty, empty_ref, Laws.codec_factored_row_sieve_cache_exact(k, height, exponent, extra_columns, quota,
          small, large, residue, ones, zeros, common, occupied, on, U32.or(off, flag), within, residue_ok)),
        enabled_equal(test_full, full, full_ref, Laws.codec_factored_row_sieve_cache_exact(k, height, exponent, extra_columns, quota,
          small, large, residue, ones, zeros, common, occupied, U32.or(on, flag), off, within, residue_ok)))

def root_within(+height: Nat, +stored_height: Nat, +suffix: Nat, +modulus: Nat, +cap: Nat, +size: Nat,
  height_ok: {Nat.is_le(height, stored_height) == True{} : Bool}) ->
  {P.root(height, P.prepare_fits(True{}, stored_height, suffix, modulus, cap, size)) ==
    P.row_factors(height, height, suffix, modulus, cap, 0, 0) : P.RowFactors}:
  +extra = Nat.sub(stored_height, height)
  %W.sub_restore(stored_height, height, height_ok) :
    {P.root(height, P.prepare_fits(True{}, _, suffix, modulus, cap, size)) ==
      P.row_factors(height, height, suffix, modulus, cap, 0, 0) : P.RowFactors}
  Rows.codec_factored_height_lookup(height, extra, suffix, modulus, cap, size)

def exact_at_height(allowed: Bool, +height: Nat, +stored_height: Nat, +exponent: Nat, +suffix: Nat, +quota: Nat,
  +small: Nat, +large: Nat, +residue: Nat, +size: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  height_ok: {Nat.is_le(height, stored_height) == True{} : Bool}, exponent_ok: {Nat.is_le(exponent, suffix) == True{} : Bool},
  within: {Nat.is_le(small, large) == True{} : Bool}, residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {F.restrict_height(allowed, height, 1n+quota, exponent, small, residue, ones, zeros, common, occupied,
      P.prepare_fits(True{}, stored_height, suffix, 1n+quota, large, size)) ==
    F.restrict_height(allowed, height, 1n+quota, exponent, small, residue, ones, zeros, common, occupied, P.OnDemand{}) : F.SignedMass}:
  match allowed:
    case False{}: {==}
    case True{}:
      +base = {1n+quota : Nat}
      +product = {F.Factors{height, base, exponent, small, residue, ones, zeros} : F.Product}
      +must_mix = U32.and(common, U32.not(zeros))
      +nonempty = U32.or(occupied, ones)
      +cache = P.prepare_fits(True{}, stored_height, suffix, base, large, size)
      +trie = P.row_factors(height, height, suffix, base, large, 0, 0)
      +missing = {P.RowProfile{0, 0, P.MissingFactors{}} : P.Profile}
      %Equal.sym(P.RowFactors, P.root(height, cache), trie, root_within(height, stored_height, suffix, base, large, size, height_ok)) :
        {F.exclude(height, product, must_mix, nonempty, P.RowProfile{0, 0, _}) ==
          F.exclude(height, product, must_mix, nonempty, missing) : F.SignedMass}
      +extra = Nat.sub(suffix, exponent)
      %Equal.trans(Nat, Nat.add(exponent, extra), Nat.add(extra, exponent), suffix,
        N.add_comm(exponent, extra), W.sub_restore(suffix, exponent, exponent_ok)) :
        {F.exclude(height, product, must_mix, nonempty, P.RowProfile{0, 0, P.row_factors(height, height, _, base, large, 0, 0)}) ==
          F.exclude(height, product, must_mix, nonempty, missing) : F.SignedMass}
      Laws.codec_factored_row_sieve_cache_exact(height, height, exponent, extra, quota, small, large, residue,
        ones, zeros, must_mix, nonempty, 0, 0, within, residue_ok)

def height_exact(+height: Nat, +stored_height: Nat, +exponent: Nat, +suffix: Nat, +quota: Nat,
  +small: Nat, +large: Nat, +residue: Nat, +size: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  height_ok: {Nat.is_le(height, stored_height) == True{} : Bool}, exponent_ok: {Nat.is_le(exponent, suffix) == True{} : Bool},
  within: {Nat.is_le(small, large) == True{} : Bool}, residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {F.height_term(height, 1n+quota, exponent, small, residue, ones, zeros, common, occupied,
      P.prepare_fits(True{}, stored_height, suffix, 1n+quota, large, size)) ==
    F.height_term(height, 1n+quota, exponent, small, residue, ones, zeros, common, occupied, P.OnDemand{}) : F.SignedMass}:
  exact_at_height(U32.is_zero(U32.shrn(U32.or(occupied, ones), height)), height, stored_height, exponent, suffix, quota, small, large,
    residue, size, ones, zeros, common, occupied, height_ok, exponent_ok, within, residue_ok)

def sum_equal(-a: F.SignedMass, -b: F.SignedMass, -c: F.SignedMass, -d: F.SignedMass,
  head: {a == c : F.SignedMass}, tail: {b == d : F.SignedMass}) ->
  {F.sum_terms(a, b) == F.sum_terms(c, d) : F.SignedMass}:
  %head : {F.sum_terms(a, b) == F.sum_terms(_, d) : F.SignedMass}
  %tail : {F.sum_terms(a, b) == F.sum_terms(a, _) : F.SignedMass}
  {==}

def heights_exact(+height: Nat, +stored_height: Nat, +exponent: Nat, +suffix: Nat, +quota: Nat,
  +small: Nat, +large: Nat, +residue: Nat, +size: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  +height_ok: {Nat.is_le(height, stored_height) == True{} : Bool}, +exponent_ok: {Nat.is_le(exponent, suffix) == True{} : Bool},
  +within: {Nat.is_le(small, large) == True{} : Bool}, +residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {F.heights(height, F.TailFactors{1n+quota, exponent, small, residue, ones, zeros, common, occupied,
      P.prepare_fits(True{}, stored_height, suffix, 1n+quota, large, size)}) ==
    F.heights(height, F.TailFactors{1n+quota, exponent, small, residue, ones, zeros, common, occupied, P.OnDemand{}}) : F.SignedMass}:
  match height:
    case 0n: height_exact(0n, stored_height, exponent, suffix, quota, small, large, residue, size, ones, zeros, common, occupied,
      height_ok, exponent_ok, within, residue_ok)
    case 1n++k:
      +base = {1n+quota : Nat}
      +prepared = {F.TailFactors{base, exponent, small, residue, ones, zeros, common, occupied,
        P.prepare_fits(True{}, stored_height, suffix, base, large, size)} : F.Prefix}
      +on_demand = {F.TailFactors{base, exponent, small, residue, ones, zeros, common, occupied, P.OnDemand{}} : F.Prefix}
      sum_equal(F.one_height(1n+k, prepared), F.heights(k, prepared), F.one_height(1n+k, on_demand), F.heights(k, on_demand),
        height_exact(1n+k, stored_height, exponent, suffix, quota, small, large, residue, size, ones, zeros, common, occupied,
          height_ok, exponent_ok, within, residue_ok),
        heights_exact(k, stored_height, exponent, suffix, quota, small, large, residue, size, ones, zeros, common, occupied,
          N.le_trans(k, 1n+k, stored_height, N.le_step(k, k, N.le_refl(k)), height_ok), exponent_ok, within, residue_ok))

def equal_natural(+a: Nat, +b: Nat, compare: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+x: Empty.absurd({0n == 1n+x : Nat}, N.false_true(compare))
    case 1n+x 0n: Empty.absurd({1n+x == 0n : Nat}, N.false_true(compare))
    case 1n+x 1n+y: Equal.cong(Nat, Nat, n => 1n+n, x, y, equal_natural(x, y, compare))

def checked_prefix(fits: Bool, +height: Nat, +stored_height: Nat, +exponent: Nat, +suffix: Nat, +quota: Nat, +stored_modulus: Nat,
  +small: Nat, +large: Nat, +residue: Nat, +size: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32,
  +seen: {P.covers_query(height, exponent, 1n+quota, small, P.Covers{stored_height, suffix, stored_modulus, large}) == fits : Bool},
  residue_ok: {Nat.is_le(residue, quota) == True{} : Bool}) ->
  {F.heights(height, F.TailFactors{1n+quota, exponent, small, residue, ones, zeros, common, occupied,
      P.choose_for_query(fits, P.prepare_fits(True{}, stored_height, suffix, stored_modulus, large, size))}) ==
    F.heights(height, F.TailFactors{1n+quota, exponent, small, residue, ones, zeros, common, occupied, P.OnDemand{}}) : F.SignedMass}:
  match fits:
    case False{}: {==}
    case True{}:
      +base = {1n+quota : Nat}
      +h = Nat.is_le(height, stored_height)
      +e = Nat.is_le(exponent, suffix)
      +c = Nat.is_le(small, large)
      +modulus_eq = Nat.is_eq(base, stored_modulus)
      +reste = Bool.and(h, Bool.and(e, c))
      +dimensions_ok = E.and_right(modulus_eq, reste, seen)
      +height_ok = E.and_left(h, Bool.and(e, c), dimensions_ok)
      +suffix_cap = E.and_right(h, Bool.and(e, c), dimensions_ok)
      +on_demand = {F.TailFactors{base, exponent, small, residue, ones, zeros, common, occupied, P.OnDemand{}} : F.Prefix}
      %equal_natural(base, stored_modulus, E.and_left(modulus_eq, reste, seen)) :
        {F.heights(height, F.TailFactors{base, exponent, small, residue, ones, zeros, common, occupied,
          P.prepare_fits(True{}, stored_height, suffix, _, large, size)}) == F.heights(height, on_demand) : F.SignedMass}
      heights_exact(height, stored_height, exponent, suffix, quota, small, large, residue, size, ones, zeros, common, occupied,
        height_ok, E.and_left(e, c, suffix_cap), E.and_right(e, c, suffix_cap), residue_ok)

def all_prefix_modes(built: Bool, +modulus: Nat, +height: Nat, +stored_height: Nat, +exponent: Nat, +suffix: Nat, +stored_modulus: Nat,
  +small: Nat, +large: Nat, +before_mod: Nat, +size: Nat, +ones: U32, +zeros: U32, +common: U32, +occupied: U32) ->
  {F.checked_heights(height, F.TailFactors{modulus, exponent, small, Nat.mod(before_mod, modulus), ones, zeros, common, occupied,
      P.prepare_fits(built, stored_height, suffix, stored_modulus, large, size)}) ==
    F.checked_heights(height, F.TailFactors{modulus, exponent, small, Nat.mod(before_mod, modulus), ones, zeros, common, occupied,
      P.OnDemand{}}) : F.SignedMass}:
  match built modulus:
    case False{} _: {==}
    case True{} 0n: {==}
    case True{} 1n+quota:
      +base = {1n+quota : Nat}
      checked_prefix(P.covers_query(height, exponent, base, small, P.Covers{stored_height, suffix, stored_modulus, large}),
        height, stored_height, exponent, suffix, quota, stored_modulus, small, large, Nat.mod(before_mod, base), size,
        ones, zeros, common, occupied, {==}, W.low_bound(before_mod, quota, 0n, 0n, quota, N.add_zero(quota)))

def query_at_start(+rows: Nat, +modulus: U32, +common: U32, +occupied: U32, +current: U32, +left: U32, +residue: U32,
  +stored_height: Nat, +stored_columns: Nat, +stored_modulus: Nat, +large: Nat, +budget: Nat, parts: Nat & Nat) ->
  {F.in_column(rows, modulus, common, occupied, current, left, residue, parts,
      P.prepare(stored_height, stored_columns, stored_modulus, large, budget)) ==
    F.in_column(rows, modulus, common, occupied, current, left, residue, parts, P.OnDemand{}) : Nat}:
  match stored_columns:
    case 0n: {==}
    case 1n++suffix:
      (+exponent, +open) = parts
      +base = U32.to_nat(modulus)
      +cells = Cells.column_count(current)
      +small = Nat.add(U32.to_nat(left), Nat.sub(Game.height(current), cells))
      +before_mod = Nat.sub(Nat.add(cells, base), U32.to_nat(residue))
      +ones = U32.shln(current, 1n+open)
      +zeros = U32.and(U32.xor(P.window(rows), P.window(1n+open)), U32.not(ones))
      +size = P.required_coefficients(stored_height, 1n+suffix, stored_modulus, large)
      +prepared = P.prepare_fits(Nat.is_le(size, budget), stored_height, suffix, stored_modulus, large, size)
      Equal.cong(F.SignedMass, Nat, F.net,
        F.checked_heights(rows, F.TailFactors{base, exponent, small, Nat.mod(before_mod, base), ones, zeros, common, occupied, prepared}),
        F.checked_heights(rows, F.TailFactors{base, exponent, small, Nat.mod(before_mod, base), ones, zeros, common, occupied, P.OnDemand{}}),
        all_prefix_modes(Nat.is_le(size, budget), base, rows, stored_height, exponent, suffix, stored_modulus, small, large,
          before_mod, size, ones, zeros, common, occupied))

def Laws.codec_factored_cache_count_exact(rules, remaining, state, height, columns, modulus, cap, budget):
  match rules remaining state:
    case _ _ R.Rejected{}: {==}
    case _ 0n R.Live{common, occupied, current, left, residue}: {==}
    case R.Rules{+rows, width_modulus} 1n+k R.Live{common, occupied, current, left, residue}:
      query_at_start(rows, width_modulus, common, occupied, current, left, residue, height, columns, modulus, cap, budget,
        Nat.divmod(k, rows))

def count_prepared(rules: R.Rules, n: Nat, state: R.State, request: Laws.Preparation) ->
  {F.count_with(rules, n, state, Laws.requested_cache(request)) == F.count(rules, n, state) : Nat}:
  Laws.Preparation{height, columns, modulus, cap, budget} = request
  Laws.codec_factored_cache_count_exact(rules, n, state, height, columns, modulus, cap, budget)

def Laws.codec_factored_prepared_capacity(key, request):
  count_prepared(R.rules(key), Catalog.width(key), R.initial(key), request)

def rank_prepared(+n: Nat, +rules: R.Rules, +state: R.State, +request: Laws.Preparation, word: Word(n)) ->
  {D.rank(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, n, F.At{rules, state, Laws.requested_cache(request)}, word) ==
    D.rank(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, n, F.At{rules, state, P.OnDemand{}}, word) : Maybe<&2, Nat>}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, tail}: rank_prepared(k, rules, R.step(rules, k, state, False{}), request, tail)
    case 1n++k WCon{True{}, +tail}:
      +z = R.step(rules, k, state, False{})
      +o = R.step(rules, k, state, True{})
      +cache = Laws.requested_cache(request)
      Q.shift_agrees(F.count_with(rules, k, z, cache),
        D.rank(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, F.At{rules, o, cache}, tail),
        F.count(rules, k, z), D.rank(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, F.At{rules, o, P.OnDemand{}}, tail),
        count_prepared(rules, k, z, request), rank_prepared(k, rules, o, request, tail))

def Laws.codec_factored_prepared_encode(key, request, board):
  rank_prepared(Catalog.width(key), R.rules(key), R.initial(key), request, board)

def select_prepared(+n: Nat, +rules: R.Rules, +state: R.State, +request: Laws.Preparation, +id: Nat) ->
  {D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, n, F.At{rules, state, Laws.requested_cache(request)}, id) ==
    D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, n, F.At{rules, state, P.OnDemand{}}, id) : Maybe<&2, Word(n)>}:
  match n:
    case 0n: {==}
    case 1n++k:
      +z = R.step(rules, k, state, False{})
      +o = R.step(rules, k, state, True{})
      +cache = Laws.requested_cache(request)
      +zc = {F.At{rules, z, cache} : F.Cursor}
      +oc = {F.At{rules, o, cache} : F.Cursor}
      +zd = {F.At{rules, z, P.OnDemand{}} : F.Cursor}
      +od = {F.At{rules, o, P.OnDemand{}} : F.Cursor}
      +known = F.count_with(rules, k, z, cache)
      +direct = F.count(rules, k, z)
      +route = Board.route(direct, id)
      %Equal.sym(Nat, known, direct, count_prepared(rules, k, z, request)) :
        {Board.select_branch(k, Board.route(_, id), i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, zc, i),
          i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, oc, i)) ==
          Board.select_branch(k, route, i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, zd, i),
            i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, od, i)) : Maybe<&2, Word(1n+k)>}
      Q.branches_agree(k, route, i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, zc, i),
        i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, oc, i),
        i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, zd, i),
        i => D.select(~F.Cursor, ~F.step, ~F.accepts, ~F.mass, k, od, i),
        i => select_prepared(k, rules, z, request, i), i => select_prepared(k, rules, o, request, i))

def decode_same(fits: Bool, +n: Nat, +rules: R.Rules, +state: R.State, +request: Laws.Preparation, +id: Nat) ->
  {F.decode_fits(n, F.At{rules, state, Laws.requested_cache(request)}, id, fits) ==
    F.decode_fits(n, F.At{rules, state, P.OnDemand{}}, id, fits) : Maybe<&2, Word(n)>}:
  match fits:
    case False{}: {==}
    case True{}: select_prepared(n, rules, state, request, id)

def Laws.codec_factored_prepared_decode(key, request, id):
  +n = Catalog.width(key)
  +rules = R.rules(key)
  +initial = R.initial(key)
  +cache = Laws.requested_cache(request)
  +ready = {F.At{rules, initial, cache} : F.Cursor}
  +direct = {F.At{rules, initial, P.OnDemand{}} : F.Cursor}
  +cached_count = F.count_with(rules, n, initial, cache)
  +bare_count = F.count(rules, n, initial)
  +fits = Nat.is_lt(id, bare_count)
  %Equal.sym(Nat, cached_count, bare_count, count_prepared(rules, n, initial, request)) :
    {F.decode_fits(n, ready, id, Nat.is_lt(id, _)) == F.decode_fits(n, direct, id, fits) : Maybe<&2, Word(n)>}
  decode_same(fits, n, rules, initial, request, id)
