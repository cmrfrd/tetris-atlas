# State-indexed construction. Every entry carries equality to the scalar
# reference. The map itself is only a hint: a hit must recheck its state.
import Base
import ./BoardCodec.bend as C
import ./CodecResidual.bend as R
import ./CodecCatalog.bend as Catalog
import ../Proofs/Equality.bend as E

# Up to six rows, three masks use six bits each. Seven bits cover the
# hole budget of a supported width, and two bits hold the cell residue.
# Exact state comparison still protects correctness on any cache hit.
def compact_key(a: U32, b: U32, c: U32, d: U32, e: U32) -> U32:
  U32.or(U32.or(a, U32.shln(b, 6n)),
    U32.or(U32.shln(c, 12n), U32.or(U32.shln(d, 18n), U32.shln(e, 25n))))

def live_key(compact: Bool, a: U32, b: U32, c: U32, d: U32, e: U32) -> String:
  match compact:
    case False{}: String.from_list([Chr{a}, Chr{b}, Chr{c}, Chr{d}, Chr{e}])
    case True{}: SCon{Chr{compact_key(a, b, c, d, e)}, SNil{}}

def key(rules: R.Rules, state: R.State) -> String:
  match rules state:
    case R.Rules{rows, modulus} R.Rejected{}: ""
    case R.Rules{rows, modulus} R.Live{a, b, c, d, e}:
      live_key(Nat.is_le(rows, 6n), a, b, c, d, e)

def prove_word(+a: U32, +b: U32, equal: Bool, observed: {U32.is_eq(a, b) == equal : Bool}) ->
  Maybe<&2, {a == b : U32}>:
  match equal:
    case False{}: None{}
    case True{}: Some{E.column_sound(a, b, observed)}

def match_words(+a: U32, +b: U32) -> Maybe<&2, {a == b : U32}>:
  prove_word(a, b, U32.is_eq(a, b), {==})

def match_live(+a: U32, +b: U32, +c: U32, +d: U32, +e: U32,
  +v: U32, +w: U32, +x: U32, +y: U32, +z: U32,
  m1: Maybe<&2, {a == v : U32}>, m2: Maybe<&2, {b == w : U32}>, m3: Maybe<&2, {c == x : U32}>,
  m4: Maybe<&2, {d == y : U32}>, m5: Maybe<&2, {e == z : U32}>) ->
  Maybe<&2, {R.Live{a, b, c, d, e} == R.Live{v, w, x, y, z} : R.State}>:
  match m1 m2 m3 m4 m5:
    case Some{u1} Some{u2} Some{u3} Some{u4} Some{u5}:
      %u1 : Maybe<&2, {R.Live{a, b, c, d, e} == R.Live{_, w, x, y, z} : R.State}>
      %u2 : Maybe<&2, {R.Live{a, b, c, d, e} == R.Live{a, _, x, y, z} : R.State}>
      %u3 : Maybe<&2, {R.Live{a, b, c, d, e} == R.Live{a, b, _, y, z} : R.State}>
      %u4 : Maybe<&2, {R.Live{a, b, c, d, e} == R.Live{a, b, c, _, z} : R.State}>
      %u5 : Maybe<&2, {R.Live{a, b, c, d, e} == R.Live{a, b, c, d, _} : R.State}>
      Some{{==}}
    case _ _ _ _ _: None{}

def match_state(+first: R.State, +second: R.State) -> Maybe<&2, {first == second : R.State}>:
  match first second:
    case R.Rejected{} R.Rejected{}: Some{{==}}
    case R.Live{+a, +b, +c, +d, +e} R.Live{+v, +w, +x, +y, +z}:
      match_live(a, b, c, d, e, v, w, x, y, z,
        match_words(a, v), match_words(b, w), match_words(c, x), match_words(d, y), match_words(e, z))
    case _ _: None{}

type Entry<-n: Nat, -rules: R.Rules> is Data:
  Cached{state: R.State, table: C.Table<n>, exact: {table == R.reference(n, rules, state) : C.Table<n>}}

type Level<-n: Nat, -rules: R.Rules> is Data:
  Level{here: Map<&2, Maybe<&2, Entry<1n+n, rules>>>, down: Memo(n, rules)}

def Memo(n: Nat, -rules: R.Rules) -> Data:
  match n:
    case 0n: Unit
    case 1n+k: Level<k, rules>

type Build<-n: Nat, -rules: R.Rules, -state: R.State> is Data:
  Built{cache: Memo(n, rules), table: C.Table<n>, exact: {table == R.reference(n, rules, state) : C.Table<n>}}

def empty(n: Nat, -rules: R.Rules) -> Memo(n, rules):
  match n:
    case 0n: Unit{}
    case 1n+k: Level{Map.new(&2, Maybe<&2, Entry<1n+k, rules>>), empty(k, rules)}

def transport(-n: Nat, -rules: R.Rules, +state: R.State, +saved: R.State, table: C.Table<n>,
  exact: {table == R.reference(n, rules, saved) : C.Table<n>}, same: {saved == state : R.State}, cache: Memo(n, rules)) ->
  Build<n, rules, state>:
  %same : Build<n, rules, _>
  Built{cache, table, exact}

def when_equal(-n: Nat, -rules: R.Rules, +state: R.State, +saved: R.State,
  table: C.Table<n>, exact: {table == R.reference(n, rules, saved) : C.Table<n>},
  same: Maybe<&2, {saved == state : R.State}>, cache: Memo(n, rules),
  miss: Memo(n, rules) -> Build<n, rules, state>) -> Build<n, rules, state>:
  match same:
    case None{}: miss(cache)
    case Some{proof}: transport(n, rules, state, saved, table, exact, proof, cache)

def checked_hit(-n: Nat, -rules: R.Rules, +state: R.State, value: Maybe<&2, Entry<n, rules>>, cache: Memo(n, rules),
  miss: Memo(n, rules) -> Build<n, rules, state>) -> Build<n, rules, state>:
  match value:
    case None{}: miss(cache)
    case Some{Cached{+saved, table, exact}}:
      when_equal(n, rules, state, saved, table, exact, match_state(saved, state), cache, miss)

def after_get(-n: Nat, -rules: R.Rules, +state: R.State,
  found: Map<&2, Maybe<&2, Entry<1n+n, rules>>> & Maybe<&2, Entry<1n+n, rules>>,
  down: Memo(n, rules), miss: Memo(1n+n, rules) -> Build<1n+n, rules, state>) -> Build<1n+n, rules, state>:
  (here, value) = found
  checked_hit(1n+n, rules, state, value, Level{here, down}, miss)

def fork_exact(-n: Nat, -left: C.Table<n>, -right: C.Table<n>, -zero: C.Table<n>, -one: C.Table<n>,
  a: {left == zero : C.Table<n>}, b: {right == one : C.Table<n>}) ->
  {C.fork(n, left, right) == C.fork(n, zero, one) : C.Table<1n+n>}:
  %a : {C.fork(n, left, right) == C.fork(n, _, one) : C.Table<1n+n>}
  %b : {C.fork(n, left, right) == C.fork(n, left, _) : C.Table<1n+n>}
  {==}

def store(-n: Nat, rules: R.Rules, +state: R.State, +table: C.Table<1n+n>,
  +exact: {table == R.reference(1n+n, rules, state) : C.Table<1n+n>}, cache: Memo(1n+n, rules)) ->
  Build<1n+n, rules, state>:
  Level{here, down} = cache
  Built{Level{Map.set(&2, Maybe<&2, Entry<1n+n, rules>>, here, key(rules, state), Some{Cached{state, table, exact}}), down}, table, exact}

def finish_live(+n: Nat, +rules: R.Rules, +a: U32, +b: U32, +c: U32, +d: U32, +e: U32,
  here: Map<&2, Maybe<&2, Entry<1n+n, rules>>>,
  +left: C.Table<n>, eq_left: {left == R.reference(n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})) : C.Table<n>},
  result: Build<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>) -> Build<1n+n, rules, R.Live{a, b, c, d, e}>:
  Built{down, +right, eq_right} = result
  +live = {R.Live{a, b, c, d, e} : R.State}
  store(n, rules, live, C.fork(n, left, right),
    fork_exact(n, left, right, R.reference(n, rules, R.step(rules, n, live, False{})),
      R.reference(n, rules, R.step(rules, n, live, True{})), eq_left, eq_right), Level{here, down})

def first_live(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32,
  here: Map<&2, Maybe<&2, Entry<1n+n, rules>>>,
  result: Build<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})>,
  build_right: Memo(n, rules) -> Build<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>) ->
  Build<1n+n, rules, R.Live{a, b, c, d, e}>:
  Built{down, left, exact} = result
  finish_live(n, rules, a, b, c, d, e, here, left, exact, build_right(down))

def use_miss(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32, cache: Memo(1n+n, rules),
  left: Memo(n, rules) -> Build<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})>,
  right: Memo(n, rules) -> Build<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>) ->
  Build<1n+n, rules, R.Live{a, b, c, d, e}>:
  Level{here, down} = cache
  first_live(n, rules, a, b, c, d, e, here, left(down), right)

def dead_reference(n: Nat, -rules: R.Rules) ->
  {R.reference(n, rules, R.Rejected{}) == R.rejected(n) : C.Table<n>}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def finish_rejected(+n: Nat, +rules: R.Rules, here: Map<&2, Maybe<&2, Entry<1n+n, rules>>>,
  child: Build<n, rules, R.Rejected{}>) -> Build<1n+n, rules, R.Rejected{}>:
  Built{down, +table, +exact} = child
  +same = Equal.trans(C.Table<n>, table, R.reference(n, rules, R.Rejected{}), R.rejected(n), exact, dead_reference(n, rules))
  store(n, rules, R.Rejected{}, C.fork(n, table, table),
    fork_exact(n, table, table, R.rejected(n), R.rejected(n), same, same), Level{here, down})

def rejected_miss(+n: Nat, +rules: R.Rules, cache: Memo(1n+n, rules),
  child: Memo(n, rules) -> Build<n, rules, R.Rejected{}>) -> Build<1n+n, rules, R.Rejected{}>:
  Level{here, down} = cache
  finish_rejected(n, rules, here, child(down))

def compile(+n: Nat, +rules: R.Rules, +state: R.State, cache: Memo(n, rules)) -> Build<n, rules, state>:
  match n state cache:
    case 0n current Unit{}: Built{Unit{}, C.leaf(R.accepts(current)), {==}}
    case 1n+k R.Rejected{} Level{here, down}:
      after_get(k, rules, R.Rejected{}, Map.get(Maybe<&2, Entry<1n+k, rules>>, None{}, here, ""), down,
        miss => rejected_miss(k, rules, miss, rest => compile(k, rules, R.Rejected{}, rest)))
    case 1n+k R.Live{+a, +b, +c, +d, +e} Level{here, down}:
      +live = {R.Live{a, b, c, d, e} : R.State}
      after_get(k, rules, live, Map.get(Maybe<&2, Entry<1n+k, rules>>, None{}, here, key(rules, live)), down,
        miss => use_miss(k, rules, a, b, c, d, e, miss,
          rest => compile(k, rules, R.step(rules, k, live, False{}), rest),
          rest => compile(k, rules, R.step(rules, k, live, True{}), rest)))

def table(-n: Nat, -rules: R.Rules, -state: R.State, built: Build<n, rules, state>) -> C.Table<n>:
  Built{cache, table, exact} = built
  table

def build(+key: Catalog.Key) -> C.Table<Catalog.width(key)>:
  +width = Catalog.width(key)
  +rules = R.rules(key)
  +start = R.initial(key)
  table(width, rules, start, compile(width, rules, start, empty(width, rules)))
