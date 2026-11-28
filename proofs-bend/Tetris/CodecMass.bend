# Build exact suffix counts directly from the residual state. Each cache
# level owns one word length. No decision nodes or child links are stored.
import Base
import ../Proofs/CodecQuery.bend as Query
import ../Proofs/CodecStateSame.bend as State
import ./BoardCodec.bend as C
import ./CodecCatalog.bend as Catalog
import ./CodecResidual.bend as R
import ./CodecMemo.bend as Key

type Entry<-n: Nat, -rules: R.Rules> is Data:
  Cached{state: R.State, count: Nat, exact: {count == R.mass(n, rules, state) : Nat}}

def Entries(-n: Nat, -rules: R.Rules) -> Data:
  Map<&2, Maybe<&2, Entry<n, rules>>>

type Level<-n: Nat, -rules: R.Rules> is Data:
  Level{here: Entries(1n+n, rules), down: Memo(n, rules)}

def Memo(n: Nat, -rules: R.Rules) -> Data:
  match n:
    case 0n: Unit
    case 1n+k: Level<k, rules>

type Built<-n: Nat, -rules: R.Rules, -state: R.State> is Data:
  Built{memo: Memo(n, rules), count: Nat, exact: {count == R.mass(n, rules, state) : Nat}}

def empty(n: Nat, -rules: R.Rules) -> Memo(n, rules):
  match n:
    case 0n: Unit{}
    case 1n+k: Level{Map.new(&2, Maybe<&2, Entry<1n+k, rules>>), empty(k, rules)}

def reuse(-n: Nat, -rules: R.Rules, +state: R.State, +saved: R.State, count: Nat,
  exact: {count == R.mass(n, rules, saved) : Nat}, matches: Bool,
  observed: {State.same(saved, state) == matches : Bool}, cache: Memo(n, rules),
  miss: Memo(n, rules) -> Built<n, rules, state>) -> Built<n, rules, state>:
  match matches:
    case False{}: miss(cache)
    case True{}:
      %State.sound(saved, state, observed) : Built<n, rules, _>
      Built{cache, count, exact}

def use_entry(-n: Nat, -rules: R.Rules, +state: R.State, entry: Maybe<&2, Entry<n, rules>>,
  cache: Memo(n, rules), miss: Memo(n, rules) -> Built<n, rules, state>) -> Built<n, rules, state>:
  match entry:
    case None{}: miss(cache)
    case Some{Cached{+saved, count, exact}}:
      reuse(n, rules, state, saved, count, exact, State.same(saved, state),
        {==}, cache, miss)

def after_get(-n: Nat, -rules: R.Rules, state: R.State, found: Entries(1n+n, rules) & Maybe<&2, Entry<1n+n, rules>>,
  down: Memo(n, rules), miss: Memo(1n+n, rules) -> Built<1n+n, rules, state>) -> Built<1n+n, rules, state>:
  (here, entry) = found
  use_entry(1n+n, rules, state, entry, Level{here, down}, miss)

def store(-n: Nat, rules: R.Rules, +state: R.State, +count: Nat,
  +exact: {count == R.mass(1n+n, rules, state) : Nat}, here: Entries(1n+n, rules), down: Memo(n, rules)) ->
  Built<1n+n, rules, state>:
  Built{Level{Map.set(&2, Maybe<&2, Entry<1n+n, rules>>, here, Key.key(rules, state), Some{Cached{state, count, exact}}), down}, count, exact}

def finish(+n: Nat, +rules: R.Rules, +a: U32, +b: U32, +c: U32, +d: U32, +e: U32,
  here: Entries(1n+n, rules), +zero: Nat,
  z_exact: {zero == R.mass(n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})) : Nat},
  right: Built<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>) -> Built<1n+n, rules, R.Live{a, b, c, d, e}>:
  Built{down, +one, o_exact} = right
  +state = {R.Live{a, b, c, d, e} : R.State}
  store(n, rules, state, Nat.add(zero, one), Query.sum_exact(zero, one,
    R.mass(n, rules, R.step(rules, n, state, False{})), R.mass(n, rules, R.step(rules, n, state, True{})),
    z_exact, o_exact), here, down)

def after_left(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32,
  here: Entries(1n+n, rules), left: Built<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})>,
  right: Memo(n, rules) -> Built<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>) ->
  Built<1n+n, rules, R.Live{a, b, c, d, e}>:
  Built{down, zero, exact} = left
  finish(n, rules, a, b, c, d, e, here, zero, exact, right(down))

def descend(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32, memo: Memo(1n+n, rules),
  left: Memo(n, rules) -> Built<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})>,
  right: Memo(n, rules) -> Built<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>) ->
  Built<1n+n, rules, R.Live{a, b, c, d, e}>:
  Level{here, down} = memo
  after_left(n, rules, a, b, c, d, e, here, left(down), right)

def compile(+n: Nat, +rules: R.Rules, +state: R.State, cache: Memo(n, rules)) -> Built<n, rules, state>:
  match n state cache:
    case 0n R.Rejected{} current: Built{current, 0n, {==}}
    case 0n R.Live{a, b, c, d, e} current: Built{current, C.size(R.accepts(R.Live{a, b, c, d, e})), {==}}
    case 1n+k R.Rejected{} current: Built{current, 0n, {==}}
    case 1n+k R.Live{+a, +b, +c, +d, +e} Level{here, down}:
      +state = {R.Live{a, b, c, d, e} : R.State}
      after_get(k, rules, state, Map.get(Maybe<&2, Entry<1n+k, rules>>, None{}, here, Key.key(rules, state)), down,
        miss => descend(k, rules, a, b, c, d, e, miss,
          rest => compile(k, rules, R.step(rules, k, state, False{}), rest),
          rest => compile(k, rules, R.step(rules, k, state, True{}), rest)))

def count_of(-n: Nat, -rules: R.Rules, -state: R.State, built: Built<n, rules, state>) -> Nat:
  Built{memo, count, exact} = built
  count

# The native query consumes the lookup result, not a rebuilt path through
# the map. The state check is authoritative even for a mis-keyed leaf.
def follow(-n: Nat, -rules: R.Rules, right: Bool, lo: Unit -> Maybe<&2, Entry<n, rules>>,
  hi: Unit -> Maybe<&2, Entry<n, rules>>) -> Maybe<&2, Entry<n, rules>>:
  match right:
    case False{}: lo(Unit{})
    case True{}: hi(Unit{})

def read(-n: Nat, -rules: R.Rules, tree: Entries(n, rules), +key: String) -> Maybe<&2, Entry<n, rules>>:
  match tree:
    case MTip{}: None{}
    case MLeaf{at, entry}: entry
    case MNode{+pos, lo, hi}:
      follow(n, rules, Map.get.bit(Map.get.skip(Nat.div(pos, 33n), key), Nat.mod(pos, 33n)),
        _ => read(n, rules, lo, key), _ => read(n, rules, hi, key))

type Exact<-n: Nat, -rules: R.Rules, -state: R.State> is Data:
  Exact{count: Nat, proof: {count == R.mass(n, rules, state) : Nat}}

def certify_built(-n: Nat, -rules: R.Rules, -state: R.State, built: Built<n, rules, state>) -> Exact<n, rules, state>:
  Built{memo, count, exact} = built
  Exact{count, exact}

def validate(-n: Nat, -rules: R.Rules, +state: R.State, +saved: R.State, count: Nat,
  exact: {count == R.mass(n, rules, saved) : Nat}, matches: Bool,
  observed: {State.same(saved, state) == matches : Bool},
  fallback: Unit -> Exact<n, rules, state>) -> Exact<n, rules, state>:
  match matches:
    case False{}: fallback(Unit{})
    case True{}:
      %State.sound(saved, state, observed) : Exact<n, rules, _>
      Exact{count, exact}

def read_count(-n: Nat, -rules: R.Rules, +state: R.State, found: Maybe<&2, Entry<n, rules>>,
  fallback: Unit -> Exact<n, rules, state>) -> Exact<n, rules, state>:
  match found:
    case None{}: fallback(Unit{})
    case Some{Cached{+saved, count, exact}}:
      validate(n, rules, state, saved, count, exact, State.same(saved, state),
        {==}, fallback)

def query(+n: Nat, +rules: R.Rules, +state: R.State, memo: Memo(n, rules)) -> Exact<n, rules, state>:
  match n state memo:
    case 0n R.Rejected{} _: Exact{0n, {==}}
    case 0n R.Live{a, b, c, d, e} _: Exact{C.size(R.accepts(R.Live{a, b, c, d, e})), {==}}
    case 1n+k R.Rejected{} _: Exact{0n, {==}}
    case 1n+k R.Live{a, b, c, d, e} Level{+here, down}:
      +state = {R.Live{a, b, c, d, e} : R.State}
      read_count(1n+k, rules, state, read(1n+k, rules, here, Key.key(rules, state)),
        _ => certify_built(1n+k, rules, state, compile(1n+k, rules, state, Level{here, down})))

def exact_count(-n: Nat, -rules: R.Rules, -state: R.State, result: Exact<n, rules, state>) -> Nat:
  Exact{count, proof} = result
  count

def count(+n: Nat, +rules: R.Rules, +state: R.State, memo: Memo(n, rules)) -> Nat:
  exact_count(n, rules, state, query(n, rules, state, memo))

def rank_into(+n: Nat, +rules: R.Rules, +state: R.State, cache: Memo(n, rules), word: Word(n)) -> Maybe<&2, Nat>:
  match n cache word:
    case 0n Unit{} WNil{}: C.leaf_rank(R.accepts(state))
    case 1n+k Level{here, down} WCon{False{}, tail}:
      rank_into(k, rules, R.step(rules, k, state, False{}), down, tail)
    case 1n+k Level{here, +down} WCon{True{}, tail}:
      C.offset(count(k, rules, R.step(rules, k, state, False{}), down),
        rank_into(k, rules, R.step(rules, k, state, True{}), down, tail))

def select_into(+n: Nat, +rules: R.Rules, +state: R.State, cache: Memo(n, rules), id: Nat) -> Maybe<&2, Word(n)>:
  match n cache:
    case 0n Unit{}: C.leaf_select(R.accepts(state), id)
    case 1n+k Level{here, +down}:
      +zero = R.step(rules, k, state, False{})
      C.select_branch(k, C.route(count(k, rules, zero, down), id),
        i => select_into(k, rules, zero, down, i),
        i => select_into(k, rules, R.step(rules, k, state, True{}), down, i))

type Codec<-key: Catalog.Key> is Data:
  Codec{built: Built<Catalog.width(key), R.rules(key), R.initial(key)>}

def build(+key: Catalog.Key) -> Codec<key>:
  +n = Catalog.width(key)
  +rules = R.rules(key)
  Codec{compile(n, rules, R.initial(key), empty(n, rules))}

def size(+key: Catalog.Key, codec: Codec<key>) -> Nat:
  Codec{built} = codec
  count_of(Catalog.width(key), R.rules(key), R.initial(key), built)

def encode(+key: Catalog.Key, codec: Codec<key>, word: Catalog.Board(key)) -> Maybe<&2, Nat>:
  Codec{Built{memo, count, exact}} = codec
  rank_into(Catalog.width(key), R.rules(key), R.initial(key), memo, word)

def decode(+key: Catalog.Key, codec: Codec<key>, id: Nat) -> Maybe<&2, Catalog.Board(key)>:
  Codec{Built{memo, count, exact}} = codec
  select_into(Catalog.width(key), R.rules(key), R.initial(key), memo, id)
