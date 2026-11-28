# A native query image built bottom-up from exact residual suffix counts.
# Address zero rejects and address one accepts the empty suffix.
import Base
import ./BoardCodec.bend as C
import ./CodecCatalog.bend as Catalog
import ./CodecMass.bend as M
import ./CodecMemo.bend as Keys
import ./CodecResidual.bend as R
import ../Proofs/CodecStateSame.bend as State

def radix() -> Nat:
  16777216n

def join_links(+base: Nat, zero: Nat, one: Nat) -> Nat:
  Nat.add(Nat.mul(one, base), zero)

type Slot is Data:
  Slot{first: Nat, links: Nat}

type Link is Data:
  Link{count: Nat, at: Nat}

type Binding is Data:
  Binding{state: R.State, link: Link}

def AddressMap() -> Data:
  Map<&2, Maybe<&2, Binding>>

def addresses() -> AddressMap():
  Map.new(&2, Maybe<&2, Binding>)

def dead() -> Link:
  Link{0n, 0n}

def terminal(accept: Bool) -> Link:
  match accept:
    case False{}: dead()
    case True{}: Link{1n, 1n}

def accepted_link(exact: Bool, link: Link) -> Maybe<&2, Link>:
  match exact:
    case False{}: None{}
    case True{}: Some{link}

def lookup_link(state: R.State, found: Maybe<&2, Binding>) -> Maybe<&2, Link>:
  match found:
    case None{}: None{}
    case Some{Binding{saved, link}}: accepted_link(State.same(saved, state), link)

def child(n: Nat, rules: R.Rules, +state: R.State, previous: AddressMap()) -> Maybe<&2, Link>:
  match n state:
    case _ R.Rejected{}: Some{dead()}
    case 0n live: Some{terminal(R.accepts(live))}
    case 1n+k live:
      lookup_link(live, Keys.peek(Binding, previous, Keys.key(rules, live)))

type Pool is Type:
  Pool{table: Array<Slot>, next: Nat, limit: Nat}

type Work is Type:
  Work{pool: Pool, current: AddressMap()}

def address_leaf(code: String, state: R.State, link: Link, pool: Pool) -> Work:
  Work{pool, MLeaf{code, Some{Binding{state, link}}}}

def write_node(code: String, state: R.State, count: Nat, zero_count: Nat, zero: Nat, one: Nat, pool: Pool) -> Work:
  Pool{table, +next, limit} = pool
  changed = Array.set(Slot, table, U32.from_nat(next), Slot{zero_count, join_links(radix(), zero, one)})
  address_leaf(code, state, Link{count, next}, Pool{changed, 1n+next, limit})

def write_if(ready: Bool, code: String, state: R.State, count: Nat, zero_count: Nat, zero: Nat, one: Nat, pool: Pool) ->
  Maybe<&1, Work>:
  match ready:
    case False{}: None{}
    case True{}: Some{write_node(code, state, count, zero_count, zero, one, pool)}

def store_checked(sums: Bool, code: String, state: R.State, count: Nat, zero_count: Nat, +zero: Nat, +one: Nat, pool: Pool) ->
  Maybe<&1, Work>:
  Pool{table, +next, +limit} = pool
  +fits = Bool.and(Nat.is_lt(next, limit), Bool.and(Nat.is_lt(zero, next), Nat.is_lt(one, next)))
  write_if(Bool.and(sums, fits), code, state, count, zero_count, zero, one, Pool{table, next, limit})

def join_checked(code: String, state: R.State, +count: Nat, zero: Maybe<&2, Link>, one: Maybe<&2, Link>, pool: Pool) ->
  Maybe<&1, Work>:
  match zero one:
    case Some{Link{+first, z}} Some{Link{second, o}}:
      store_checked(Nat.is_eq(count, Nat.add(first, second)), code, state, count, first, z, o, pool)
    case _ _: None{}

def pack_entry(+k: Nat, +rules: R.Rules, +previous: AddressMap(), code: String, +state: R.State, count: Nat, pool: Pool) ->
  Maybe<&1, Work>:
  match count:
    case 0n: Some{address_leaf(code, state, dead(), pool)}
    case 1n+c:
      join_checked(code, state, 1n+c,
        child(k, rules, R.step(rules, k, state, False{}), previous),
        child(k, rules, R.step(rules, k, state, True{}), previous), pool)

def join_maps(pos: Nat, lo: AddressMap(), right: Maybe<&1, Work>) -> Maybe<&1, Work>:
  match right:
    case None{}: None{}
    case Some{Work{pool, hi}}: Some{Work{pool, MNode{pos, lo, hi}}}

def after_low(pos: Nat, left: Maybe<&1, Work>, pack_hi: Pool -> Maybe<&1, Work>) -> Maybe<&1, Work>:
  match left:
    case None{}: None{}
    case Some{Work{pool, lo}}: join_maps(pos, lo, pack_hi(pool))

def pack_entries(+k: Nat, +rules: R.Rules, +previous: AddressMap(), entries: M.Entries(1n+k, rules), pool: Pool) ->
  Maybe<&1, Work>:
  match entries:
    case MTip{}: Some{Work{pool, addresses()}}
    case MLeaf{code, None{}}: None{}
    case MLeaf{code, Some{M.Cached{state, count, exact}}}:
      pack_entry(k, rules, previous, code, state, count, pool)
    case MNode{pos, lo, hi}:
      after_low(pos, pack_entries(k, rules, previous, lo, pool), rest => pack_entries(k, rules, previous, hi, rest))

def pack_level(+k: Nat, +rules: R.Rules, entries: M.Entries(1n+k, rules), previous: Maybe<&1, Work>) -> Maybe<&1, Work>:
  match previous:
    case None{}: None{}
    case Some{Work{pool, lower}}: pack_entries(k, rules, lower, entries, pool)

def pack_levels(+n: Nat, +rules: R.Rules, memo: M.Memo(n, rules), pool: Pool) -> Maybe<&1, Work>:
  match n memo:
    case 0n Unit{}: Some{Work{pool, addresses()}}
    case 1n+k M.Level{here, down}: pack_level(k, rules, here, pack_levels(k, rules, down, pool))

def live_entries(-n: Nat, -rules: R.Rules, entries: M.Entries(n, rules)) -> Nat:
  match entries:
    case MTip{}: 0n
    case MLeaf{code, None{}}: 0n
    case MLeaf{code, Some{M.Cached{state, 0n, exact}}}: 0n
    case MLeaf{code, Some{M.Cached{state, 1n+c, exact}}}: 1n
    case MNode{pos, lo, hi}: Nat.add(live_entries(n, rules, lo), live_entries(n, rules, hi))

def live_nodes(+n: Nat, -rules: R.Rules, memo: M.Memo(n, rules)) -> Nat:
  match n memo:
    case 0n Unit{}: 0n
    case 1n+k M.Level{here, lower}:
      Nat.add(live_entries(1n+k, rules, here), live_nodes(k, rules, lower))

type Codec<-key: Catalog.Key> is Type:
  Codec{table: Array<Slot>, root: Nat, count: Nat, used: Nat}

def finish_root(-key: Catalog.Key, table: Array<Slot>, used: Nat, count: Nat, at: Nat, fits: Bool) -> Maybe<&1, Codec<key>>:
  match fits:
    case True{}: Some{Codec{table, at, count, used}}
    case False{}: None{}

def root_result(-key: Catalog.Key, table: Array<Slot>, used: Nat, +count: Nat, root: Maybe<&2, Link>) -> Maybe<&1, Codec<key>>:
  match root:
    case None{}: None{}
    case Some{Link{amount, at}}:
      finish_root(key, table, used, count, at, Nat.is_eq(count, amount))

def root_at(+key: Catalog.Key, count: Nat, built: Maybe<&1, Work>) -> Maybe<&1, Codec<key>>:
  match built:
    case None{}: None{}
    case Some{Work{Pool{table, used, limit}, addresses}}:
      root_result(key, table, Nat.sub(used, 2n), count, child(Catalog.width(key), R.rules(key), R.initial(key), addresses))

# The callers account for both sentinel addresses before sizing the array.
def slot_depth(capacity: Nat) -> Nat:
  1n+U32.log2(U32.from_nat(Nat.sub(capacity, 1n)))

def allocate(+key: Catalog.Key, memo: M.Memo(Catalog.width(key), R.rules(key)), count: Nat, +capacity: Nat, fits: Bool) ->
  Maybe<&1, Codec<key>>:
  match fits:
    case False{}: None{}
    case True{}:
      depth = slot_depth(capacity)
      root_at(key, count, pack_levels(Catalog.width(key), R.rules(key), memo, Pool{Array.new(Slot, depth, Slot{0n, 0n}), 2n, capacity}))

def pack(+key: Catalog.Key, codec: M.Codec<key>) -> Maybe<&1, Codec<key>>:
  M.Codec{M.Built{+memo, count, exact}} = codec
  +capacity = {2n+live_nodes(Catalog.width(key), R.rules(key), memo) : Nat}
  allocate(key, memo, count, capacity, Nat.is_le(capacity, radix()))

def build(+key: Catalog.Key) -> Maybe<&1, Codec<key>>:
  pack(key, M.build(key))

def size(-key: Catalog.Key, codec: Codec<key>) -> Codec<key> & Nat:
  Codec{table, root, +count, used} = codec
  (Codec{table, root, count, used}, count)

def nodes(-key: Catalog.Key, codec: Codec<key>) -> Codec<key> & Nat:
  Codec{table, root, count, +used} = codec
  (Codec{table, root, count, used}, used)

def rank_edge(-n: Nat, bit: Bool, word: Word(n), offset: Nat, slots: Array<Slot>, first: Nat, links: Nat,
  next: Nat -> Nat -> Array<Slot> -> Word(n) -> Array<Slot> & Maybe<&2, Nat>) -> Array<Slot> & Maybe<&2, Nat>:
  match bit:
    case False{}: next(Nat.mod(links, radix()), offset, slots, word)
    case True{}: next(Nat.div(links, radix()), Nat.add(offset, first), slots, word)

def rank_slot(-n: Nat, bit: Bool, word: Word(n), offset: Nat, read: Array<Slot> & Slot,
  next: Nat -> Nat -> Array<Slot> -> Word(n) -> Array<Slot> & Maybe<&2, Nat>) -> Array<Slot> & Maybe<&2, Nat>:
  (slots, Slot{first, links}) = read
  rank_edge(n, bit, word, offset, slots, first, links, next)

def rank_into(+n: Nat, +address: Nat, offset: Nat, slots: Array<Slot>, word: Word(n)) -> Array<Slot> & Maybe<&2, Nat>:
  match n address word:
    case 0n 1n WNil{}: (slots, Some{offset})
    case 0n _ WNil{}: (slots, None{})
    case 1n+k 0n _: (slots, None{})
    case 1n+k 1n _: (slots, None{})
    case 1n+k 2n+a WCon{bit, tail}:
      rank_slot(k, bit, tail, offset, Array.get(Slot, slots, U32.from_nat(2n+a)),
        at => base => table => rest => rank_into(k, at, base, table, rest))

def prepend_result(-n: Nat, bit: Bool, result: Array<Slot> & Maybe<&2, Word(n)>) -> Array<Slot> & Maybe<&2, Word(1n+n)>:
  (table, word) = result
  (table, C.prepend(n, bit, word))

def take_route(+n: Nat, route: C.Route, links: Nat, slots: Array<Slot>,
  next: Nat -> Nat -> Array<Slot> -> Array<Slot> & Maybe<&2, Word(n)>) -> Array<Slot> & Maybe<&2, Word(1n+n)>:
  match route:
    case C.GoZero{id}: prepend_result(n, False{}, next(Nat.mod(links, radix()), id, slots))
    case C.GoOne{id}: prepend_result(n, True{}, next(Nat.div(links, radix()), id, slots))

def select_slot(+n: Nat, id: Nat, read: Array<Slot> & Slot,
  next: Nat -> Nat -> Array<Slot> -> Array<Slot> & Maybe<&2, Word(n)>) -> Array<Slot> & Maybe<&2, Word(1n+n)>:
  (slots, Slot{first, links}) = read
  take_route(n, C.route(first, id), links, slots, next)

def select_into(+n: Nat, +address: Nat, id: Nat, slots: Array<Slot>) -> Array<Slot> & Maybe<&2, Word(n)>:
  match n address:
    case 0n 1n: (slots, C.leaf_select(True{}, id))
    case 0n _: (slots, None{})
    case 1n+k 0n: (slots, None{})
    case 1n+k 1n: (slots, None{})
    case 1n+k 2n+a:
      select_slot(k, id, Array.get(Slot, slots, U32.from_nat(2n+a)),
        at => index => table => select_into(k, at, index, table))

def encode_fin(-key: Catalog.Key, root: Nat, count: Nat, used: Nat, result: Array<Slot> & Maybe<&2, Nat>) ->
  Codec<key> & Maybe<&2, Nat>:
  (table, id) = result
  (Codec{table, root, count, used}, id)

def encode(+key: Catalog.Key, codec: Codec<key>, board: Catalog.Board(key)) -> Codec<key> & Maybe<&2, Nat>:
  Codec{table, +root, count, used} = codec
  encode_fin(key, root, count, used, rank_into(Catalog.width(key), root, 0n, table, board))

def decode_fin(-key: Catalog.Key, root: Nat, count: Nat, used: Nat, result: Array<Slot> & Maybe<&2, Catalog.Board(key)>) ->
  Codec<key> & Maybe<&2, Catalog.Board(key)>:
  (table, board) = result
  (Codec{table, root, count, used}, board)

def decode(+key: Catalog.Key, codec: Codec<key>, id: Nat) -> Codec<key> & Maybe<&2, Catalog.Board(key)>:
  Codec{table, +root, count, used} = codec
  decode_fin(key, root, count, used, select_into(Catalog.width(key), root, id, table))
