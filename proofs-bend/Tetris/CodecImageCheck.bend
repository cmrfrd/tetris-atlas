# Replay an existing packed image against the residual rules. Address zero
# must be verified even when the residual state has not yet rejected.
import Base
import ./BoardCodec.bend as C
import ./CodecCatalog.bend as Catalog
import ./CodecMass.bend as Mass
import ./CodecMemo.bend as Keys
import ./CodecPacked.bend as P
import ./CodecResidual.bend as R
import ../Proofs/CodecQuery.bend as Q
import ../Proofs/CodecStateSame.bend as State

type Seen<-n: Nat, -rules: R.Rules> is Data:
  Seen{at: Nat, measured: Mass.Entry<n, rules>}

def Entries(-n: Nat, -rules: R.Rules) -> Data:
  Map<&2, Maybe<&2, Seen<n, rules>>>

type Level<-n: Nat, -rules: R.Rules> is Data:
  Level{here: Entries(1n+n, rules), lower: Memo(n, rules)}

def Memo(n: Nat, -rules: R.Rules) -> Data:
  match n:
    case 0n: Unit
    case 1n+k: Level<k, rules>

def empty(n: Nat, -rules: R.Rules) -> Memo(n, rules):
  match n:
    case 0n: Unit{}
    case 1n+k: Level{Map.new(&2, Maybe<&2, Seen<1n+k, rules>>), empty(k, rules)}

type Replay is Type:
  Replay{table: Array<P.Slot>, end: Nat, limit: Nat, fuel: Nat}

type Checked<-n: Nat, -rules: R.Rules, -state: R.State> is Type:
  Checked{memo: Memo(n, rules), image: Replay, mass: Nat, proof: {mass == R.mass(n, rules, state) : Nat}}

def terminal_if(-n: Nat, -rules: R.Rules, -state: R.State, memo: Memo(n, rules), image: Replay,
  count: Nat, proof: {count == R.mass(n, rules, state) : Nat}, ready: Bool) -> Maybe<&1, Checked<n, rules, state>>:
  match ready:
    case True{}: Some{Checked{memo, image, count, proof}}
    case False{}: None{}

# A hit must identify the same residual and the same address.
def use_seen(-n: Nat, -rules: R.Rules, +state: R.State, +saved: R.State, count: Nat,
  proof: {count == R.mass(n, rules, saved) : Nat}, same: Bool, observed: {State.same(saved, state) == same : Bool},
  address_ok: Bool, memo: Memo(n, rules), image: Replay,
  miss: Replay -> Memo(n, rules) -> Maybe<&1, Checked<n, rules, state>>) -> Maybe<&1, Checked<n, rules, state>>:
  match same address_ok:
    case False{} _: miss(image, memo)
    case True{} False{}: None{}
    case True{} True{}:
      %State.sound(saved, state, observed) : Maybe<&1, Checked<n, rules, _>>
      Some{Checked{memo, image, count, proof}}

def checked_hit(-n: Nat, -rules: R.Rules, +state: R.State, address: Nat, seen: Maybe<&2, Seen<n, rules>>,
  memo: Memo(n, rules), image: Replay, miss: Replay -> Memo(n, rules) -> Maybe<&1, Checked<n, rules, state>>) ->
  Maybe<&1, Checked<n, rules, state>>:
  match seen:
    case None{}: miss(image, memo)
    case Some{Seen{at, Mass.Cached{+saved, count, exact}}}:
      use_seen(n, rules, state, saved, count, exact, State.same(saved, state), {==}, Nat.is_eq(at, address), memo, image, miss)

type Edges is Data:
  Edges{first: Nat, zero: Nat, one: Nat}

def deliver(-n: Nat, -rules: R.Rules, -state: R.State, valid: Bool, image: Replay, edges: Edges,
  next: Replay -> Edges -> Maybe<&1, Checked<n, rules, state>>) -> Maybe<&1, Checked<n, rules, state>>:
  match valid:
    case False{}: None{}
    case True{}: next(image, edges)

def earlier_links(-n: Nat, -rules: R.Rules, -state: R.State, +address: Nat, first: Nat, image: Replay, split: Nat & Nat,
  next: Replay -> Edges -> Maybe<&1, Checked<n, rules, state>>) -> Maybe<&1, Checked<n, rules, state>>:
  (+one, +zero) = split
  deliver(n, rules, state, Bool.and(Nat.is_lt(zero, address), Nat.is_lt(one, address)), image, Edges{first, zero, one}, next)

def read_slot(-n: Nat, -rules: R.Rules, -state: R.State, address: Nat, end: Nat, limit: Nat, fuel: Nat,
  read: Array<P.Slot> & P.Slot, next: Replay -> Edges -> Maybe<&1, Checked<n, rules, state>>) ->
  Maybe<&1, Checked<n, rules, state>>:
  (table, P.Slot{first, links}) = read
  earlier_links(n, rules, state, address, first, Replay{table, end, limit, fuel}, Nat.divmod(links, P.radix()), next)

def read_at(-n: Nat, -rules: R.Rules, -state: R.State, valid: Bool, +address: Nat, table: Array<P.Slot>, end: Nat,
  limit: Nat, fuel: Nat, next: Replay -> Edges -> Maybe<&1, Checked<n, rules, state>>) ->
  Maybe<&1, Checked<n, rules, state>>:
  match valid:
    case False{}: None{}
    case True{}: read_slot(n, rules, state, address, end, limit, fuel, Array.get(P.Slot, table, U32.from_nat(address)), next)

def load(-n: Nat, -rules: R.Rules, -state: R.State, +address: Nat, image: Replay,
  next: Replay -> Edges -> Maybe<&1, Checked<n, rules, state>>) -> Maybe<&1, Checked<n, rules, state>>:
  match address image:
    case _ Replay{table, end, limit, 0n}: None{}
    case 0n Replay{table, end, limit, 1n+fuel}: next(Replay{table, end, limit, fuel}, Edges{0n, 0n, 0n})
    case 1n Replay{table, end, limit, 1n+fuel}: None{}
    case 2n+k Replay{table, +end, limit, 1n+fuel}:
      read_at(n, rules, state, Nat.is_lt(2n+k, end), 2n+k, table, end, limit, fuel, next)

def seal(-n: Nat, rules: R.Rules, +state: R.State, at: Nat, +count: Nat,
  +exact: {count == R.mass(1n+n, rules, state) : Nat}, here: Entries(1n+n, rules), lower: Memo(n, rules),
  image: Replay, ok: Bool) -> Maybe<&1, Checked<1n+n, rules, state>>:
  match ok:
    case False{}: None{}
    case True{}:
      added = Map.set(&2, Maybe<&2, Seen<1n+n, rules>>, here, Keys.key(rules, state),
        Some{Seen{at, Mass.Cached{state, count, exact}}})
      Some{Checked{Level{added, lower}, image, count, exact}}

def sum_if(+n: Nat, +rules: R.Rules, +a: U32, +b: U32, +c: U32, +d: U32, +e: U32,
  +at: Nat, shown: Nat, +left: Nat, +right: Nat,
  left_ok: {left == R.mass(n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})) : Nat},
  right_ok: {right == R.mass(n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})) : Nat},
  here: Entries(1n+n, rules), lower: Memo(n, rules), image: Replay, fits: Bool) ->
  Maybe<&1, Checked<1n+n, rules, R.Live{a, b, c, d, e}>>:
  match fits:
    case False{}: None{}
    case True{}:
      +state = {R.Live{a, b, c, d, e} : R.State}
      +total = Nat.add(left, right)
      +exact = Q.sum_exact(left, right, R.mass(n, rules, R.step(rules, n, state, False{})),
        R.mass(n, rules, R.step(rules, n, state, True{})), left_ok, right_ok)
      +tag_ok = Bool.not(Bool.xor(Nat.is_eq(at, 0n), Nat.is_eq(total, 0n)))
      seal(n, rules, state, at, total, exact, here, lower, image, Bool.and(tag_ok, Nat.is_eq(shown, left)))

def sum_fork(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32,
  at: Nat, shown: Nat, +left: Nat,
  left_ok: {left == R.mass(n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})) : Nat},
  here: Entries(1n+n, rules),
  result: Maybe<&1, Checked<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>>) ->
  Maybe<&1, Checked<1n+n, rules, R.Live{a, b, c, d, e}>>:
  match result:
    case None{}: None{}
    case Some{Checked{lower, Replay{table, end, +limit, fuel}, +right, right_ok}}:
      +fits = Bool.and(Nat.is_le(right, limit), Nat.is_le(left, Nat.sub(limit, right)))
      sum_if(n, rules, a, b, c, d, e, at, shown, left, right, left_ok, right_ok,
        here, lower, Replay{table, end, limit, fuel}, fits)

def after_zero(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32,
  at: Nat, shown: Nat, here: Entries(1n+n, rules),
  zero: Maybe<&1, Checked<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})>>,
  one: Replay -> Memo(n, rules) -> Maybe<&1, Checked<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>>) ->
  Maybe<&1, Checked<1n+n, rules, R.Live{a, b, c, d, e}>>:
  match zero:
    case None{}: None{}
    case Some{Checked{lower, image, left, left_ok}}:
      sum_fork(n, rules, a, b, c, d, e, at, shown, left, left_ok, here, one(image, lower))

def verify_fork(+n: Nat, +rules: R.Rules, a: U32, b: U32, c: U32, d: U32, e: U32, +at: Nat, edges: Edges, memo: Memo(1n+n, rules),
  image: Replay,
  left: Nat -> Replay -> Memo(n, rules) -> Maybe<&1, Checked<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, False{})>>,
  right: Nat -> Replay -> Memo(n, rules) -> Maybe<&1, Checked<n, rules, R.step(rules, n, R.Live{a, b, c, d, e}, True{})>>) ->
  Maybe<&1, Checked<1n+n, rules, R.Live{a, b, c, d, e}>>:
  Edges{shown, zero, one} = edges
  Level{here, lower} = memo
  after_zero(n, rules, a, b, c, d, e, at, shown, here, left(zero, image, lower),
    table => cache => right(one, table, cache))

def replay(+n: Nat, +rules: R.Rules, +state: R.State, +at: Nat, image: Replay, memo: Memo(n, rules)) ->
  Maybe<&1, Checked<n, rules, state>>:
  match n state:
    case 0n R.Rejected{}:
      terminal_if(0n, rules, R.Rejected{}, memo, image, 0n, {==}, Nat.is_eq(at, 0n))
    case 0n R.Live{+a, +b, +c, +d, +e}:
      +state = {R.Live{a, b, c, d, e} : R.State}
      +count = C.size(R.accepts(state))
      terminal_if(0n, rules, state, memo, image, count, {==}, Nat.is_eq(at, count))
    case 1n+k R.Rejected{}:
      terminal_if(1n+k, rules, R.Rejected{}, memo, image, 0n, {==}, Nat.is_eq(at, 0n))
    case 1n+k R.Live{+a, +b, +c, +d, +e}:
      Level{+here, lower} = memo
      +state = {R.Live{a, b, c, d, e} : R.State}
      checked_hit(1n+k, rules, state, at, Keys.peek(Seen<1n+k, rules>, here, Keys.key(rules, state)), Level{here, lower}, image,
        input => cached =>
          load(1n+k, rules, state, at, input, table => edges =>
            verify_fork(k, rules, a, b, c, d, e, at, edges, cached, table,
              addr => current => down => replay(k, rules, R.step(rules, k, state, False{}), addr, current, down),
              addr => current => down => replay(k, rules, R.step(rules, k, state, True{}), addr, current, down))))

type Verified<-key: Catalog.Key> is Type:
  Verified{table: Array<P.Slot>, root: Nat, count: Nat, used: Nat, visited: Nat,
    exact: {count == R.mass(Catalog.width(key), R.rules(key), R.initial(key)) : Nat}}

def accept_root(-key: Catalog.Key, table: Array<P.Slot>, root: Nat, count: Nat, used: Nat, visited: Nat,
  proof: {count == R.mass(Catalog.width(key), R.rules(key), R.initial(key)) : Nat}, matches: Bool) -> Maybe<&1, Verified<key>>:
  match matches:
    case False{}: None{}
    case True{}: Some{Verified{table, root, count, used, visited, proof}}

def finish(+key: Catalog.Key, root: Nat, used: Nat, +credits: Nat,
  result: Maybe<&1, Checked<Catalog.width(key), R.rules(key), R.initial(key)>>) -> Maybe<&1, Verified<key>>:
  match result:
    case None{}: None{}
    case Some{Checked{memo, Replay{table, end, limit, remaining}, +count, exact}}:
      accept_root(key, table, root, count, used, Nat.sub(credits, remaining), exact, Nat.is_eq(count, limit))

def launch(+key: Catalog.Key, table: Array<P.Slot>, +root: Nat, count: Nat, +used: Nat, +credits: Nat, allowed: Bool) ->
  Maybe<&1, Verified<key>>:
  match allowed:
    case False{}: None{}
    case True{}:
      +n = Catalog.width(key)
      +rules = R.rules(key)
      finish(key, root, used, credits,
        replay(n, rules, R.initial(key), root, Replay{table, 2n+used, count, credits}, empty(n, rules)))

def open_image(+key: Catalog.Key, root: Nat, count: Nat, +used: Nat, credits: Nat, measured: Array<P.Slot> & U32) ->
  Maybe<&1, Verified<key>>:
  (table, slots) = measured
  +room = U32.to_nat(slots)
  launch(key, table, root, count, used, credits,
    Bool.and(Catalog.valid(key), Bool.and(Nat.is_le(used, 16777214n), Bool.and(Nat.is_le(2n, room), Nat.is_le(used, Nat.sub(room, 2n))))))

def verify(+key: Catalog.Key, codec: P.Codec<key>, credits: Nat) -> Maybe<&1, Verified<key>>:
  P.Codec{table, root, count, used} = codec
  open_image(key, root, count, used, credits, Array.size(P.Slot, table))

def codec(-key: Catalog.Key, verified: Verified<key>) -> P.Codec<key>:
  Verified{table, root, count, used, visited, exact} = verified
  P.Codec{table, root, count, used}
