import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/FamilyCache.bend as C
import ../Tetris/FamilyStream.bend as R
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./Policy.bend as Logic
import ./EveryMove.bend as Every
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./FamilyCache.bend as Cache
import ./FamilyCacheArray.bend as Buckets

# 08. Online policies and entry
#
# A snapshot names one immutable landing predicate for the entire bag.
# A table read must return that very table. Neither hashing nor the
# diagnostic counters and digest have a role in the win predicate.

def test(tree: U.Tree<U32>, rank: Maybe<&2, U32>) -> Bool:
  match rank:
    case None{}: False{}
    case Some{r}: Pair.snd(Array<U32>, Bool, R.has(U.build(U32, tree), r))

def member(tree: U.Tree<U32>, board: G.Board) -> Bool:
  test(tree, R.key(board))

def Won(~tree: U.Tree<U32>, n: Nat, state: G.State) -> Data:
  Cache.Won(~(b => member(tree, b)), n, state)

def Trusted(~tree: U.Tree<U32>, table: Array<C.Cache>) -> Data:
  Buckets.Trust(~(b => member(tree, b)), table)

# An elimination rule for the two possible cursor results. The returned
# array belongs to the continuation. It is never duplicated in the proof.
def Covered(~tree: U.Tree<U32>, -Q: Type, -cursor: R.Walk) -> Type:
  @-Post: (R.Walk -> Type) -> Post(R.Failed{}) ->
    (@+snapshot: U.Tree<C.Cache> -> @+moves: +List<U32> -> @+stats: R.Stats ->
      Trusted(~tree, U.build(C.Cache, snapshot)) -> Q -> Post(R.Live{U.build(U32, tree), U.build(C.Cache, snapshot), moves, stats})) ->
    Post(cursor)

def failed(~tree: U.Tree<U32>, -Q: Type) -> Covered(~tree, Q, R.Failed{}):
  Post => no => yes => no

def live(~tree: U.Tree<U32>, -Q: Type, +snapshot: U.Tree<C.Cache>, +moves: +List<U32>, +stats: R.Stats,
  trusted: Trusted(~tree, U.build(C.Cache, snapshot)), claim: Q) ->
  Covered(~tree, Q, R.Live{U.build(U32, tree), U.build(C.Cache, snapshot), moves, stats}):
  Post => no => yes => yes(snapshot, moves, stats, trusted, claim)

def lift(~tree: U.Tree<U32>, -Q: Type, -V: Type, -cursor: R.Walk,
  given: Covered(~tree, Q, cursor), build: Q -> V) -> Covered(~tree, V, cursor):
  given(c => Covered(~tree, V, c), failed(~tree, V), +cache => +moves => +stats => trusted => q =>
    live(~tree, V, cache, moves, stats, trusted, build(q)))

def trust_equal(~tree: U.Tree<U32>, -before: Array<C.Cache>, -after: Array<C.Cache>,
  same: {before == after : Array<C.Cache>}, valid: Trusted(~tree, before)) -> Trusted(~tree, after):
  %same : Trusted(~tree, _)
  valid

def restore(~tree: U.Tree<U32>, -Q: Type, -cache: Array<C.Cache>, +moves: +List<U32>, +stats: R.Stats,
  trusted: Trusted(~tree, cache), claim: Q, view: U.Snapshot(C.Cache, cache)) ->
  Covered(~tree, Q, R.Live{U.build(U32, tree), cache, moves, stats}):
  (+snapshot, +same) = view
  %same : Covered(~tree, Q, R.Live{U.build(U32, tree), _, moves, stats})
  live(~tree, Q, snapshot, moves, stats,
    trust_equal(~tree, cache, U.build(C.Cache, snapshot), Equal.sym(Array<C.Cache>, U.build(C.Cache, snapshot), cache, same), trusted), claim)

def saved(~tree: U.Tree<U32>, +index: U32, +depth: Nat, +state: G.State, +snap: U.Tree<C.Cache>,
  +moves: +List<U32>, stats: R.Stats, trusted: Trusted(~tree, U.build(C.Cache, snap)),
  +won: Won(~tree, depth, state)) ->
  Covered(~tree, Won(~tree, depth, state),
    R.save(index, depth, state, R.Live{U.build(U32, tree), U.build(C.Cache, snap), moves, stats})):
  R.Stats{+p,+e,+l,+n,+h} = stats
  grown = C.remember(Array.get(C.Cache, U.build(C.Cache, snap), index), index, depth, state)
  restore(~tree, Won(~tree, depth, state), grown, moves, R.Stats{U32.inc(p),e,l,n,h},
    Buckets.family_cache_array_remember(~(b => member(tree, b)), U.build(C.Cache, snap),
      index, depth, state, trusted, won), won, U.snapshot(C.Cache, grown))

def save(~tree: U.Tree<U32>, +index: U32, +depth: Nat, +state: G.State, -cursor: R.Walk,
  done: Covered(~tree, Won(~tree, depth, state), cursor)) ->
  Covered(~tree, Won(~tree, depth, state), R.save(index, depth, state, cursor)):
  done(c => Covered(~tree, Won(~tree, depth, state), R.save(index, depth, state, c)),
    failed(~tree, Won(~tree, depth, state)), +snap => +moves => +stats => trusted => won =>
      saved(~tree, index, depth, state, snap, moves, stats, trusted, won))

def cursor(~tree: U.Tree<U32>, cache: U.Tree<C.Cache>, moves: +List<U32>, stats: R.Stats) -> R.Walk:
  R.Live{U.build(U32, tree), U.build(C.Cache, cache), moves, stats}

def landed(~tree: U.Tree<U32>, -Q: Type, ok: Bool, +cache: U.Tree<C.Cache>, +moves: +List<U32>,
  +stats: R.Stats, trusted: Trusted(~tree, U.build(C.Cache, cache)), claim: {ok == True{} : Bool} -> Q) ->
  Covered(~tree, Q, R.landed((U.build(U32, tree), ok), U.build(C.Cache, cache), moves, stats)):
  match ok stats:
    case False{} _: failed(~tree, Q)
    case True{} R.Stats{p,e,l,n,h}: live(~tree, Q, cache, moves, R.Stats{p,e,U32.inc(l),n,h}, trusted, claim({==}))

def read(~tree: U.Tree<U32>, -Q: Type, +rank: U32, +cache: U.Tree<C.Cache>, +moves: +List<U32>,
  +stats: R.Stats, trusted: Trusted(~tree, U.build(C.Cache, cache)), claim: {test(tree, Some{rank}) == True{} : Bool} -> Q,
  found: U.ReadAt(U32, U.build(U32, tree), Update.extent(U32, U.build(U32, tree)), U32.shrn(rank, 5n))) ->
  Covered(~tree, Q, R.landed(R.has(U.build(U32, tree), rank), U.build(C.Cache, cache), moves, stats)):
  (+word, (+seen, _)) = found
  -table = U.build(U32, tree)
  -index = U32.shrn(rank, 5n)
  -pair = Array.get(U32, table, index)
  -check = U32.is_ne(U32.and(word, R.bit(rank)), 0)
  %Equal.sym(Array<U32> & U32, pair, (table, word), seen) :
    Covered(~tree, Q, R.landed(R.flagged(_, rank), U.build(C.Cache, cache), moves, stats))
  landed(~tree, Q, U32.is_ne(U32.and(word, R.bit(rank)), 0), cache, moves, stats, trusted, yes =>
    claim(Equal.trans(Bool, test(tree, Some{rank}), check, True{},
      Equal.cong(Array<U32> & U32, Bool, item => Pair.snd(Array<U32>, Bool, R.flagged(item, rank)),
        pair, (table, word), seen), yes)))

# All leaves must explicitly be valid states with mask zero. Successful
# reads prove membership, regardless of the choice of bitset contents.
def finish(~tree: U.Tree<U32>, +board: G.Board, +mask: U32, +rank: Maybe<&2, U32>, valid: Bool,
  +cache: U.Tree<C.Cache>, +moves: +List<U32>, +stats: R.Stats, trusted: Trusted(~tree, U.build(C.Cache, cache)),
  key: {R.key(board) == rank : Maybe<&2, U32>},
  check: {Bool.and(P.node_valid(G.State{board, mask}), U32.is_zero(mask)) == valid : Bool}) ->
  Covered(~tree, Won(~tree, 0n, G.State{board, mask}), R.finish(rank, valid, cursor(~tree, cache, moves, stats))):
  match rank valid:
    case Some{+r} True{}:
      +state = {G.State{board, mask} : G.State}
      +live = P.node_valid(state)
      +zero = U32.is_zero(mask)
      +good = {check : {Bool.and(live, zero) == True{} : Bool}}
      read(~tree, Won(~tree, 0n, state), r, cache, moves, stats, trusted,
        yes => Logic.and_intro(live, Bool.and(zero, member(tree, board)),
          Equality.and_left(live, zero, good),
          Logic.and_intro(zero, member(tree, board), Equality.and_right(live, zero, good),
            Equal.trans(Bool, member(tree, board), test(tree, Some{r}), True{},
              Equal.cong(Maybe<&2, U32>, Bool, k => test(tree, k), R.key(board), Some{r}, key), yes))),
        U.native_read_at_known_size(U32, U.build(U32, tree), Update.extent(U32, U.build(U32, tree)),
          U32.shrn(r, 5n), U.size_matches(U32, U.build(U32, tree))))
    case Some{r} False{}: failed(~tree, Won(~tree, 0n, G.State{board, mask}))
    case None{} _: failed(~tree, Won(~tree, 0n, G.State{board, mask}))

def Children(~tree: U.Tree<U32>, +n: Nat) -> Type:
  @+state: G.State -> @+cache: U.Tree<C.Cache> -> @+moves: +List<U32> -> @+stats: R.Stats ->
    Trusted(~tree, U.build(C.Cache, cache)) ->
      Covered(~tree, Won(~tree, n, state), R.walk(n, state, cursor(~tree, cache, moves, stats)))

def child(+n: Nat) -> G.State -> R.Walk -> R.Walk:
  s => c => R.walk(n, s, c)

def Draw(~tree: U.Tree<U32>, +n: Nat, drawn: Maybe<&2, G.Turn>) -> Data:
  Cache.Draw(~(b => member(tree, b)), n, drawn)

# The decoder need not be trusted. The actual decoded move must succeed
# in Game.play, and the very same successor must pass the smaller call.
def follow(~tree: U.Tree<U32>, -Q: Type, +n: Nat, +turn: G.Turn, +move: P.AtlasMove,
  outcome: G.Outcome, played: {P.play_move(turn, move) == outcome : G.Outcome},
  +cache: U.Tree<C.Cache>, +moves: +List<U32>, stats: R.Stats,
  trusted: Trusted(~tree, U.build(C.Cache, cache)), prior: Q, recurse: Children(~tree, n)) ->
  Covered(~tree, Draw(~tree, n, Some{turn}) & Q,
    R.follow(outcome, cursor(~tree, cache, moves, stats), child(n))):
  match outcome stats:
    case G.Invalid{} _: failed(~tree, Draw(~tree, n, Some{turn}) & Q)
    case G.TopOut{} _: failed(~tree, Draw(~tree, n, Some{turn}) & Q)
    case G.Played{+next, +lines} R.Stats{+p,+e,+l,+k,+h}:
      +count = U32.from_nat(lines)
      +after = {R.Stats{p, U32.inc(e), l, U32.add(k, count), R.digest(h, next, count)} : R.Stats}
      lift(~tree, Won(~tree, n, next), Draw(~tree, n, Some{turn}) & Q,
        R.walk(n, next, cursor(~tree, cache, moves, after)), recurse(next, cache, moves, after, trusted),
        won => (Every.hit_lift(~F.every_move, ~F.every_move, ~(b => member(tree, b)), ~Every.every_lists,
          n, turn, (move, next, lines, played, won), +s => w => w), prior))

def from_live(~tree: U.Tree<U32>, -Q: Type, +n: Nat, drawn: Maybe<&2, G.Turn>, +cache: U.Tree<C.Cache>,
  +moves: +List<U32>, +stats: R.Stats, trusted: Trusted(~tree, U.build(C.Cache, cache)), prior: Q,
  recurse: Children(~tree, n)) ->
  Covered(~tree, Draw(~tree, n, drawn) & Q, R.step(drawn, cursor(~tree, cache, moves, stats), child(n))):
  match drawn moves:
    case None{} +rest:
      live(~tree, Draw(~tree, n, None{}) & Q, cache, rest, stats, trusted,
        (Every.known_true(~F.every_move, ~(b => member(tree, b)), n), prior))
    case Some{G.Turn{+board, +mask, +piece}} Con{+code, +rest}:
      +turn = {G.Turn{board, mask, piece} : G.Turn}
      +move = R.decode(piece, code)
      follow(~tree, Q, n, turn, move, P.play_move(turn, move), {==}, cache, rest, stats, trusted, prior, recurse)
    case Some{+turn} Nil{}: failed(~tree, Draw(~tree, n, Some{turn}) & Q)

def from_failed(~tree: U.Tree<U32>, -Q: Type, +n: Nat, drawn: Maybe<&2, G.Turn>) ->
  Covered(~tree, Draw(~tree, n, drawn) & Q, R.step(drawn, R.Failed{}, child(n))):
  match drawn:
    case None{}: failed(~tree, Draw(~tree, n, None{}) & Q)
    case Some{G.Turn{+b,+mask,+piece}}: failed(~tree, Draw(~tree, n, Some{G.Turn{b,mask,piece}}) & Q)

def step(~tree: U.Tree<U32>, -Q: Type, +n: Nat, +drawn: Maybe<&2, G.Turn>, -at: R.Walk,
  before: Covered(~tree, Q, at), recurse: Children(~tree, n)) ->
  Covered(~tree, Draw(~tree, n, drawn) & Q, R.step(drawn, at, child(n))):
  before(c => Covered(~tree, Draw(~tree, n, drawn) & Q, R.step(drawn, c, child(n))),
    from_failed(~tree, Q, n, drawn), +cache => +moves => +stats => trusted => prior =>
      from_live(~tree, Q, n, drawn, cache, moves, stats, trusted, prior, recurse))

def expand(+n: Nat, +state: G.State, start: R.Walk) -> R.Walk:
  i = R.step(G.draw(state, G.I{}), start, child(n))
  j = R.step(G.draw(state, G.J{}), i, child(n))
  l = R.step(G.draw(state, G.L{}), j, child(n))
  o = R.step(G.draw(state, G.O{}), l, child(n))
  s = R.step(G.draw(state, G.S{}), o, child(n))
  t = R.step(G.draw(state, G.T{}), s, child(n))
  R.step(G.draw(state, G.Z{}), t, child(n))

def Replies(~tree: U.Tree<U32>, +n: Nat, +state: G.State) -> Type:
  Cache.Replies(~(b => member(tree, b)), n, state)

def branch(~tree: U.Tree<U32>, +n: Nat, +state: G.State, +index: U32, +cache: U.Tree<C.Cache>,
  +moves: +List<U32>, +stats: R.Stats, trusted: Trusted(~tree, U.build(C.Cache, cache)),
  found: Bool, valid: Bool, hit: {found == True{} : Bool} -> Won(~tree, 1n+n, state),
  node: {P.node_valid(state) == valid : Bool},
  all: Covered(~tree, Replies(~tree, n, state), expand(n, state, cursor(~tree, cache, moves, stats)))) ->
  Covered(~tree, Won(~tree, 1n+n, state),
    R.branch(found, valid, index, 1n+n, state, cursor(~tree, cache, moves, stats), expand(n, state))):
  match found valid:
    case True{} _: live(~tree, Won(~tree, 1n+n, state), cache, moves, stats, trusted, hit({==}))
    case False{} False{}: failed(~tree, Won(~tree, 1n+n, state))
    case False{} True{}:
      -after = expand(n, state, cursor(~tree, cache, moves, stats))
      save(~tree, index, 1n+n, state, after,
        lift(~tree, Replies(~tree, n, state), Won(~tree, 1n+n, state), after, all,
          replies => Cache.assemble(~(b => member(tree, b)), n, state, node, replies)))

def lookup(~tree: U.Tree<U32>, +n: Nat, +state: G.State, +index: U32, +cache: U.Tree<C.Cache>,
  +moves: +List<U32>, +stats: R.Stats, +trusted: Trusted(~tree, U.build(C.Cache, cache)),
  readout: U.ReadAt(C.Cache, U.build(C.Cache, cache), Update.extent(C.Cache, U.build(C.Cache, cache)), index),
  all: Covered(~tree, Replies(~tree, n, state), expand(n, state, cursor(~tree, cache, moves, stats)))) ->
  Covered(~tree, Won(~tree, 1n+n, state),
    R.lookup(Array.get(C.Cache, U.build(C.Cache, cache), index), index, 1n+n, state,
      U.build(U32, tree), moves, stats, expand(n, state))):
  (+items, (+seen, _)) = readout
  -table = U.build(C.Cache, cache)
  -pair = Array.get(C.Cache, table, index)
  %Equal.sym(Array<C.Cache> & C.Cache, pair, (table, items), seen) :
    Covered(~tree, Won(~tree, 1n+n, state),
      R.lookup(_, index, 1n+n, state, U.build(U32, tree), moves, stats, expand(n, state)))
  branch(~tree, n, state, index, cache, moves, stats, trusted, C.hit(items, 1n+n, state), P.node_valid(state),
    yes => Buckets.family_cache_array_hit(~(b => member(tree, b)), U.build(C.Cache, cache), index,
      1n+n, state, trusted, Equal.trans(Bool, Buckets.hit(1n+n, state, pair), C.hit(items, 1n+n, state), True{},
        Equal.cong(Array<C.Cache> & C.Cache, Bool, Buckets.hit(1n+n, state), pair, (table, items), seen), yes)),
    {==}, all)

# Guarantees: every live native traversal returns both the prescribed win and trusted cache buckets.
# Why it matters: the verifier can reuse any earlier subgame without trusting a producer-supplied index.
law native_family_walk:
  for ~tree: U.Tree<U32>
  for depth: Nat
  for +state: G.State
  for +cache: U.Tree<C.Cache>
  for +moves: +List<U32>
  for +stats: R.Stats
  for +trusted: Trusted(~tree, U.build(C.Cache, cache))
  Covered(~tree, Won(~tree, depth, state), R.walk(depth, state, cursor(~tree, cache, moves, stats)))
def native_family_walk(tree, depth, state, cache, moves, stats, trusted):
  match depth:
    case 0n:
      G.State{+b,+mask} = state
      finish(~tree, b, mask, R.key(b), Bool.and(P.node_valid(G.State{b, mask}), U32.is_zero(mask)),
        cache, moves, stats, trusted, {==}, {==})
    case 1n+ +n:
      -start = cursor(~tree, cache, moves, stats)
      +draw_i = G.draw(state, G.I{})
      +draw_j = G.draw(state, G.J{})
      +draw_l = G.draw(state, G.L{})
      +draw_o = G.draw(state, G.O{})
      +draw_s = G.draw(state, G.S{})
      +draw_t = G.draw(state, G.T{})
      +draw_z = G.draw(state, G.Z{})

      -after_i = R.step(draw_i, start, child(n))
      -after_j = R.step(draw_j, after_i, child(n))
      -after_l = R.step(draw_l, after_j, child(n))
      -after_o = R.step(draw_o, after_l, child(n))
      -after_s = R.step(draw_s, after_o, child(n))
      -after_t = R.step(draw_t, after_s, child(n))
      -after_z = R.step(draw_z, after_t, child(n))

      -qi = Draw(~tree, n, draw_i) & Unit
      -qj = Draw(~tree, n, draw_j) & qi
      -ql = Draw(~tree, n, draw_l) & qj
      -qo = Draw(~tree, n, draw_o) & ql
      -qs = Draw(~tree, n, draw_s) & qo
      -qt = Draw(~tree, n, draw_t) & qs

      prior = live(~tree, Unit, cache, moves, stats, trusted, Unit{})
      wi = step(~tree, Unit, n, draw_i, start, prior,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      wj = step(~tree, qi, n, draw_j, after_i, wi,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      wl = step(~tree, qj, n, draw_l, after_j, wj,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      wo = step(~tree, ql, n, draw_o, after_l, wl,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      ws = step(~tree, qo, n, draw_s, after_o, wo,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      wt = step(~tree, qs, n, draw_t, after_s, ws,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      wz = step(~tree, qt, n, draw_z, after_t, wt,
        +s => +c => +ms => +st => t => native_family_walk(~tree, n, s, c, ms, st, t))
      +index = R.bucket(state)
      lookup(~tree, n, state, index, cache, moves, stats, trusted,
        U.native_read_at_known_size(C.Cache, U.build(C.Cache, cache), Update.extent(C.Cache, U.build(C.Cache, cache)),
          index, U.size_matches(C.Cache, U.build(C.Cache, cache))), wz)

def accepted(result: R.Walk) -> Bool:
  match result:
    case R.Live{family, cache, Nil{}, stats}: True{}
    case _: False{}

def extract(~tree: U.Tree<U32>, -Q: Type, -result: R.Walk, done: Covered(~tree, Q, result),
  checked: {accepted(result) == True{} : Bool}) -> Q:
  prove = done(c => {accepted(c) == True{} : Bool} -> Q,
    impossible => Empty.absurd(Q, A.false_true(impossible)),
    +cache => +moves => +stats => trusted => claim => yes => claim)
  prove(checked)

def initial(~tree: U.Tree<U32>, +depth: Nat, +state: G.State, +moves: +List<U32>, +stats: R.Stats,
  view: U.Snapshot(C.Cache, Array.new(C.Cache, 11n, C.Cold{}))) ->
  Covered(~tree, Won(~tree, depth, state),
    R.walk(depth, state, R.Live{U.build(U32, tree), Array.new(C.Cache, 11n, C.Cold{}), moves, stats})):
  (+snap, +same) = view
  %same : Covered(~tree, Won(~tree, depth, state),
    R.walk(depth, state, R.Live{U.build(U32, tree), _, moves, stats}))
  native_family_walk(~tree, depth, state, snap, moves, stats,
    trust_equal(~tree, Array.new(C.Cache, 11n, C.Cold{}), U.build(C.Cache, snap),
      Equal.sym(Array<C.Cache>, U.build(C.Cache, snap), Array.new(C.Cache, 11n, C.Cold{}), same),
      Buckets.family_cache_array_new(~(b => member(tree, b)), 11n)))

# Guarantees: a complete native record proves survival through the requested depth into the same bitset.
# Why it matters: at depth seven and mask zero, only the move bytes are supplied for each boundary board.
law native_family_stream_wins:
  for ~tree: U.Tree<U32>
  for +depth: Nat
  for +state: G.State
  for +moves: +List<U32>
  for +stats: R.Stats
  for checked: {accepted(R.walk(depth, state,
    R.Live{U.build(U32, tree), Array.new(C.Cache, 11n, C.Cold{}), moves, stats})) == True{} : Bool}
  {F.wins(~F.every_move, ~(b => member(tree, b)), depth, state) == True{} : Bool}
def native_family_stream_wins(tree, depth, state, moves, stats, checked):
  -start = {R.Live{U.build(U32, tree), Array.new(C.Cache, 11n, C.Cold{}), moves, stats} : R.Walk}
  extract(~tree, Won(~tree, depth, state), R.walk(depth, state, start),
    initial(~tree, depth, state, moves, stats, U.snapshot(C.Cache, Array.new(C.Cache, 11n, C.Cold{}))), checked)
