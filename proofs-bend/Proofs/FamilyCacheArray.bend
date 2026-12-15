import Base
import ../Tetris/Game.bend as G
import ../Tetris/FamilyCache.bend as C
import ./FamilyCache.bend as Cache
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecArrayAll.bend as All
import ./CodecArrayAllLaws.bend as Slots

# 08. Online policies and entry
#
# The hash only chooses which chain to search. Every saved key in every
# chain owes the same exact win, even if all keys map to one bucket.

def bucket(~mem: G.Board -> Bool, +limit: Nat, +items: C.Cache) -> Data:
  Cache.Trusted(~mem, items)

def Trust(~mem: G.Board -> Bool, table: Array<C.Cache>) -> Data:
  Slots.All(~C.Cache, ~bucket(~mem), 0n, table)

def Read(~mem: G.Board -> Bool, pair: Array<C.Cache> & C.Cache) -> Data:
  (table, items) = pair
  Sigma<&2, &2, Trust(~mem, table), _ => Cache.Trusted(~mem, items)>

# Guarantees: a fresh array of empty cache chains is trusted at every allocation depth.
# Why it matters: each root can start with a fresh table and no assumptions about wins.
law family_cache_array_new:
  for ~mem: G.Board -> Bool
  for +bits: Nat
  Trust(~mem, Array.new(C.Cache, bits, C.Cold{}))
def family_cache_array_new(mem, bits):
  Slots.codec_array_all_uniform(~C.Cache, ~bucket(~mem), bits, 0n, C.Cold{}, Unit{})

# The table is affine. A reusable snapshot lets the proof share one
# exact read between the table invariant and the selected bucket proof.
def read_at(~mem: G.Board -> Bool, -Post: (Array<C.Cache> & C.Cache) -> Type,
  +tree: U.Tree<C.Cache>, +index: U32, +prior: Trust(~mem, U.build(C.Cache, tree)),
  found: U.ReadAt(C.Cache, U.build(C.Cache, tree), Update.extent(C.Cache, U.build(C.Cache, tree)), index),
  resume: @table: Array<C.Cache> -> @+items: C.Cache -> Trust(~mem, table) -> Cache.Trusted(~mem, items) ->
    Post((table, items))) -> Post(Array.get(C.Cache, U.build(C.Cache, tree), index)):
  (+items, (+seen, _)) = found
  -table = U.build(C.Cache, tree)
  %Equal.sym(Array<C.Cache> & C.Cache, Array.get(C.Cache, table, index), (table, items), seen) : Post(_)
  resume(U.build(C.Cache, tree), items, prior,
    Slots.codec_array_all_read(~C.Cache, ~bucket(~mem), U.build(C.Cache, tree), 0n, index, items, prior, seen))

def read_then(~mem: G.Board -> Bool, -Post: (Array<C.Cache> & C.Cache) -> Type,
  -table: Array<C.Cache>, +index: U32, prior: Trust(~mem, table), view: U.Snapshot(C.Cache, table),
  resume: @source: Array<C.Cache> -> @+items: C.Cache -> Trust(~mem, source) -> Cache.Trusted(~mem, items) ->
    Post((source, items))) -> Post(Array.get(C.Cache, table, index)):
  (+tree, +same) = view
  %same : Post(Array.get(C.Cache, _, index))
  +width = Update.extent(C.Cache, U.build(C.Cache, tree))
  read_at(~mem, Post, tree, index,
    All.rewrite_table(~C.Cache, ~bucket(~mem), 0n, table, U.build(C.Cache, tree),
      Equal.sym(Array<C.Cache>, U.build(C.Cache, tree), table, same), prior),
    U.native_read_at_known_size(C.Cache, U.build(C.Cache, tree), width, index,
      U.size_matches(C.Cache, U.build(C.Cache, tree))), resume)

# Guarantees: reading any index of a trusted native array returns a trusted table and a trusted cache chain.
# Why it matters: a recursive miss can safely continue with the returned array, including across hash collisions.
law family_cache_array_read:
  for ~mem: G.Board -> Bool
  for table: Array<C.Cache>
  for +index: U32
  for prior: Trust(~mem, table)
  Read(~mem, Array.get(C.Cache, table, index))
def family_cache_array_read(mem, table, index, prior):
  read_then(~mem, pair => Read(~mem, pair), table, index, prior, U.snapshot(C.Cache, table),
    source => +items => trusted => checked => (trusted, checked))

def hit(depth: Nat, state: G.State, pair: Array<C.Cache> & C.Cache) -> Bool:
  (_, items) = pair
  C.hit(items, depth, state)

# Guarantees: a positive lookup at any index in a trusted array proves the win at the requested depth and full state.
# Why it matters: even a poor hash cannot make a different board, bag mask or depth stand in for the requested key.
law family_cache_array_hit:
  for ~mem: G.Board -> Bool
  for table: Array<C.Cache>
  for +index: U32
  for +depth: Nat
  for +state: G.State
  for prior: Trust(~mem, table)
  for found: {hit(depth, state, Array.get(C.Cache, table, index)) == True{} : Bool}
  Cache.Won(~mem, depth, state)
def family_cache_array_hit(mem, table, index, depth, state, prior, found):
  prove = read_then(~mem, pair => {hit(depth, state, pair) == True{} : Bool} -> Cache.Won(~mem, depth, state),
    table, index, prior, U.snapshot(C.Cache, table),
    source => +items => trusted => checked => yes => Cache.family_cache_hit(~mem, items, depth, state, checked, yes))
  prove(found)

# Guarantees: re-reading any bucket and prepending a proved win using remember leaves every bucket trusted.
# Why it matters: the table returned by a completed subtree can be reused by every later sibling.
law family_cache_array_remember:
  for ~mem: G.Board -> Bool
  for table: Array<C.Cache>
  for +index: U32
  for +depth: Nat
  for +state: G.State
  for prior: Trust(~mem, table)
  for won: Cache.Won(~mem, depth, state)
  Trust(~mem, C.remember(Array.get(C.Cache, table, index), index, depth, state))
def family_cache_array_remember(mem, table, index, depth, state, prior, won):
  read_then(~mem, pair => Trust(~mem, C.remember(pair, index, depth, state)),
    table, index, prior, U.snapshot(C.Cache, table),
    source => +items => trusted => checked =>
      Slots.codec_array_all_set(~C.Cache, ~bucket(~mem), source, 0n, index,
        C.Saved{depth, state, items}, trusted, (won, checked)))
