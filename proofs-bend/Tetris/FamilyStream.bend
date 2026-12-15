# Native replay of a PRUNE_STREAM record. The producer supplies only choices.
# Draw, clear, loss, consumed bag, exact memo keys and endpoints are recomputed.
import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./FamilyCache.bend as C

# Only the boundary family is restricted to ten solid columns of height
# 0..6. Reject any other column before using the base-7 index. In particular,
# a column with a buried hole must not alias one with the same skyline.
def invalid(+column: U32) -> U32:
  U32.or(U32.shrn(column, 6n), U32.and(column, U32.inc(column)))

def digit(prefix: U32, column: U32) -> U32:
  U32.add(U32.mul(prefix, 7), U32.from_nat(U32.popcount(column)))

def key(board: G.Board) -> Maybe<&2, U32>:
  G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} = board
  lo = U32.or(U32.or(invalid(a), invalid(b)), U32.or(invalid(c), U32.or(invalid(d), invalid(e))))
  hi = U32.or(U32.or(invalid(f), invalid(g)), U32.or(invalid(h), U32.or(invalid(i), invalid(j))))
  left = digit(digit(digit(digit(digit(0, a), b), c), d), e)
  rank = digit(digit(digit(digit(digit(left, f), g), h), i), j)
  Bool.pick(Maybe<&2, U32>, U32.is_zero(U32.or(lo, hi)), Some{rank}, None{})

# 7^10 < 2^29. The upper 24 bits of an admitted rank select a word.
def empty() -> Array<U32>:
  Array.new(U32, 24n, 0)

def bit(rank: U32) -> U32:
  U32.shln(1, U32.to_nat(U32.and(rank, 31)))

def flagged(pair: Array<U32> & U32, rank: U32) -> Array<U32> & Bool:
  (set, word) = pair
  (set, U32.is_ne(U32.and(word, bit(rank)), 0))

def has(set: Array<U32>, +rank: U32) -> Array<U32> & Bool:
  flagged(set[U32.shrn(rank, 5n)], rank)

# Used to require one insertion / removal per root. The old bit is
# returned so callers can reject duplicate, unexpected and absent roots.
def flip(pair: Array<U32> & U32, index: U32, +mask: U32) -> Array<U32> & Bool:
  (set, +word) = pair
  (Array.set(U32, set, index, U32.xor(word, mask)), U32.is_ne(U32.and(word, mask), 0))

def toggle(set: Array<U32>, +rank: U32) -> Array<U32> & Bool:
  +index = U32.shrn(rank, 5n)
  flip(set[index], index, bit(rank))

# Rank is the index of a distinct sprite in ascending 4x4 mask order,
# bit 4*y+x, bottom row first. Bend and Rust name vertical J differently.
# A missing rank maps to a column that Game.play always rejects.
def choice(piece: G.Piece, rank: Nat, col: Nat) -> P.AtlasMove:
  match piece rank:
    case G.T{} 0n: P.AtlasMove{G.R180{}, col}
    case _ 0n: P.AtlasMove{G.R0{}, col}
    case G.J{} 1n: P.AtlasMove{G.R180{}, col}
    case G.L{} 1n: P.AtlasMove{G.R180{}, col}
    case G.T{} 1n: P.AtlasMove{G.R0{}, col}
    case G.I{} 1n: P.AtlasMove{G.R90{}, col}
    case G.S{} 1n: P.AtlasMove{G.R90{}, col}
    case G.Z{} 1n: P.AtlasMove{G.R90{}, col}
    case G.J{} 2n: P.AtlasMove{G.R90{}, col}
    case G.L{} 2n: P.AtlasMove{G.R90{}, col}
    case G.T{} 2n: P.AtlasMove{G.R270{}, col}
    case G.J{} 3n: P.AtlasMove{G.R270{}, col}
    case G.L{} 3n: P.AtlasMove{G.R270{}, col}
    case G.T{} 3n: P.AtlasMove{G.R90{}, col}
    case _ _: P.AtlasMove{G.R0{}, 10n}

def decode(piece: G.Piece, +code: U32) -> P.AtlasMove:
  choice(piece, U32.to_nat(U32.shrn(code, 4n)), U32.to_nat(U32.and(code, 15)))

# This digest is a diagnostic for comparison with the independent engine.
# Neither membership test depends on a digest or an unverified child index.
def mix(h: U32, x: U32) -> U32:
  U32.mul(U32.xor(h, x), 16777619)

def digest(h0: U32, state: G.State, lines: U32) -> U32:
  G.State{G.Board{a, b, c, d, e, f, g, h, i, j}, mask} = state
  x = mix(mix(mix(mix(mix(h0, a), b), c), d), e)
  y = mix(mix(mix(mix(mix(x, f), g), h), i), j)
  mix(mix(y, mask), lines)

type Stats is Data:
  Stats{positions: U32, edges: U32, leaves: U32, lines: U32, digest: U32}

def initial() -> Stats:
  Stats{0, 0, 0, 0, 0}

type Walk is Type:
  Failed{}
  Live{family: Array<U32>, cache: Array<C.Cache>, moves: +List<U32>, stats: Stats}

def landed(pair: Array<U32> & Bool, cache: Array<C.Cache>, moves: +List<U32>, stats: Stats) -> Walk:
  (family, ok) = pair
  match ok:
    case False{}: Failed{}
    case True{}:
      Stats{p, e, l, n, h} = stats
      Live{family, cache, moves, Stats{p, e, U32.inc(l), n, h}}

def finish(rank: Maybe<&2, U32>, valid: Bool, cursor: Walk) -> Walk:
  match rank valid cursor:
    case Some{r} True{} Live{family, cache, moves, stats}:
      landed(has(family, r), cache, moves, stats)
    case _ _ _: Failed{}

def follow(outcome: G.Outcome, cursor: Walk, visit: G.State -> Walk -> Walk) -> Walk:
  match outcome cursor:
    case G.Played{+state, cleared} Live{family, cache, moves, Stats{p, e, l, n, h}}:
      +lines = U32.from_nat(cleared)
      after = {Stats{p, U32.inc(e), l, U32.add(n, lines), digest(h, state, lines)} : Stats}
      visit(state, Live{family, cache, moves, after})
    case _ _: Failed{}

def step(drawn: Maybe<&2, G.Turn>, cursor: Walk, visit: G.State -> Walk -> Walk) -> Walk:
  match drawn cursor:
    case None{} rest: rest
    case Some{G.Turn{b, mask, +piece}} Live{family, cache, Con{code, rest}, stats}:
      follow(P.play_move(G.Turn{b, mask, piece}, decode(piece, code)), Live{family, cache, rest, stats}, visit)
    case _ _: Failed{}

# One exact, unbounded chain per hash bucket. A collision only costs
# comparisons. Re-read the bucket after recursion to retain child wins.
def bucket(+state: G.State) -> U32:
  +h = digest(2166136261, state, 0)
  U32.xor(h, U32.shrn(h, 16n))

def save(+index: U32, depth: Nat, state: G.State, cursor: Walk) -> Walk:
  match cursor:
    case Failed{}: Failed{}
    case Live{family, cache, moves, Stats{p, e, l, n, h}}:
      grown = C.remember(Array.get(C.Cache, cache, index), index, depth, state)
      Live{family, grown, moves, Stats{U32.inc(p), e, l, n, h}}

def branch(found: Bool, valid: Bool, index: U32, depth: Nat, state: G.State, cursor: Walk,
  replay: Walk -> Walk) -> Walk:
  match found valid:
    case True{} _: cursor
    case False{} False{}: Failed{}
    case False{} True{}: save(index, depth, state, replay(cursor))

def lookup(pair: Array<C.Cache> & C.Cache, index: U32, +depth: Nat, +state: G.State, family: Array<U32>,
  moves: +List<U32>, stats: Stats, replay: Walk -> Walk) -> Walk:
  (cache, items) = pair
  branch(C.hit(items, depth, state), P.node_valid(state), index, depth, state,
    Live{family, cache, moves, stats}, replay)

def probe(+depth: Nat, +state: G.State, cursor: Walk, replay: Walk -> Walk) -> Walk:
  match cursor:
    case Failed{}: Failed{}
    case Live{family, cache, moves, stats}:
      +index = bucket(state)
      lookup(Array.get(C.Cache, cache, index), index, depth, state, family, moves, stats, replay)

# Depth shrinks on each legal placement. The cache belongs to one root.
def walk(depth: Nat, +state: G.State, cursor: Walk) -> Walk:
  match depth:
    case 0n:
      G.State{board, mask} = state
      finish(key(board), Bool.and(P.node_valid(state), U32.is_zero(mask)), cursor)
    case 1n+ +n:
      probe(1n+n, state, cursor, start =>
        i = step(G.draw(state, G.I{}), start, s => c => walk(n, s, c))
        j = step(G.draw(state, G.J{}), i, s => c => walk(n, s, c))
        l = step(G.draw(state, G.L{}), j, s => c => walk(n, s, c))
        o = step(G.draw(state, G.O{}), l, s => c => walk(n, s, c))
        a = step(G.draw(state, G.S{}), o, s => c => walk(n, s, c))
        t = step(G.draw(state, G.T{}), a, s => c => walk(n, s, c))
        step(G.draw(state, G.Z{}), t, s => c => walk(n, s, c)))
