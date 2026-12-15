import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Equality.bend as E
import ./BoundaryFamily.bend as F

# Reference traversal of one decoded move stream. Keys are completed
# subgames for the same landing predicate. No hash or move is trusted.
type Cache is Data:
  Cold{}
  Saved{depth: Nat, state: G.State, older: Cache}

def hit(cache: Cache, +depth: Nat, +state: G.State) -> Bool:
  match cache:
    case Cold{}: False{}
    case Saved{d, s, older}:
      P.member_next(Bool.and(Nat.is_eq(d, depth), E.state_same(s, state)), _ => hit(older, depth, state))

type Cursor is Data:
  Reject{}
  More{moves: +List<P.AtlasMove>, cache: Cache}

def finish(landed: Bool, cursor: Cursor) -> Cursor:
  match landed:
    case False{}: Reject{}
    case True{}: cursor

def save(depth: Nat, state: G.State, cursor: Cursor) -> Cursor:
  match cursor:
    case Reject{}: Reject{}
    case More{moves, cache}: More{moves, Saved{depth, state, cache}}

def branch(found: Bool, valid: Bool, depth: Nat, state: G.State, cursor: Cursor,
  replay: Unit -> Cursor) -> Cursor:
  match found valid:
    case True{} _: cursor
    case False{} False{}: Reject{}
    case False{} True{}: save(depth, state, replay(Unit{}))

def Visit() -> Type:
  G.State -> +List<P.AtlasMove> -> Cache -> Cursor

def follow(outcome: G.Outcome, moves: +List<P.AtlasMove>, cache: Cache, visit: Visit()) -> Cursor:
  match outcome:
    case G.Played{next, lines}: visit(next, moves, cache)
    case _: Reject{}

# Only an available draw consumes a move. Its entire continuation runs
# before the next draw of the parent sees the new cursor.
def step(drawn: Maybe<&2, G.Turn>, cursor: Cursor, visit: Visit()) -> Cursor:
  match drawn cursor:
    case None{} rest: rest
    case Some{turn} More{Con{move, tail}, cache}: follow(P.play_move(turn, move), tail, cache, visit)
    case _ _: Reject{}

# The stream's draw order is I J L O S T Z. Save a miss only once all
# seven draws have run. At zero depth check each landing directly.
def walk(~mem: G.Board -> Bool, depth: Nat, +state: G.State, +moves: +List<P.AtlasMove>, +cache: Cache) -> Cursor:
  match depth:
    case 0n: finish(F.landing(~mem, state), More{moves, cache})
    case 1n+ +n:
      branch(hit(cache, 1n+n, state), P.node_valid(state), 1n+n, state, More{moves, cache}, _ =>
        after_i = step(G.draw(state, G.I{}), More{moves, cache}, s => ms => c => walk(~mem, n, s, ms, c))
        after_j = step(G.draw(state, G.J{}), after_i, s => ms => c => walk(~mem, n, s, ms, c))
        after_l = step(G.draw(state, G.L{}), after_j, s => ms => c => walk(~mem, n, s, ms, c))
        after_o = step(G.draw(state, G.O{}), after_l, s => ms => c => walk(~mem, n, s, ms, c))
        after_s = step(G.draw(state, G.S{}), after_o, s => ms => c => walk(~mem, n, s, ms, c))
        after_t = step(G.draw(state, G.T{}), after_s, s => ms => c => walk(~mem, n, s, ms, c))
        step(G.draw(state, G.Z{}), after_t, s => ms => c => walk(~mem, n, s, ms, c)))

def exhausted(cursor: Cursor) -> Bool:
  match cursor:
    case More{Nil{}, cache}: True{}
    case _: False{}

def check(~mem: G.Board -> Bool, depth: Nat, state: G.State, moves: +List<P.AtlasMove>) -> Bool:
  exhausted(walk(~mem, depth, state, moves, Cold{}))

# The native traversal re-reads the bucket after its children succeed,
# so even a child in the same bucket stays in the chain.
def remember(pair: Array<Cache> & Cache, index: U32, depth: Nat, state: G.State) -> Array<Cache>:
  (cache, old) = pair
  Array.set(Cache, cache, index, Saved{depth, state, old})
