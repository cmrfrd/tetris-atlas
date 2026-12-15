import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Equality.bend as E
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/FamilyCache.bend as C
import ./Arithmetic.bend as A
import ./Equality.bend as Equality
import ./ReturnDag.bend as Dag
import ./LayeredFamily.bend as Layered
import ./EveryMove.bend as Every

# 08. Online policies and entry
#
# A depth-first stream can omit a repeated subgame. The cache records
# completed wins for a fixed landing test. Each successful call returns
# both its own evidence and this invariant for the next sibling.

def Won(~mem: G.Board -> Bool, depth: Nat, state: G.State) -> Data:
  {F.wins(~F.every_move, ~mem, depth, state) == True{} : Bool}

def Trusted(~mem: G.Board -> Bool, cache: C.Cache) -> Data:
  match cache:
    case C.Cold{}: Unit
    case C.Saved{d, s, older}: Sigma<&2, &2, Won(~mem, d, s), _ => Trusted(~mem, older)>

def choose(~mem: G.Board -> Bool, +depth: Nat, +state: G.State, +d: Nat, +s: G.State,
  +older: C.Cache, same: Bool, +aligned: {Bool.and(Nat.is_eq(d, depth), E.state_same(s, state)) == same : Bool},
  found: {P.member_next(same, _ => C.hit(older, depth, state)) == True{} : Bool},
  won: Won(~mem, d, s), later: {C.hit(older, depth, state) == True{} : Bool} -> Won(~mem, depth, state)) ->
  Won(~mem, depth, state):
  match same:
    case False{}: later(found)
    case True{}:
      %Dag.nat_sound(d, depth, Equality.and_left(Nat.is_eq(d, depth), E.state_same(s, state), aligned)) :
        Won(~mem, _, state)
      %Equality.state_sound(s, state, Equality.and_right(Nat.is_eq(d, depth), E.state_same(s, state), aligned)) :
        Won(~mem, d, _)
      won

# Guarantees: a hit in a cache of proved wins establishes the requested win at the exact depth and state.
# Why it matters: no move or subtree needs to be read for that call.
law family_cache_hit:
  for ~mem: G.Board -> Bool
  for cache: C.Cache
  for +depth: Nat
  for +state: G.State
  for trusted: Trusted(~mem, cache)
  for found: {C.hit(cache, depth, state) == True{} : Bool}
  {F.wins(~F.every_move, ~mem, depth, state) == True{} : Bool}
def family_cache_hit(mem, cache, depth, state, trusted, found):
  match cache:
    case C.Cold{}: Empty.absurd(Won(~mem, depth, state), A.false_true(found))
    case C.Saved{+d, +s, +older}:
      (won, prior) = trusted
      choose(~mem, depth, state, d, s, older, Bool.and(Nat.is_eq(d, depth), E.state_same(s, state)),
        {==}, found, won, hit => family_cache_hit(~mem, older, depth, state, prior, hit))

# A rejected cursor carries no claims. Every other cursor carries the
# evidence Q accumulated so far and a proof for all cached subgames.
def Covered(~mem: G.Board -> Bool, -Q: Type, cursor: C.Cursor) -> Type:
  match cursor:
    case C.Reject{}: Unit
    case C.More{moves, cache}: Trusted(~mem, cache) & Q

def lift(~mem: G.Board -> Bool, -Q: Type, -R: Type, cursor: C.Cursor,
  given: Covered(~mem, Q, cursor), build: Q -> R) -> Covered(~mem, R, cursor):
  match cursor:
    case C.Reject{}: Unit{}
    case C.More{moves, cache}:
      (trusted, q) = given
      (trusted, build(q))

# Guarantees: saving the verified result of a successful traversal preserves every cache proof and the current win.
# Why it matters: an interrupted or failed expansion cannot publish an unchecked key to a sibling.
law family_cache_save:
  for ~mem: G.Board -> Bool
  for +depth: Nat
  for +state: G.State
  for cursor: C.Cursor
  for done: Covered(~mem, Won(~mem, depth, state), cursor)
  Covered(~mem, Won(~mem, depth, state), C.save(depth, state, cursor))
def family_cache_save(mem, depth, state, cursor, done):
  match cursor:
    case C.Reject{}: Unit{}
    case C.More{moves, cache}:
      (trusted, +won) = done
      ((won, trusted), won)

# The induction hypothesis takes a fresh cursor from any earlier sibling.
def Children(~mem: G.Board -> Bool, +n: Nat) -> Type:
  @+state: G.State -> @+moves: +List<P.AtlasMove> -> @+cache: C.Cache -> Trusted(~mem, cache) ->
    Covered(~mem, Won(~mem, n, state), C.walk(~mem, n, state, moves, cache))

def child(~mem: G.Board -> Bool, n: Nat) -> C.Visit():
  s => ms => c => C.walk(~mem, n, s, ms, c)

def Draw(~mem: G.Board -> Bool, n: Nat, drawn: Maybe<&2, G.Turn>) -> Data:
  {F.evaluate(~F.every_move, ~mem, n, F.draw_goal(~F.every_move, drawn)) == True{} : Bool}

# Only a Played outcome can advance the stream. Its exact successor is
# proved by the smaller call. The complete move catalog lists this reply.
def follow_sound(~mem: G.Board -> Bool, -Q: Type, +n: Nat, +turn: G.Turn, +move: P.AtlasMove,
  outcome: G.Outcome, played: {P.play_move(turn, move) == outcome : G.Outcome},
  +moves: +List<P.AtlasMove>, +cache: C.Cache, trusted: Trusted(~mem, cache), prior: Q,
  recurse: Children(~mem, n)) ->
  Covered(~mem, Draw(~mem, n, Some{turn}) & Q, C.follow(outcome, moves, cache, child(~mem, n))):
  match outcome:
    case G.Invalid{}: Unit{}
    case G.TopOut{}: Unit{}
    case G.Played{+next, +lines}:
      lift(~mem, Won(~mem, n, next), Draw(~mem, n, Some{turn}) & Q,
        C.walk(~mem, n, next, moves, cache), recurse(next, moves, cache, trusted),
        won => (Every.hit_lift(~F.every_move, ~F.every_move, ~mem, ~Every.every_lists, n, turn,
          (move, next, lines, played, won), +s => w => w), prior))

# Extend any previously checked prefix by one draw, retaining the sibling
# proofs even when the cache has grown in the recursive call.
def step_sound(~mem: G.Board -> Bool, -Q: Type, +n: Nat, drawn: Maybe<&2, G.Turn>, cursor: C.Cursor,
  before: Covered(~mem, Q, cursor), recurse: Children(~mem, n)) ->
  Covered(~mem, Draw(~mem, n, drawn) & Q, C.step(drawn, cursor, child(~mem, n))):
  match drawn cursor:
    case None{} +rest:
      lift(~mem, Q, Draw(~mem, n, None{}) & Q, rest, before, q => (Every.known_true(~F.every_move, ~mem, n), q))
    case Some{+turn} C.More{Con{+move, tail}, cache}:
      (trusted, prior) = before
      follow_sound(~mem, Q, n, turn, move, P.play_move(turn, move), {==}, tail, cache, trusted, prior, recurse)
    case Some{turn} C.More{Nil{}, cache}: Unit{}
    case Some{turn} C.Reject{}: Unit{}

# The proof stack is the reverse of the stream order. Reassemble it in
# the evaluator's order O I S Z T L J, without changing any draw.
def Replies(~mem: G.Board -> Bool, +n: Nat, +state: G.State) -> Type:
  Draw(~mem, n, G.draw(state, G.Z{})) & Draw(~mem, n, G.draw(state, G.T{})) &
  Draw(~mem, n, G.draw(state, G.S{})) & Draw(~mem, n, G.draw(state, G.O{})) &
  Draw(~mem, n, G.draw(state, G.L{})) & Draw(~mem, n, G.draw(state, G.J{})) &
  Draw(~mem, n, G.draw(state, G.I{})) & Unit

def assemble(~mem: G.Board -> Bool, +n: Nat, +state: G.State, valid: {P.node_valid(state) == True{} : Bool},
  replies: Replies(~mem, n, state)) -> Won(~mem, 1n+n, state):
  (wz, wt, ws, wo, wl, wj, wi, unit) = replies
  +go = F.draw_goal(~F.every_move, G.draw(state, G.O{}))
  +gi = F.draw_goal(~F.every_move, G.draw(state, G.I{}))
  +gs = F.draw_goal(~F.every_move, G.draw(state, G.S{}))
  +gz = F.draw_goal(~F.every_move, G.draw(state, G.Z{}))
  +gt = F.draw_goal(~F.every_move, G.draw(state, G.T{}))
  +gl = F.draw_goal(~F.every_move, G.draw(state, G.L{}))
  +gj = F.draw_goal(~F.every_move, G.draw(state, G.J{}))
  Layered.both_intro(P.node_valid(state), _ => F.evaluate(~F.every_move, ~mem, n, F.expand(~F.every_move, state)), valid,
    Layered.all_intro(~F.every_move, ~mem, n, go, F.All{gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}}, wo,
      Layered.all_intro(~F.every_move, ~mem, n, gi, F.All{gs, F.All{gz, F.All{gt, F.All{gl, gj}}}}, wi,
        Layered.all_intro(~F.every_move, ~mem, n, gs, F.All{gz, F.All{gt, F.All{gl, gj}}}, ws,
          Layered.all_intro(~F.every_move, ~mem, n, gz, F.All{gt, F.All{gl, gj}}, wz,
            Layered.all_intro(~F.every_move, ~mem, n, gt, F.All{gl, gj}, wt,
              Layered.all_intro(~F.every_move, ~mem, n, gl, gj, wl, wj)))))))

def branch_sound(~mem: G.Board -> Bool, +n: Nat, +state: G.State, +moves: +List<P.AtlasMove>,
  +cache: C.Cache, +trusted: Trusted(~mem, cache), found: Bool, valid: Bool,
  lookup: {C.hit(cache, 1n+n, state) == found : Bool}, node: {P.node_valid(state) == valid : Bool},
  +after: C.Cursor, done: Covered(~mem, Replies(~mem, n, state), after)) ->
  Covered(~mem, Won(~mem, 1n+n, state), C.branch(found, valid, 1n+n, state, C.More{moves, cache}, _ => after)):
  match found valid:
    case True{} _: (trusted, family_cache_hit(~mem, cache, 1n+n, state, trusted, lookup))
    case False{} False{}: Unit{}
    case False{} True{}:
      family_cache_save(~mem, 1n+n, state, after,
        lift(~mem, Replies(~mem, n, state), Won(~mem, 1n+n, state), after, done,
          replies => assemble(~mem, n, state, node, replies)))

def finish_sound(~mem: G.Board -> Bool, +state: G.State, moves: +List<P.AtlasMove>,
  cache: C.Cache, trusted: Trusted(~mem, cache), landed: Bool, test: {F.landing(~mem, state) == landed : Bool}) ->
  Covered(~mem, Won(~mem, 0n, state), C.finish(landed, C.More{moves, cache})):
  match landed:
    case True{}: (trusted, test)
    case False{}: Unit{}

# Guarantees: every successful traversal from a trusted cache proves its requested subgame and leaves a trusted cache.
# Why it matters: a depth-first checker can carry the updated cache and unread suffix directly to the next sibling.
law family_cache_walk:
  for ~mem: G.Board -> Bool
  for depth: Nat
  for +state: G.State
  for +moves: +List<P.AtlasMove>
  for +cache: C.Cache
  for +trusted: Trusted(~mem, cache)
  Covered(~mem, Won(~mem, depth, state), C.walk(~mem, depth, state, moves, cache))
def family_cache_walk(mem, depth, state, moves, cache, trusted):
  match depth:
    case 0n: finish_sound(~mem, state, moves, cache, trusted, F.landing(~mem, state), {==})
    case 1n+ +n:
      +start = {C.More{moves, cache} : C.Cursor}
      +draw_i = G.draw(state, G.I{})
      +draw_j = G.draw(state, G.J{})
      +draw_l = G.draw(state, G.L{})
      +draw_o = G.draw(state, G.O{})
      +draw_s = G.draw(state, G.S{})
      +draw_t = G.draw(state, G.T{})
      +draw_z = G.draw(state, G.Z{})

      +after_i = C.step(draw_i, start, child(~mem, n))
      +after_j = C.step(draw_j, after_i, child(~mem, n))
      +after_l = C.step(draw_l, after_j, child(~mem, n))
      +after_o = C.step(draw_o, after_l, child(~mem, n))
      +after_s = C.step(draw_s, after_o, child(~mem, n))
      +after_t = C.step(draw_t, after_s, child(~mem, n))
      +after_z = C.step(draw_z, after_t, child(~mem, n))

      -qi = Draw(~mem, n, draw_i) & Unit
      -qj = Draw(~mem, n, draw_j) & qi
      -ql = Draw(~mem, n, draw_l) & qj
      -qo = Draw(~mem, n, draw_o) & ql
      -qs = Draw(~mem, n, draw_s) & qo
      -qt = Draw(~mem, n, draw_t) & qs

      wi = step_sound(~mem, Unit, n, draw_i, start, (trusted, Unit{}),
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      wj = step_sound(~mem, qi, n, draw_j, after_i, wi,
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      wl = step_sound(~mem, qj, n, draw_l, after_j, wj,
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      wo = step_sound(~mem, ql, n, draw_o, after_l, wl,
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      ws = step_sound(~mem, qo, n, draw_s, after_o, wo,
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      wt = step_sound(~mem, qs, n, draw_t, after_s, ws,
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      wz = step_sound(~mem, qt, n, draw_z, after_t, wt,
        +s => +ms => +c => t => family_cache_walk(~mem, n, s, ms, c, t))
      branch_sound(~mem, n, state, moves, cache, trusted,
        C.hit(cache, 1n+n, state), P.node_valid(state), {==}, {==}, after_z, wz)

def extract(~mem: G.Board -> Bool, -Q: Type, cursor: C.Cursor,
  proof: Covered(~mem, Q, cursor), accepted: {C.exhausted(cursor) == True{} : Bool}) -> Q:
  match cursor:
    case C.Reject{}: Empty.absurd(Q, A.false_true(accepted))
    case C.More{moves, cache}:
      (trusted, q) = proof
      q

# Guarantees: acceptance of a decoded stream from an empty cache proves a win for every draw at the given state and depth.
# Why it matters: different roots may use different moves, yet all supply the same every-move form of the boundary obligation.
law family_stream_wins:
  for ~mem: G.Board -> Bool
  for +depth: Nat
  for +state: G.State
  for +moves: +List<P.AtlasMove>
  for accepted: {C.check(~mem, depth, state, moves) == True{} : Bool}
  {F.wins(~F.every_move, ~mem, depth, state) == True{} : Bool}
def family_stream_wins(mem, depth, state, moves, accepted):
  extract(~mem, Won(~mem, depth, state), C.walk(~mem, depth, state, moves, C.Cold{}),
    family_cache_walk(~mem, depth, state, moves, C.Cold{}, Unit{}), accepted)
