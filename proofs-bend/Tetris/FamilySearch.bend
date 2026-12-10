# Within-bag AND-OR search for closed families of bag-boundary boards.
#
# A boundary board b wins against an acceptance test when, from State{b, 0},
# every legal order of the next full bag can be answered piece by piece so
# that each play succeeds and the board left after the seventh piece passes
# the test. With membership in a family F as the test this is
# wins(7, State{b, 0}) from the family brief: the environment reveals a piece,
# the player then picks a move, and the remaining-piece mask is the only
# extra information. The search state is (board, remaining mask); mask 127
# stands for the refilled bag that G.draw makes from State{b, 0}. With the
# kinds knob below 127 the root mask is that set instead (draw_sub).
#
# This file is a producer. Its knobs (acceptance height and holes, the
# highest intermediate board it will enter, the beam width before the last
# piece and the memo budget) shape which boards it finds; none is a rule of
# the game. A miss is UNKNOWN, never impossibility. A positive family must
# pass the separate replay in FamilyReplay.bend, which shares no code with
# this file beyond the game itself.

import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as Pre
import ./Occupancy.bend as O

# ---------------------------------------------------------------- knobs

# height, holes: the predicate a new boundary board must pass in a walk.
# mid: the highest board the search will enter inside a bag (at most 15).
# beam: placements tried per revealed piece before the last one (0 = all).
# The last piece of a bag always tries every placement.
# budget: memo misses allowed per root search before it reports UNKNOWN.
# inner: holes allowed on every board entered before the last piece of a
# bag (Unlimited: no limit, the old behaviour). Holes are covered empty
# cells, as in Profile.
# widen: iterative widening (see solve). False runs one search at `beam`.
# With widen, `beam` is the widest stage (0 = all placements) and `budget`
# is the budget of each stage.
# kinds: the piece set of a bag as a G.piece_mask bit set (127: all seven,
# the standard game). Below 127 the search plays a sub-bag game: every bag
# holds exactly the kinds of the set, once each, in any order (see draw_sub).
# A sub-bag game is a calibration target, not the standard game.
type Limit is Data:
  Unlimited{}
  AtMost{holes: Nat}

type Knobs is Data:
  Knobs{height: Nat, holes: Nat, mid: Nat, beam: Nat, budget: U32, inner: Limit, widen: Bool, kinds: U32}

# ---------------------------------------------------------------- boards

# Two columns per word. Boards entered by the search have height at most
# mid <= 15, so every column fits in sixteen bits.
type Pack is Data:
  Pack{a: U32, b: U32, c: U32, d: U32, e: U32}

def join(lo: U32, hi: U32) -> U32:
  U32.or(lo, U32.shln(hi, 16n))

def pack(board: G.Board) -> Pack:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  Pack{join(a, b), join(c, d), join(e, f), join(g, h), join(i, j)}

def low(w: U32) -> U32:
  U32.and(w, 65535)

def high(w: U32) -> U32:
  U32.shrn(w, 16n)

def unpack(key: Pack) -> G.Board:
  Pack{+a, +b, +c, +d, +e} = key
  G.Board{low(a), high(a), low(b), high(b), low(c), high(c), low(d), high(d), low(e), high(e)}

def mix(h: U32, w: U32) -> U32:
  +x = U32.mul(U32.xor(h, w), 2654435761)
  U32.xor(x, U32.shrn(x, 15n))

def hash(key: Pack, mask: U32) -> U32:
  Pack{a, b, c, d, e} = key
  mix(mix(mix(mix(mix(mix(2166136261, a), b), c), d), e), mask)

def key_same(x: Pack, y: Pack) -> Bool:
  Pack{a, b, c, d, e} = x
  Pack{p, q, r, s, t} = y
  Bool.and(U32.is_eq(a, p), Bool.and(U32.is_eq(b, q), Bool.and(U32.is_eq(c, r),
    Bool.and(U32.is_eq(d, s), U32.is_eq(e, t)))))

def then_cmp(first: Cmp, rest: Cmp) -> Cmp:
  match first:
    case LT{}: LT{}
    case GT{}: GT{}
    case EQ{}: rest

def key_cmp(x: Pack, y: Pack) -> Cmp:
  Pack{a, b, c, d, e} = x
  Pack{p, q, r, s, t} = y
  then_cmp(U32.cmp(a, p), then_cmp(U32.cmp(b, q), then_cmp(U32.cmp(c, r),
    then_cmp(U32.cmp(d, s), U32.cmp(e, t)))))

# ---------------------------------------------------------------- features

type Profile is Data:
  Profile{top: Nat, holes: Nat, total: Nat, bump: Nat, cells: Nat}

def gap(+x: Nat, +y: Nat) -> Nat:
  Nat.add(Nat.sub(x, y), Nat.sub(y, x))

def profile_of(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +e: Nat, +f: Nat, +g: Nat, +h: Nat,
  +i: Nat, +j: Nat, +cells: Nat) -> Profile:
  +total = Nat.add(Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(Nat.add(Nat.add(e, f), Nat.add(g, h)), Nat.add(i, j)))
  +top = Nat.max(Nat.max(Nat.max(a, b), Nat.max(c, d)), Nat.max(Nat.max(Nat.max(e, f), Nat.max(g, h)), Nat.max(i, j)))
  +bump = Nat.add(Nat.add(Nat.add(gap(a, b), gap(b, c)), Nat.add(gap(c, d), gap(d, e))),
    Nat.add(Nat.add(gap(e, f), gap(f, g)), Nat.add(Nat.add(gap(g, h), gap(h, i)), gap(i, j))))
  Profile{top, Nat.sub(total, cells), total, bump, cells}

def profile(board: G.Board) -> Profile:
  G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} = board
  +cells = Nat.add(Nat.add(Nat.add(U32.popcount(a), U32.popcount(b)), Nat.add(U32.popcount(c), U32.popcount(d))),
    Nat.add(Nat.add(Nat.add(U32.popcount(e), U32.popcount(f)), Nat.add(U32.popcount(g), U32.popcount(h))),
      Nat.add(U32.popcount(i), U32.popcount(j))))
  profile_of(G.height(a), G.height(b), G.height(c), G.height(d), G.height(e), G.height(f), G.height(g),
    G.height(h), G.height(i), G.height(j), cells)

# Ranking heuristic for the beam. Smaller is better.
def cost(shape: Profile) -> Nat:
  Profile{top, holes, total, bump, cells} = shape
  Nat.add(Nat.mul(holes, 64n), Nat.add(Nat.mul(total, 2n), Nat.add(bump, Nat.mul(top, 4n))))

def passes(knobs: Knobs, shape: Profile) -> Bool:
  Knobs{height, limit, mid, beam, budget, inner, widen, kinds} = knobs
  Profile{top, holes, total, bump, cells} = shape
  Bool.and(Nat.is_le(top, height), Nat.is_le(holes, limit))

def or_else(hit: Bool, rest: Unit -> Bool) -> Bool:
  match hit:
    case True{}: True{}
    case False{}: rest(Unit{})

def and_then(hit: Bool, rest: Unit -> Bool) -> Bool:
  match hit:
    case True{}: rest(Unit{})
    case False{}: False{}

def board_passes(knobs: Knobs, board: G.Board) -> Bool:
  passes(knobs, profile(board))

def holes_within(shape: Profile, most: Nat) -> Bool:
  Profile{top, holes, total, bump, cells} = shape
  Nat.is_le(holes, most)

def inside_ok(inner: Limit, +board: G.Board) -> Bool:
  match inner:
    case Unlimited{}: True{}
    case AtMost{most}: holes_within(profile(board), most)

# A board entered before the last piece: height at most mid and, when the
# inner limit is set, holes at most that limit.
def within_mid(knobs: Knobs, +board: G.Board) -> Bool:
  Knobs{height, holes, mid, beam, budget, inner, widen, kinds} = knobs
  and_then(Nat.is_le(G.height(O.rows(board)), mid), _ => inside_ok(inner, board))

# ---------------------------------------------------------------- family set

# A persistent search tree of boards ordered by hash and then by key. A tag's
# low three bits are its status: 1 pending, 2 solved (or alive while
# pruning), 3 unsolved, 4 removed. A prune set keeps a board index in the
# bits above (tag = status + 8 * index); walk tags are plain statuses.
# The key's five words sit in the node itself, so a lookup step touches one
# node; the key is compared only on a hash tie.
type BSet is Data:
  Tip{}
  Bin{left: BSet, hash: U32, a: U32, b: U32, c: U32, d: U32, e: U32, tag: U32, right: BSet}

def side(c: Cmp, +tag: U32, lt: Unit -> U32, gt: Unit -> U32) -> U32:
  match c:
    case LT{}: lt(Unit{})
    case GT{}: gt(Unit{})
    case EQ{}: tag

def by_hash(c: Cmp, +k: Pack, +a: U32, +b: U32, +c2: U32, +d: U32, +e: U32, +tag: U32,
  lt: Unit -> U32, gt: Unit -> U32) -> U32:
  match c:
    case LT{}: lt(Unit{})
    case GT{}: gt(Unit{})
    case EQ{}: side(key_cmp(k, Pack{a, b, c2, d, e}), tag, lt, gt)

def find_at(set: BSet, +h: U32, +k: Pack) -> U32:
  match set:
    case Tip{}: 0
    case Bin{left, +h2, +a, +b, +c, +d, +e, +tag, right}:
      by_hash(U32.cmp(h, h2), k, a, b, c, d, e, tag, _ => find_at(left, h, k), _ => find_at(right, h, k))

# Tag of a board, 0 when absent.
def find(set: BSet, +k: Pack) -> U32:
  find_at(set, hash(k, 0), k)

def order(+h: U32, +k: Pack, +h2: U32, +k2: Pack) -> Cmp:
  then_cmp(U32.cmp(h, h2), key_cmp(k, k2))

def rebuild(c: Cmp, +left: BSet, +h: U32, +a: U32, +b: U32, +c2: U32, +d: U32, +e: U32, +old: U32, +right: BSet,
  +tag: U32, lt: Unit -> BSet, gt: Unit -> BSet) -> BSet:
  match c:
    case LT{}: Bin{lt(Unit{}), h, a, b, c2, d, e, old, right}
    case GT{}: Bin{left, h, a, b, c2, d, e, old, gt(Unit{})}
    case EQ{}: Bin{left, h, a, b, c2, d, e, tag, right}

def insert_at(set: BSet, +h: U32, +a: U32, +b: U32, +c: U32, +d: U32, +e: U32, +tag: U32) -> BSet:
  match set:
    case Tip{}: Bin{Tip{}, h, a, b, c, d, e, tag, Tip{}}
    case Bin{+left, +h2, +p, +q, +r, +s, +t, +old, +right}:
      rebuild(order(h, Pack{a, b, c, d, e}, h2, Pack{p, q, r, s, t}), left, h2, p, q, r, s, t, old, right, tag,
        _ => insert_at(left, h, a, b, c, d, e, tag), _ => insert_at(right, h, a, b, c, d, e, tag))

def insert_key(set: BSet, +h: U32, k: Pack, +tag: U32) -> BSet:
  Pack{a, b, c, d, e} = k
  insert_at(set, h, a, b, c, d, e, tag)

# Insert a board or replace its tag.
def insert(set: BSet, +k: Pack, +tag: U32) -> BSet:
  insert_key(set, hash(k, 0), k, tag)

# A copy of the top `depth` levels sharing everything below. Each root search
# reads its own copy, so threads do not contend on the reference counts of
# the few nodes every lookup passes through.
def private(depth: Nat, set: BSet) -> BSet:
  match depth set:
    case 0n s: s
    case 1n+more Tip{}: Tip{}
    case 1n+ +more Bin{l, h, a, b, c, d, e, t, r}: Bin{private(more, l), h, a, b, c, d, e, t, private(more, r)}

def private_depth() -> Nat:
  12n

type Entry is Data:
  Entry{key: Pack, tag: U32}

def entries_at(set: BSet, acc: +List<Entry>) -> +List<Entry>:
  match set:
    case Tip{}: acc
    case Bin{left, h, a, b, c, d, e, tag, right}: Con{Entry{Pack{a, b, c, d, e}, tag}, entries_at(left, entries_at(right, acc))}

# Pre-order: inserting the entries again in this order rebuilds the same
# tree shape. (In-order output is sorted by hash, and inserting a sorted list
# would degenerate the tree into a list.)
def entries(set: BSet) -> +List<Entry>:
  entries_at(set, [])

def status(tag: U32) -> U32:
  U32.and(tag, 7)

def index_of(tag: U32) -> U32:
  U32.shrn(tag, 3n)

def live(tag: U32) -> Bool:
  +s = status(tag)
  Bool.or(U32.is_eq(s, 1), U32.is_eq(s, 2))

# ---------------------------------------------------------------- acceptance

# Known accepts the pending or solved members of the family that pass the
# knob predicate. Members always pass it when the knobs bound the family:
# walk members passed it when found (for the same knobs), and prune and
# sample set the knobs to the family's own maximum height and holes. So the
# predicate only spares lookups. Fresh accepts every board passing the knob
# predicate except boards the walk already failed to solve, and on the last
# piece of a bag it tries boards already in the family first.
#
# Trial (FamilyGrow's minimiser) accepts the live members and the trial
# boards (status 5) that pass the predicate, and on the last piece of a bag
# tries live members before trial boards, so a found strategy ends on as few
# trial boards as the walk can manage.
#
# Guided (Tetris/FamilyGuided.bend) wraps one of these acceptance modes and
# adds a hint: before the last piece of a bag the hint's move for the drawn
# piece and the remaining set is tried first, then the ranked beam.
type Mode is Data:
  Known{}
  Fresh{}
  Trial{}
  Guided{base: Mode, hint: Hint}

# A bag plan as a hint: one move per piece, or a second move while the
# partner piece is still in the bag after this one is drawn (the Rule of
# Tetris/FamilyPlan.bend). mid bounds the boards the hinted move may enter
# (at most 15, so they pack); it may differ from the beam's mid.
type HRule is Data:
  HRule{absent: P.AtlasMove, present: P.AtlasMove, partner: U32}

type Hint is Data:
  Hint{o: HRule, i: HRule, s: HRule, z: HRule, t: HRule, l: HRule, j: HRule, mid: Nat}

def hint_rule(piece: G.Piece, hint: Hint) -> HRule:
  match piece hint:
    case G.O{} Hint{o, i, s, z, t, l, j, mid}: o
    case G.I{} Hint{o, i, s, z, t, l, j, mid}: i
    case G.S{} Hint{o, i, s, z, t, l, j, mid}: s
    case G.Z{} Hint{o, i, s, z, t, l, j, mid}: z
    case G.T{} Hint{o, i, s, z, t, l, j, mid}: t
    case G.L{} Hint{o, i, s, z, t, l, j, mid}: l
    case G.J{} Hint{o, i, s, z, t, l, j, mid}: j

def hint_mid(hint: Hint) -> Nat:
  Hint{o, i, s, z, t, l, j, mid} = hint
  mid

# The hinted move for a piece drawn when `after` is the set still in the bag.
def rule_move(rule: HRule, +after: U32) -> P.AtlasMove:
  HRule{absent, present, partner} = rule
  Bool.pick(P.AtlasMove, U32.is_ne(U32.and(after, partner), 0), present, absent)

def hint_move(+hint: Hint, piece: G.Piece, +after: U32) -> P.AtlasMove:
  rule_move(hint_rule(piece, hint), after)

type Env is Data:
  Env{knobs: Knobs, mode: Mode, family: BSet}

# ---------------------------------------------------------------- sub-bags

# The piece set of every bag (Knobs.kinds; 127 for the standard 7-bag).
def knob_kinds(knobs: Knobs) -> U32:
  Knobs{height, holes, mid, beam, budget, inner, widen, kinds} = knobs
  kinds

def kinds_of(env: Env) -> U32:
  Env{knobs, mode, family} = env
  knob_kinds(knobs)

# The draw of a sub-bag game. G.draw (frozen) refills an exhausted bag to
# all seven kinds; draw_sub refills it to `kinds` and otherwise is G.draw:
# a piece is legal only while it is still in the bag, and drawing removes
# it. With kinds 127 it is G.draw. The search below never calls a draw: it
# walks the same (board, remaining) states directly, starting every bag at
# mask `kinds` (refill_sub(kinds, 0)) and removing each drawn kind.
def refill_sub(kinds: U32, mask: U32, exhausted: Bool) -> U32:
  match exhausted:
    case True{}: kinds
    case False{}: mask

def draw_sub(kinds: U32, state: G.State, +piece: G.Piece) -> Maybe<&2, G.Turn>:
  G.State{board, +remaining} = state
  +mask = refill_sub(kinds, remaining, U32.is_zero(remaining))
  G.draw_if(board, mask, piece, G.available(mask, piece))

def member_ok(mode: Mode, +tag: U32) -> Bool:
  match mode:
    case Known{}: live(tag)
    case Fresh{}: U32.is_ne(status(tag), 3)
    case Trial{}: Bool.or(live(tag), U32.is_eq(status(tag), 5))
    case Guided{inner, hint}: member_ok(inner, tag)

def accept_in(mode: Mode, +knobs: Knobs, family: BSet, +board: G.Board) -> Bool:
  and_then(board_passes(knobs, board), _ => member_ok(mode, find(family, pack(board))))

def accept(env: Env, +board: G.Board) -> Bool:
  Env{knobs, mode, family} = env
  accept_in(mode, knobs, family, board)

# Ranking on the last piece: family members first in Fresh and Trial modes.
def last_rank(mode: Mode, +tag: U32, +base: Nat) -> Nat:
  match mode:
    case Known{}: base
    case Fresh{}: Bool.pick(Nat, live(tag), base, Nat.add(base, Nat.mul(1000n, 1000n)))
    case Trial{}: Bool.pick(Nat, live(tag), base, Nat.add(base, Nat.mul(1000n, 1000n)))
    case Guided{inner, hint}: last_rank(inner, tag, base)

# ---------------------------------------------------------------- generator

type Cand is Data:
  Cand{move: P.AtlasMove, board: G.Board, key: Pack, rank: Nat}

type Where is Data:
  Before{}
  Same{}
  After{}

def where_of(less: Bool, same: Bool) -> Where:
  match less same:
    case True{} _: Before{}
    case False{} True{}: Same{}
    case False{} False{}: After{}

def where_cmp(c: Cmp, k1: Pack, k2: Pack) -> Where:
  match c:
    case LT{}: Before{}
    case GT{}: After{}
    case EQ{}: where_of(False{}, key_same(k1, k2))

def compare_cand(cand: Cand, head: Cand) -> Where:
  Cand{m1, b1, k1, +r1} = cand
  Cand{m2, b2, k2, +r2} = head
  where_cmp(Nat.cmp(r1, r2), k1, k2)

def place_cand(w: Where, +room: Nat, +cand: Cand, +head: Cand, +tail: +List<Cand>,
  later: Unit -> +List<Cand>) -> +List<Cand>:
  match w:
    case Before{}: Con{cand, List.take(&2, Cand, Con{head, tail}, room)}
    case Same{}: Con{head, tail}
    case After{}: Con{head, later(Unit{})}

# Sorted insertion that keeps at most width entries. Equal successors have
# equal rank, so a duplicate successor meets its twin and is dropped: the list
# holds one placement per exact successor board (hence per line count too).
def insert_cand(width: Nat, +cand: Cand, list: +List<Cand>) -> +List<Cand>:
  match width list:
    case 0n _: []
    case 1n+room Nil{}: [cand]
    case 1n+ +room Con{+head, +tail}:
      place_cand(compare_cand(cand, head), room, cand, head, tail, _ => insert_cand(room, cand, tail))

def keep_if(ok: Bool, +width: Nat, cand: Unit -> Cand, list: +List<Cand>) -> +List<Cand>:
  match ok:
    case True{}: insert_cand(width, cand(Unit{}), list)
    case False{}: list

def admit_last(ok: Bool, +mode: Mode, family: BSet, +width: Nat, +move: P.AtlasMove, +board: G.Board,
  +shape: Profile, list: +List<Cand>) -> +List<Cand>:
  match ok:
    case False{}: list
    case True{}:
      +key = pack(board)
      +tag = find(family, key)
      keep_if(member_ok(mode, tag), width, _ => Cand{move, board, key, last_rank(mode, tag, cost(shape))}, list)

def admit(env: Env, +width: Nat, last: Bool, +move: P.AtlasMove, +board: G.Board,
  list: +List<Cand>) -> +List<Cand>:
  Env{+knobs, +mode, family} = env
  match last:
    case False{}:
      keep_if(within_mid(knobs, board), width, _ => Cand{move, board, pack(board), cost(profile(board))}, list)
    case True{}:
      +shape = profile(board)
      admit_last(passes(knobs, shape), mode, family, width, move, board, shape, list)

def add_outcome(+env: Env, +width: Nat, +last: Bool, +move: P.AtlasMove, outcome: G.Outcome,
  list: +List<Cand>) -> +List<Cand>:
  match outcome:
    case G.Invalid{}: list
    case G.TopOut{}: list
    case G.Played{G.State{board, remaining}, lines}: admit(env, width, last, move, board, list)

def scan_columns(count: Nat, +column: Nat, +rotation: G.Rotation, +turn: G.Turn, +env: Env,
  +width: Nat, +last: Bool, list: +List<Cand>) -> +List<Cand>:
  match count:
    case 0n: list
    case 1n+more:
      +move : P.AtlasMove = P.AtlasMove{rotation, column}
      scan_columns(more, 1n+column, rotation, turn, env, width, last,
        add_outcome(env, width, last, move, P.play_move(turn, move), list))

def scan_rotations(rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn, +env: Env,
  +width: Nat, +last: Bool, list: +List<Cand>) -> +List<Cand>:
  match rotations:
    case Nil{}: list
    case Con{+rotation, rest}:
      scan_rotations(rest, piece, turn, env, width, last,
        scan_columns(Pre.starts(G.shape(piece, rotation)), 0n, rotation, turn, env, width, last, list))

def width_for(last: Bool, beam: Nat) -> Nat:
  match last beam:
    case True{} _: 64n
    case False{} 0n: 64n
    case False{} 1n+room: 1n+room

def width_of(env: Env, last: Bool) -> Nat:
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family} = env
  width_for(last, beam)

def drop_on(same: Bool, cand: Cand, rest: +List<Cand>, later: Unit -> +List<Cand>) -> +List<Cand>:
  match same:
    case True{}: rest
    case False{}: Con{cand, later(Unit{})}

def drop_key(+key: Pack, list: +List<Cand>) -> +List<Cand>:
  match list:
    case Nil{}: []
    case Con{Cand{move, board, +k, rank}, +rest}:
      drop_on(key_same(k, key), Cand{move, board, k, rank}, rest, _ => drop_key(key, rest))

def hinted_on(fits: Bool, +move: P.AtlasMove, +board: G.Board, list: +List<Cand>) -> +List<Cand>:
  match fits:
    case True{}:
      +key = pack(board)
      Con{Cand{move, board, key, 0n}, drop_key(key, list)}
    case False{}: list

def hinted(+mid: Nat, +limit: Limit, +move: P.AtlasMove, outcome: G.Outcome, list: +List<Cand>) -> +List<Cand>:
  match outcome:
    case G.Played{G.State{+board, remaining}, lines}:
      hinted_on(and_then(Nat.is_le(G.height(O.rows(board)), mid), _ => inside_ok(limit, board)), move, board, list)
    case _: list

def guide_mode(mode: Mode, +limit: Limit, +turn: G.Turn, list: +List<Cand>) -> +List<Cand>:
  match mode:
    case Guided{inner, +hint}:
      G.Turn{+board, +remaining, +piece} = turn
      +move = hint_move(hint, piece, remaining)
      hinted(hint_mid(hint), limit, move, P.play_move(G.Turn{board, remaining, piece}, move), list)
    case _: list

# Before the last piece a guided search puts the hinted move's board first
# (a valid play within the hint's mid and the knobs' inner hole limit), then
# the ranked beam without it.
def guide(env: Env, last: Bool, +turn: G.Turn, list: +List<Cand>) -> +List<Cand>:
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family} = env
  match last:
    case True{}: list
    case False{}: guide_mode(mode, inner, turn, list)

# The candidate generator: ranked placements for one visible turn, one per
# exact successor. Before the last piece it keeps the best `beam` successors
# that stay within `mid`; on the last piece it keeps every accepted one.
def ranked(+env: Env, turn: G.Turn) -> +List<Cand>:
  G.Turn{+board, +remaining, +piece} = turn
  +last = U32.is_zero(remaining)
  +now : G.Turn = G.Turn{board, remaining, piece}
  guide(env, last, now, scan_rotations(Pre.rotations(piece), piece, now, env, width_of(env, last), last, []))

def cand_moves(list: +List<Cand>) -> +List<P.AtlasMove>:
  match list:
    case Nil{}: []
    case Con{Cand{move, board, key, rank}, rest}: Con{move, cand_moves(rest)}

def cand_boards(list: +List<Cand>) -> +List<G.Board>:
  match list:
    case Nil{}: []
    case Con{Cand{move, board, key, rank}, rest}: Con{board, cand_boards(rest)}

def candidates(+env: Env, turn: G.Turn) -> +List<P.AtlasMove>:
  cand_moves(ranked(env, turn))

def successors(+env: Env, turn: G.Turn) -> +List<G.Board>:
  cand_boards(ranked(env, turn))

# The last piece of a bag needs only one accepted placement: the search
# stops at the first. (The ranked list in `successors` is nonempty exactly
# when one exists; the leaf walk uses that list to choose.)
def outcome_ok(+env: Env, outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{G.State{board, remaining}, lines}: accept(env, board)

def any_columns(count: Nat, +column: Nat, +rotation: G.Rotation, +turn: G.Turn, +env: Env) -> Bool:
  match count:
    case 0n: False{}
    case 1n+more:
      or_else(outcome_ok(env, P.play_move(turn, P.AtlasMove{rotation, column})),
        _ => any_columns(more, 1n+column, rotation, turn, env))

def any_rotations(rotations: +List<G.Rotation>, +piece: G.Piece, +turn: G.Turn, +env: Env) -> Bool:
  match rotations:
    case Nil{}: False{}
    case Con{+rotation, rest}:
      or_else(any_columns(Pre.starts(G.shape(piece, rotation)), 0n, rotation, turn, env),
        _ => any_rotations(rest, piece, turn, env))

def any_accepted(+env: Env, turn: G.Turn) -> Bool:
  G.Turn{+board, +remaining, +piece} = turn
  any_rotations(Pre.rotations(piece), piece, G.Turn{board, remaining, piece}, env)

# Plays the generator attempts for a piece: one per rotation and column.
def tries(piece: G.Piece) -> U32:
  match piece:
    case G.O{}: 9
    case G.I{}: 17
    case G.S{}: 17
    case G.Z{}: 17
    case _: 34

# Fail-first piece order: the pieces with the fewest good answers first.
def next_piece(+todo: U32) -> G.Piece:
  Bool.pick(G.Piece, U32.is_ne(U32.and(todo, 4), 0), G.S{},
    Bool.pick(G.Piece, U32.is_ne(U32.and(todo, 8), 0), G.Z{},
      Bool.pick(G.Piece, U32.is_ne(U32.and(todo, 2), 0), G.I{},
        Bool.pick(G.Piece, U32.is_ne(U32.and(todo, 16), 0), G.T{},
          Bool.pick(G.Piece, U32.is_ne(U32.and(todo, 32), 0), G.L{},
            Bool.pick(G.Piece, U32.is_ne(U32.and(todo, 64), 0), G.J{}, G.O{}))))))

# ---------------------------------------------------------------- memo

# Codes: 1 won, 2 lost or unknown, 3 won and already walked for leaves.
type Slot is Data:
  Free{}
  Used{key: Pack, mask: U32, code: U32}

type Ctx is Type:
  Ctx{memo: Array<Slot>, nodes: U32, plays: U32, lost: U32, leaves: +List<Pack>}

def memo_depth() -> Nat:
  16n

def probes() -> Nat:
  48n

def fresh() -> Ctx:
  Ctx{Array.new(Slot, memo_depth(), Free{}), 0, 0, 0, []}

# Widening keeps one memo across its stages and its exact stages need more
# room: 2^20 slots per root. A full memo only drops results (recomputed).
def wide_memo_depth() -> Nat:
  20n

def fresh_wide() -> Ctx:
  Ctx{Array.new(Slot, wide_memo_depth(), Free{}), 0, 0, 0, []}

def tick(ctx: Ctx) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  Ctx{memo, (nodes + 1 : U32), plays, lost, leaves}

def add_plays(ctx: Ctx, extra: U32) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  Ctx{memo, nodes, (plays + extra : U32), lost, leaves}

def lose(ctx: Ctx) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  Ctx{memo, nodes, plays, (lost + 1 : U32), leaves}

def add_leaf(ctx: Ctx, key: Pack) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  Ctx{memo, nodes, plays, lost, Con{key, leaves}}

def over_budget(env: Env, ctx: Ctx) -> Ctx & Bool:
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family} = env
  Ctx{memo, +nodes, plays, lost, leaves} = ctx
  (Ctx{memo, nodes, plays, lost, leaves}, U32.is_le(budget, nodes))

def look_hit(same: Bool, memo: Array<Slot>, code: U32,
  next: Array<Slot> -> Array<Slot> & U32) -> Array<Slot> & U32:
  match same:
    case True{}: (memo, code)
    case False{}: next(memo)

def look_slot(slot: Slot, memo: Array<Slot>, +key: Pack, +mask: U32,
  next: Array<Slot> -> Array<Slot> & U32) -> Array<Slot> & U32:
  match slot:
    case Free{}: (memo, 0)
    case Used{k, m, code}: look_hit(Bool.and(key_same(k, key), U32.is_eq(m, mask)), memo, code, next)

def look_pair(pair: Array<Slot> & Slot, +key: Pack, +mask: U32,
  next: Array<Slot> -> Array<Slot> & U32) -> Array<Slot> & U32:
  (memo, slot) = pair
  look_slot(slot, memo, key, mask, next)

def look(count: Nat, memo: Array<Slot>, +index: U32, +key: Pack, +mask: U32) -> Array<Slot> & U32:
  match count:
    case 0n: (memo, 0)
    case 1n+ +more:
      look_pair(Array.get(Slot, memo, index), key, mask, m => look(more, m, (index + 1 : U32), key, mask))

def with_memo(nodes: U32, plays: U32, lost: U32, leaves: +List<Pack>, pair: Array<Slot> & U32) -> Ctx & U32:
  (memo, code) = pair
  (Ctx{memo, nodes, plays, lost, leaves}, code)

# Code for (board, mask), 0 when absent.
def lookup(ctx: Ctx, +key: Pack, +mask: U32) -> Ctx & U32:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  with_memo(nodes, plays, lost, leaves, look(probes(), memo, hash(key, mask), key, mask))

def put_here(here: Bool, memo: Array<Slot>, +index: U32, +key: Pack, +mask: U32, +code: U32,
  next: Array<Slot> -> Array<Slot> & Bool) -> Array<Slot> & Bool:
  match here:
    case True{}: (Array.set(Slot, memo, index, Used{key, mask, code}), True{})
    case False{}: next(memo)

def put_slot(slot: Slot, memo: Array<Slot>, +index: U32, +key: Pack, +mask: U32, +code: U32,
  next: Array<Slot> -> Array<Slot> & Bool) -> Array<Slot> & Bool:
  match slot:
    case Free{}: (Array.set(Slot, memo, index, Used{key, mask, code}), True{})
    case Used{k, m, c}: put_here(Bool.and(key_same(k, key), U32.is_eq(m, mask)), memo, index, key, mask, code, next)

def put_pair(pair: Array<Slot> & Slot, +index: U32, +key: Pack, +mask: U32, +code: U32,
  next: Array<Slot> -> Array<Slot> & Bool) -> Array<Slot> & Bool:
  (memo, slot) = pair
  put_slot(slot, memo, index, key, mask, code, next)

def put(count: Nat, memo: Array<Slot>, +index: U32, +key: Pack, +mask: U32, +code: U32) -> Array<Slot> & Bool:
  match count:
    case 0n: (memo, False{})
    case 1n+ +more:
      put_pair(Array.get(Slot, memo, index), index, key, mask, code,
        m => put(more, m, (index + 1 : U32), key, mask, code))

def stored(nodes: U32, plays: U32, lost: U32, leaves: +List<Pack>, pair: Array<Slot> & Bool) -> Ctx:
  (memo, ok) = pair
  match ok:
    case True{}: Ctx{memo, nodes, plays, lost, leaves}
    case False{}: Ctx{memo, nodes, plays, (lost + 1 : U32), leaves}

def store(ctx: Ctx, +key: Pack, +mask: U32, +code: U32) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  stored(nodes, plays, lost, leaves, put(probes(), memo, hash(key, mask), key, mask, code))

# ---------------------------------------------------------------- search

type Work is Data:
  Node{board: G.Board, mask: U32}
  Pieces{board: G.Board, mask: U32, todo: U32}
  Moves{after: U32, boards: +List<G.Board>}

def branch(condition: Bool, ctx: Ctx, yes: Ctx -> Ctx & Bool, no: Ctx -> Ctx & Bool) -> Ctx & Bool:
  match condition:
    case True{}: yes(ctx)
    case False{}: no(ctx)

# Every piece must be answered: stop at the first failure.
def all_then(pair: Ctx & Bool, rest: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, ok) = pair
  match ok:
    case True{}: rest(ctx)
    case False{}: (ctx, False{})

# Some placement must win: stop at the first success.
def any_then(pair: Ctx & Bool, rest: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, ok) = pair
  match ok:
    case True{}: (ctx, True{})
    case False{}: rest(ctx)

def remember(+key: Pack, +mask: U32, pair: Ctx & Bool) -> Ctx & Bool:
  (ctx, ok) = pair
  match ok:
    case True{}: (store(ctx, key, mask, 1), True{})
    case False{}: (store(ctx, key, mask, 2), False{})

def budget_gate(pair: Ctx & Bool, go: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, over) = pair
  match over:
    case True{}: (lose(ctx), False{})
    case False{}: go(ctx)

def recall_on(zero: Bool, failed: Bool, +env: Env, ctx: Ctx, miss: Ctx -> Ctx & Bool) -> Ctx & Bool:
  match zero failed:
    case True{} _: budget_gate(over_budget(env, ctx), miss)
    case False{} True{}: (ctx, False{})
    case False{} False{}: (ctx, True{})

def recall(+env: Env, pair: Ctx & U32, miss: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, +code) = pair
  recall_on(U32.is_zero(code), U32.is_eq(code, 2), env, ctx, miss)

# One recursive machine: a node asks every remaining piece, a piece tries
# its ranked successors, and a successor is again a node. `fuel` bounds the
# nesting depth only; the work budget lives in the context.
def search(fuel: Nat, +env: Env, ctx: Ctx, work: Work) -> Ctx & Bool:
  match fuel work:
    case 0n _: (lose(ctx), False{})
    case 1n+ +more Node{+board, +mask}:
      +key = pack(board)
      branch(U32.is_zero(mask), ctx,
        c => (c, accept(env, board)),
        c => recall(env, lookup(c, key, mask),
          c2 => remember(key, mask, search(more, env, tick(c2), Pieces{board, mask, mask}))))
    case 1n+ +more Pieces{+board, +mask, +todo}:
      +piece = next_piece(todo)
      +after = U32.and(mask, U32.not(G.piece_mask(piece)))
      branch(U32.is_zero(todo), ctx,
        c => (c, True{}),
        c => all_then(branch(U32.is_zero(after), add_plays(c, tries(piece)),
            c1 => (c1, any_accepted(env, G.Turn{board, after, piece})),
            c1 => search(more, env, c1, Moves{after, successors(env, G.Turn{board, after, piece})})),
          c2 => search(more, env, c2, Pieces{board, mask, U32.and(todo, U32.not(G.piece_mask(piece)))})))
    case 1n+more Moves{after, Nil{}}: (ctx, False{})
    case 1n+ +more Moves{+after, Con{next, rest}}:
      any_then(search(more, env, ctx, Node{next, after}),
        c => search(more, env, c, Moves{after, rest}))

# ---------------------------------------------------------------- leaves

# Re-walk a won search. For each piece the walk takes the first ranked
# successor the memo records as won, exactly the one the search committed
# to, and records every exhausted-bag board it reaches.
type Walk is Data:
  Visit{board: G.Board, mask: U32}
  Each{board: G.Board, mask: U32, todo: U32}
  Pick{board: G.Board, mask: U32, todo: U32, after: U32, boards: +List<G.Board>}

def go(condition: Bool, ctx: Ctx, yes: Ctx -> Ctx, no: Ctx -> Ctx) -> Ctx:
  match condition:
    case True{}: yes(ctx)
    case False{}: no(ctx)

def visit_on(walked: Bool, won: Bool, ctx: Ctx, +key: Pack, +mask: U32, fresh: Ctx -> Ctx) -> Ctx:
  match walked won:
    case True{} _: ctx
    case False{} True{}: fresh(store(ctx, key, mask, 3))
    case False{} False{}: lose(ctx)

def visit_code(pair: Ctx & U32, +key: Pack, +mask: U32, fresh: Ctx -> Ctx) -> Ctx:
  (ctx, +code) = pair
  visit_on(U32.is_eq(code, 3), U32.is_eq(code, 1), ctx, key, mask, fresh)

# Leaves are recorded once: the walk marks (board, 0) in the memo, a mask
# the search never stores. A full memo only lets a duplicate through.
def marked(nodes: U32, plays: U32, lost: U32, leaves: +List<Pack>, pair: Array<Slot> & Bool) -> Ctx:
  (memo, ok) = pair
  Ctx{memo, nodes, plays, lost, leaves}

def mark(ctx: Ctx, +key: Pack) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  marked(nodes, plays, lost, leaves, put(probes(), memo, hash(key, 0), key, 0, 3))

def leaf_once(pair: Ctx & U32, +key: Pack) -> Ctx:
  (ctx, +code) = pair
  go(U32.is_eq(code, 3), ctx, c => c, c => add_leaf(mark(c, key), key))

# On the last piece every listed successor is accepted, so the walk may take
# any of them: it takes one already recorded as a leaf of this root when
# there is one (fewer distinct leaves), else the best ranked.
def chosen_if(hit: Bool, ctx: Ctx, +board: G.Board, next: Ctx -> Ctx & G.Board) -> Ctx & G.Board:
  match hit:
    case True{}: (ctx, board)
    case False{}: next(ctx)

def pick_marked(pair: Ctx & U32, +board: G.Board, next: Ctx -> Ctx & G.Board) -> Ctx & G.Board:
  (ctx, +code) = pair
  chosen_if(U32.is_eq(code, 3), ctx, board, next)

def choose_last(list: +List<G.Board>, ctx: Ctx, +first: G.Board) -> Ctx & G.Board:
  match list:
    case Nil{}: (ctx, first)
    case Con{+board, rest}: pick_marked(lookup(ctx, pack(board), 0), board, c => choose_last(rest, c, first))

def then_visit(pair: Ctx & G.Board, next: Ctx -> G.Board -> Ctx) -> Ctx:
  (ctx, board) = pair
  next(ctx, board)

def won_code(pair: Ctx & U32, yes: Ctx -> Ctx, no: Ctx -> Ctx) -> Ctx:
  (ctx, +code) = pair
  go(Bool.or(U32.is_eq(code, 1), U32.is_eq(code, 3)), ctx, yes, no)

def collect(fuel: Nat, +env: Env, ctx: Ctx, work: Walk) -> Ctx:
  match fuel work:
    case 0n _: lose(ctx)
    case 1n+ +more Visit{+board, +mask}:
      +key = pack(board)
      go(U32.is_zero(mask), ctx,
        c => leaf_once(lookup(c, key, 0), key),
        c => visit_code(lookup(c, key, mask), key, mask,
          c2 => collect(more, env, c2, Each{board, mask, mask})))
    case 1n+ +more Each{+board, +mask, +todo}:
      +piece = next_piece(todo)
      +after = U32.and(mask, U32.not(G.piece_mask(piece)))
      go(U32.is_zero(todo), ctx,
        c => c,
        c => collect(more, env, c, Pick{board, mask, todo, after, successors(env, G.Turn{board, after, piece})}))
    case 1n+ +more Pick{+board, +mask, +todo, after, Nil{}}:
      collect(more, env, lose(ctx), Each{board, mask, U32.and(todo, U32.not(G.piece_mask(next_piece(todo))))})
    case 1n+ +more Pick{+board, +mask, +todo, +after, Con{+next, +rest}}:
      +done = U32.and(todo, U32.not(G.piece_mask(next_piece(todo))))
      go(U32.is_zero(after), ctx,
        c => then_visit(choose_last(Con{next, rest}, c, next),
          c2 => last => collect(more, env, collect(more, env, c2, Visit{last, after}), Each{board, mask, done})),
        c => won_code(lookup(c, pack(next), after),
          c2 => collect(more, env, collect(more, env, c2, Visit{next, after}), Each{board, mask, done}),
          c2 => collect(more, env, c2, Pick{board, mask, todo, after, rest})))

# ---------------------------------------------------------------- roots

# Won carries every exhausted-bag board the committed strategy reaches.
# Unknown is a beam, budget or memo miss: it proves nothing about the game.
# out is True when the search did not finish: its (last) stage reached the
# budget, or the leaf walk of a won search lost track. The budget gate
# admits a miss only while nodes < budget, so out counts a search that
# ended exactly at the budget as unfinished too. With out False the search
# finished without a win: a "no" for the placement class the knobs allow
# (beam, mid, inner) against this acceptance test, never for the game.
type Outcome is Data:
  Won{leaves: +List<Pack>, nodes: U32, plays: U32, lost: U32}
  Unknown{nodes: U32, plays: U32, lost: U32, out: Bool}

def fuel() -> Nat:
  4096n

def budget_of(env: Env) -> U32:
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family} = env
  budget

# spent: the nodes of earlier widening stages (0 without widening).
def unknown(+budget: U32, +spent: U32, ctx: Ctx) -> Outcome:
  Ctx{memo, +nodes, plays, lost, leaves} = ctx
  Unknown{(spent + nodes : U32), plays, lost, U32.is_le(budget, nodes)}

def lost_of(ctx: Ctx) -> Ctx & U32:
  Ctx{memo, nodes, plays, +lost, leaves} = ctx
  (Ctx{memo, nodes, plays, lost, leaves}, lost)

# A walk that loses track (a memo miss or a piece with no recorded winner)
# may have skipped leaves, so the root is reported UNKNOWN instead.
def walked_if(clean: Bool, leaves: +List<Pack>, nodes: U32, plays: U32, lost: U32) -> Outcome:
  match clean:
    case True{}: Won{leaves, nodes, plays, lost}
    case False{}: Unknown{nodes, plays, lost, True{}}

def walked(before: U32, ctx: Ctx) -> Outcome:
  Ctx{memo, nodes, plays, +lost, leaves} = ctx
  walked_if(U32.is_eq(lost, before), leaves, nodes, plays, lost)

def walk_from(+env: Env, +board: G.Board, pair: Ctx & U32) -> Outcome:
  (ctx, +before) = pair
  walked(before, collect(fuel(), env, ctx, Visit{board, kinds_of(env)}))

def settle(+env: Env, +board: G.Board, pair: Ctx & Bool) -> Outcome:
  (ctx, ok) = pair
  match ok:
    case True{}: walk_from(env, board, lost_of(ctx))
    case False{}: unknown(budget_of(env), 0, ctx)

# ---------------------------------------------------------------- widening

# Iterative widening runs the search at beam 1, 2, 4, ... up to the knobs'
# beam (the top; 0 = all placements, reached after 16), each stage with the
# full per-stage budget, and stops at the first win. A stage depends only
# on the stages before it, so raising the top never loses a win found at a
# narrower beam. Between stages the memo keeps its wins (a strategy found
# at a narrower beam is a strategy at a wider one) and forgets its losses
# (a loss at a narrow beam is not a loss at a wider one): their slots keep
# the key with code 0, which reads as absent and is overwritten in place.
# The leaf walk of a win runs with the beam of the stage that won.

def with_beam(env: Env, +beam: Nat) -> Env:
  Env{Knobs{height, holes, mid, old, budget, inner, widen, kinds}, mode, family} = env
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family}

def top_of(env: Env) -> Nat:
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family} = env
  beam

def widen_of(env: Env) -> Bool:
  Env{Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, mode, family} = env
  widen

def next_beam(+beam: Nat, +top: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_eq(top, 0n),
    Bool.pick(Nat, Nat.is_le(16n, beam), 0n, Nat.add(beam, beam)),
    Nat.min(Nat.add(beam, beam), top))

def forget_code(+code: U32) -> U32:
  Bool.pick(U32, U32.is_eq(code, 2), 0, code)

def forget_slot(slot: Slot) -> Slot:
  match slot:
    case Free{}: Free{}
    case Used{key, mask, code}: Used{key, mask, forget_code(code)}

def forget(memo: Array<Slot>) -> Array<Slot>:
  match memo:
    case ALeaf{slot}: ALeaf{forget_slot(slot)}
    case ANode{xs, ys}: ANode{forget(xs), forget(ys)}

# The next stage's context and the node count of the stage that ended.
def restart(ctx: Ctx) -> Ctx & U32:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  (Ctx{forget(memo), 0, plays, lost, leaves}, nodes)

def restarted(pair: Ctx & U32, next: Ctx -> U32 -> Outcome) -> Outcome:
  (ctx, nodes) = pair
  next(ctx, nodes)

def add_nodes(ctx: Ctx, spent: U32) -> Ctx:
  Ctx{memo, nodes, plays, lost, leaves} = ctx
  Ctx{memo, (spent + nodes : U32), plays, lost, leaves}

def after_stage(pair: Ctx & Bool, +here: Env, +board: G.Board, +spent: U32, last: Bool,
  next: Ctx -> U32 -> Outcome) -> Outcome:
  (ctx, ok) = pair
  match ok last:
    case True{} _: walk_from(here, board, lost_of(add_nodes(ctx, spent)))
    case False{} True{}: unknown(budget_of(here), spent, ctx)
    case False{} False{}: restarted(restart(ctx), next)

def stages(count: Nat, +env: Env, +board: G.Board, +beam: Nat, +spent: U32, ctx: Ctx) -> Outcome:
  match count:
    case 0n: unknown(budget_of(env), spent, ctx)
    case 1n+more:
      +here = with_beam(env, beam)
      after_stage(search(fuel(), here, ctx, Node{board, kinds_of(here)}), here, board, spent, Nat.is_eq(beam, top_of(env)),
        c => n => stages(more, env, board, next_beam(beam, top_of(env)), (spent + n : U32), c))

def solve_own(widen: Bool, +env: Env, +board: G.Board) -> Outcome:
  match widen:
    case False{}: settle(env, board, search(fuel(), env, fresh(), Node{board, kinds_of(env)}))
    case True{}: stages(32n, env, board, 1n, 0, fresh_wide())

# Search one boundary board, whose next draw starts a full bag.
def solve(env: Env, +board: G.Board) -> Outcome:
  Env{knobs, mode, family} = env
  +own : Env = Env{knobs, mode, private(private_depth(), family)}
  solve_own(widen_of(own), own, board)

def won_flag(outcome: Outcome) -> Bool:
  match outcome:
    case Won{leaves, nodes, plays, lost}: True{}
    case Unknown{nodes, plays, lost, out}: False{}

# True for an Unknown whose search did not finish (see Outcome).
def out_flag(outcome: Outcome) -> Bool:
  match outcome:
    case Won{leaves, nodes, plays, lost}: False{}
    case Unknown{nodes, plays, lost, out}: out
