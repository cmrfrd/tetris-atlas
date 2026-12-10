# Pure walk and prune drivers for the closed-family search.
#
# walk: a worklist of boundary boards, starting from the empty board. Each
# board is first searched with Known acceptance (only boards already in the
# family), then, if that misses, with Fresh acceptance (the knob predicate).
# Every leaf of a found strategy that is new joins the worklist as pending.
# A board whose two searches both miss is unsolved: UNKNOWN, not lost.
#
# prune: greatest fixed point. Start from a seed (the solved boards, or every
# board of a walk checkpoint). Each board is searched with Known acceptance
# against the live set; a miss removes it, a win records the indices of the
# leaf boards its strategy reaches. A removal is sound for the fixed point
# because acceptance only shrinks. Round 1 checks every board; later rounds
# check only boards with a leaf removed in the round before (or leaves not
# recorded). A round that leaves nothing to check ends the prune. The result
# is a candidate only; FamilyReplay decides it.

import Base
import ./Game.bend as G
import ./FamilySearch.bend as F

# ---------------------------------------------------------------- queue

type Queue is Data:
  Queue{front: +List<F.Pack>, back: +List<F.Pack>}

def push(queue: Queue, +key: F.Pack) -> Queue:
  Queue{front, back} = queue
  Queue{front, Con{key, back}}

def normal(queue: Queue) -> Queue:
  match queue:
    case Queue{Nil{}, back}: Queue{List.reverse(&2, F.Pack, back), []}
    case Queue{Con{head, tail}, back}: Queue{Con{head, tail}, back}

def idle(queue: Queue) -> Bool:
  match queue:
    case Queue{Nil{}, Nil{}}: True{}
    case _: False{}

type Batch is Data:
  Batch{keys: +List<F.Pack>, queue: Queue}

def take(queue: Queue, acc: +List<F.Pack>, more: Queue -> +List<F.Pack> -> Batch) -> Batch:
  match queue:
    case Queue{Nil{}, back}: Batch{acc, Queue{[], back}}
    case Queue{Con{key, rest}, back}: more(Queue{rest, back}, Con{key, acc})

def pop_many(count: Nat, queue: Queue, acc: +List<F.Pack>) -> Batch:
  match count:
    case 0n: Batch{acc, queue}
    case 1n+more: take(normal(queue), acc, q => keys => pop_many(more, q, keys))

# ---------------------------------------------------------------- explore

type Explored is Data:
  Explored{key: F.Pack, outcome: F.Outcome, strict: Bool, plays: U32, nodes: U32}

def with_budget(knobs: F.Knobs, budget: U32) -> F.Knobs:
  F.Knobs{height, holes, mid, beam, old, inner, widen, kinds} = knobs
  F.Knobs{height, holes, mid, beam, budget, inner, widen, kinds}

def cost_of(outcome: F.Outcome) -> U32 & U32:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}: (plays, nodes)
    case F.Unknown{nodes, plays, lost, out}: (plays, nodes)

def total(first: U32 & U32, second: U32 & U32) -> U32 & U32:
  (a, b) = first
  (c, d) = second
  ((a + c : U32), (b + d : U32))

def explored(key: F.Pack, outcome: F.Outcome, strict: Bool, spent: U32 & U32) -> Explored:
  (plays, nodes) = spent
  Explored{key, outcome, strict, plays, nodes}

def second(+knobs: F.Knobs, +family: F.BSet, +key: F.Pack, first: F.Outcome) -> Explored:
  match first:
    case F.Won{leaves, +nodes, +plays, lost}:
      Explored{key, F.Won{leaves, nodes, plays, lost}, True{}, plays, nodes}
    case F.Unknown{nodes, plays, lost, out}:
      +fresh = F.solve(F.Env{knobs, F.Fresh{}, family}, F.unpack(key))
      explored(key, fresh, False{}, total((plays, nodes), cost_of(fresh)))

# Known first (when strict > 0), then Fresh.
def first(skip: Bool, +knobs: F.Knobs, +strict: U32, +family: F.BSet, +key: F.Pack) -> F.Outcome:
  match skip:
    case True{}: F.Unknown{0, 0, 0, True{}}
    case False{}: F.solve(F.Env{with_budget(knobs, strict), F.Known{}, family}, F.unpack(key))

def explore(+knobs: F.Knobs, +strict: U32, +family: F.BSet, +key: F.Pack) -> Explored:
  second(knobs, family, key, first(U32.is_zero(strict), knobs, strict, family, key))

# The independent roots of a batch run as parallel calls.
def explore_all(+knobs: F.Knobs, +strict: U32, +family: F.BSet, keys: +List<F.Pack>) -> +List<Explored>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = explore(knobs, strict, family, key) explore_all(knobs, strict, family, rest)
      Con{x, xs}

# ---------------------------------------------------------------- walk

def bit(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

type Stats is Data:
  Stats{roots: Nat, solved: Nat, strict: Nat, unsolved: Nat, pending: Nat, known: Nat, plays: Nat, nodes: Nat}

type Walker is Data:
  Walker{set: F.BSet, queue: Queue, stats: Stats}

def start() -> Walker:
  Walker{F.insert(F.Tip{}, F.pack(G.empty()), 1), Queue{[F.pack(G.empty())], []},
    Stats{0n, 0n, 0n, 0n, 1n, 1n, 0n, 0n}}

def discovered(stats: Stats) -> Stats:
  Stats{roots, solved, strict, unsolved, pending, known, plays, nodes} = stats
  Stats{roots, solved, strict, unsolved, 1n+pending, 1n+known, plays, nodes}

def add_leaf(absent: Bool, +key: F.Pack, walker: Walker) -> Walker:
  match absent:
    case False{}: walker
    case True{}:
      Walker{set, queue, stats} = walker
      Walker{F.insert(set, key, 1), push(queue, key), discovered(stats)}

def add_leaves(leaves: +List<F.Pack>, walker: Walker) -> Walker:
  match leaves:
    case Nil{}: walker
    case Con{+key, rest}:
      Walker{+set, queue, stats} = walker
      add_leaves(rest, add_leaf(U32.is_zero(F.find(set, key)), key, Walker{set, queue, stats}))

def counted(stats: Stats, +won: Bool, strict: Bool, plays: U32, nodes: U32) -> Stats:
  Stats{roots, solved, old_strict, unsolved, pending, known, old_plays, old_nodes} = stats
  Stats{1n+roots, Nat.add(solved, bit(won)), Nat.add(old_strict, bit(Bool.and(won, strict))),
    Nat.add(unsolved, bit(Bool.not(won))), Nat.sub(pending, 1n), known,
    Nat.add(old_plays, U32.to_nat(plays)), Nat.add(old_nodes, U32.to_nat(nodes))}

def absorb(walker: Walker, result: Explored) -> Walker:
  Walker{set, queue, stats} = walker
  Explored{+key, outcome, +strict, plays, nodes} = result
  match outcome:
    case F.Won{leaves, n, p, l}:
      add_leaves(leaves, Walker{F.insert(set, key, 2), queue, counted(stats, True{}, strict, plays, nodes)})
    case F.Unknown{n, p, l, o}:
      Walker{F.insert(set, key, 3), queue, counted(stats, False{}, strict, plays, nodes)}

def absorb_all(results: +List<Explored>, walker: Walker) -> Walker:
  match results:
    case Nil{}: walker
    case Con{result, rest}: absorb_all(rest, absorb(walker, result))

def walk_batch(+knobs: F.Knobs, +strict: U32, set: F.BSet, stats: Stats, batch: Batch) -> Walker:
  Batch{keys, queue} = batch
  +family = set
  absorb_all(explore_all(knobs, strict, family, keys), Walker{family, queue, stats})

# Search up to `width` pending boards in parallel and fold in their results.
def walk_step(+knobs: F.Knobs, +strict: U32, +width: Nat, walker: Walker) -> Walker:
  Walker{set, queue, stats} = walker
  walk_batch(knobs, strict, set, stats, pop_many(width, queue, []))

def walk_idle(walker: Walker) -> Bool:
  Walker{set, queue, stats} = walker
  idle(queue)

# Rebuild a walker from checkpoint entries: pending boards rejoin the queue.
def tally(+tag: U32, stats: Stats) -> Stats:
  Stats{roots, solved, strict, unsolved, pending, known, plays, nodes} = stats
  +two = U32.is_eq(tag, 2)
  +three = U32.is_eq(tag, 3)
  Stats{Nat.add(roots, bit(Bool.or(two, three))), Nat.add(solved, bit(two)), strict,
    Nat.add(unsolved, bit(three)), Nat.add(pending, bit(U32.is_eq(tag, 1))), 1n+known, plays, nodes}

def restored_into(entries: +List<F.Entry>, set: F.BSet) -> F.BSet:
  match entries:
    case Nil{}: set
    case Con{F.Entry{+key, +tag}, rest}: restored_into(rest, F.insert(set, key, tag))

def enqueue_if(pending: Bool, +key: F.Pack, queue: Queue) -> Queue:
  match pending:
    case True{}: push(queue, key)
    case False{}: queue

def restore(walker: Walker, entry: F.Entry) -> Walker:
  Walker{set, queue, stats} = walker
  F.Entry{+key, +tag} = entry
  Walker{F.insert(set, key, tag), enqueue_if(U32.is_eq(tag, 1), key, queue), tally(tag, stats)}

# A checkpoint's boards with their walk tags, for a fixed-family bench.
def restored_set(entries: +List<F.Entry>) -> F.BSet:
  restored_into(entries, F.Tip{})

def empty_walker() -> Walker:
  Walker{F.Tip{}, Queue{[], []}, Stats{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n}}

# ---------------------------------------------------------------- prune

# Seeds. Solved: the solved boards of a walk checkpoint. All: every board of
# a walk checkpoint, pending, solved or unsolved. Resume: a prune checkpoint,
# whose tag 1 rows still await this round's check and tag 2 rows passed a
# check whose leaves were not saved.
type Seed is Data:
  Solved{}
  All{}
  Resume{}

def seed_keeps(seed: Seed, +tag: U32) -> Bool:
  match seed:
    case Solved{}: U32.is_eq(tag, 2)
    case All{}: Bool.and(U32.is_ne(tag, 0), U32.is_le(tag, 3))
    case Resume{}: Bool.or(U32.is_eq(tag, 1), U32.is_eq(tag, 2))

def seed_queues(seed: Seed, +tag: U32) -> Bool:
  match seed:
    case Resume{}: U32.is_eq(tag, 1)
    case _: True{}

# A board that passed its last check. known: leaves holds the index of every
# exhausted-bag board its found strategy reaches. A board without known
# leaves is checked again at the next round end.
type Held is Data:
  Held{key: F.Pack, known: Bool, leaves: +List<U32>}

# set: tag = status + 8 * index, status 2 live, 4 removed. todo: boards still
# to check in this round. held: live boards that passed. gone: indices
# removed in this round. stored: leaf indices held, at most leaf_budget().
# Every live board is in todo or held.
type Pruner is Data:
  Pruner{set: F.BSet, todo: +List<F.Pack>, held: +List<Held>, gone: +List<U32>,
    round: Nat, removed: Nat, live: Nat, plays: Nat, checks: Nat, stored: Nat}

# Leaf indices kept across all held boards. A list cell costs 16 bytes in
# the native runtime, so this is 4 GiB; a board passing once the budget is
# spent is held without leaves and checked again at the next round end.
def leaf_budget() -> Nat:
  Nat.mul(256n, Nat.mul(1024n, 1024n))

def b32(value: Bool) -> U32:
  match value:
    case True{}: 1
    case False{}: 0

def tag_at(+index: U32) -> U32:
  U32.or(2, U32.shln(index, 3n))

def seed_add(keep: Bool, queue: Bool, +key: F.Pack, +index: U32, pruner: Pruner) -> Pruner:
  match keep queue:
    case False{} _: pruner
    case True{} True{}:
      Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
      Pruner{F.insert(set, key, tag_at(index)), Con{key, todo}, held, gone, round, removed, 1n+live, plays, checks, stored}
    case True{} False{}:
      Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
      Pruner{F.insert(set, key, tag_at(index)), todo, Con{Held{key, False{}, []}, held}, gone, round, removed,
        1n+live, plays, checks, stored}

def seed_from(entries: +List<F.Entry>, +seed: Seed, +index: U32, pruner: Pruner) -> Pruner:
  match entries:
    case Nil{}: pruner
    case Con{F.Entry{+key, +tag}, rest}:
      +keep = seed_keeps(seed, tag)
      seed_from(rest, seed, (index + b32(keep) : U32),
        seed_add(keep, seed_queues(seed, tag), key, index, pruner))

def prune_start(seed: Seed, entries: +List<F.Entry>) -> Pruner:
  seed_from(entries, seed, 0, Pruner{F.Tip{}, [], [], [], 1n, 0n, 0n, 0n, 0n, 0n})

# The seed's own maximum height and holes: with these as the knobs, the
# knob predicate in Known acceptance rejects no member of the seed.
def widen(keep: Bool, shape: F.Profile, acc: Nat & Nat) -> Nat & Nat:
  match keep:
    case False{}: acc
    case True{}:
      F.Profile{t, h, total, bump, cells} = shape
      (top, holes) = acc
      (Nat.max(top, t), Nat.max(holes, h))

def seed_bounds(entries: +List<F.Entry>, +seed: Seed, acc: Nat & Nat) -> Nat & Nat:
  match entries:
    case Nil{}: acc
    case Con{F.Entry{key, +tag}, rest}:
      seed_bounds(rest, seed, widen(seed_keeps(seed, tag), F.profile(F.unpack(key)), acc))

def with_bounds(knobs: F.Knobs, pair: Nat & Nat) -> F.Knobs:
  F.Knobs{height, holes, mid, beam, budget, inner, widen, kinds} = knobs
  (top, most) = pair
  F.Knobs{top, most, mid, beam, budget, inner, widen, kinds}

def bounded(+seed: Seed, knobs: F.Knobs, entries: +List<F.Entry>) -> F.Knobs:
  with_bounds(knobs, seed_bounds(entries, seed, (0n, 0n)))

def leaf_indices(+set: F.BSet, leaves: +List<F.Pack>) -> +List<U32>:
  match leaves:
    case Nil{}: []
    case Con{+key, rest}: Con{F.index_of(F.find(set, key)), leaf_indices(set, rest)}

def held_as(fits: Bool, +key: F.Pack, +count: Nat, indices: +List<U32>) -> Held & Nat:
  match fits:
    case True{}: (Held{key, True{}, indices}, count)
    case False{}: (Held{key, False{}, []}, 0n)

def keep_held(pair: Held & Nat, pruner: Pruner, plays: U32) -> Pruner:
  (one, +count) = pair
  Pruner{set, todo, held, gone, round, removed, live, old, checks, stored} = pruner
  Pruner{set, todo, Con{one, held}, gone, round, removed, live, Nat.add(old, U32.to_nat(plays)), 1n+checks,
    Nat.add(stored, count)}

def room(pruner: Pruner) -> Pruner & Nat:
  Pruner{set, todo, held, gone, round, removed, live, plays, checks, +stored} = pruner
  (Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored}, Nat.sub(leaf_budget(), stored))

def kept_in(pair: Pruner & Nat, +key: F.Pack, indices: +List<U32>, plays: U32) -> Pruner:
  (pruner, +free) = pair
  +all = indices
  +count = List.length(&2, U32, all)
  keep_held(held_as(Nat.is_le(count, free), key, count, all), pruner, plays)

def set_copy(pruner: Pruner) -> Pruner & F.BSet:
  Pruner{+set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  (Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored}, set)

def kept_with(pair: Pruner & F.BSet, +key: F.Pack, leaves: +List<F.Pack>, plays: U32) -> Pruner:
  (pruner, set) = pair
  kept_in(room(pruner), key, leaf_indices(set, leaves), plays)

def kept(pruner: Pruner, +key: F.Pack, leaves: +List<F.Pack>, plays: U32) -> Pruner:
  kept_with(set_copy(pruner), key, leaves, plays)

def dropped(pruner: Pruner, +key: F.Pack, plays: U32) -> Pruner:
  Pruner{+set, todo, held, gone, round, removed, live, old, checks, stored} = pruner
  +tag = F.find(set, key)
  Pruner{F.insert(set, key, U32.or(U32.and(tag, U32.not(7)), 4)), todo, held, Con{F.index_of(tag), gone}, round,
    1n+removed, Nat.sub(live, 1n), Nat.add(old, U32.to_nat(plays)), 1n+checks, stored}

def judged(pruner: Pruner, result: Explored) -> Pruner:
  Explored{+key, outcome, strict, plays, nodes} = result
  match outcome:
    case F.Won{leaves, n, p, l}: kept(pruner, key, leaves, plays)
    case F.Unknown{n, p, l, o}: dropped(pruner, key, plays)

def judge_all(results: +List<Explored>, pruner: Pruner) -> Pruner:
  match results:
    case Nil{}: pruner
    case Con{result, rest}: judge_all(rest, judged(pruner, result))

# Membership in the current live set is the only acceptance while pruning.
def recheck(+knobs: F.Knobs, +family: F.BSet, +key: F.Pack) -> Explored:
  +outcome = F.solve(F.Env{knobs, F.Known{}, family}, F.unpack(key))
  explored(key, outcome, True{}, cost_of(outcome))

def recheck_all(+knobs: F.Knobs, +family: F.BSet, keys: +List<F.Pack>) -> +List<Explored>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = recheck(knobs, family, key) recheck_all(knobs, family, rest)
      Con{x, xs}

# The scheduler deals each task of a parallel call to a core once and never
# moves it, so a fork over a list's head and tail (recheck_all) leaves most
# roots of a batch on one core. recheck_par halves the batch at every level
# instead, so each core gets a share. Results keep the order of `keys`.
def recheck_tree(fuel: Nat, +knobs: F.Knobs, +family: F.BSet, count: Nat, keys: +List<F.Pack>) -> +List<Explored>:
  match fuel count:
    case 0n _: recheck_all(knobs, family, keys)
    case _ 0n: recheck_all(knobs, family, keys)
    case _ 1n: recheck_all(knobs, family, keys)
    case 1n+ +more 2n+ +rest:
      +half = Nat.div(2n+rest, 2n)
      +all = keys
      a b = recheck_tree(more, knobs, family, half, List.take(&2, F.Pack, all, half)) recheck_tree(more, knobs, family, Nat.sub(2n+rest, half), List.drop(&2, F.Pack, all, half))
      List.append(&2, Explored, a, b)

def recheck_par(+knobs: F.Knobs, +family: F.BSet, keys: +List<F.Pack>) -> +List<Explored>:
  +all = keys
  +count = List.length(&2, F.Pack, all)
  recheck_tree(count, knobs, family, count, all)

def prune_batch(+knobs: F.Knobs, pruner: Pruner, batch: Batch) -> Pruner:
  Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  Batch{keys, queue} = batch
  Queue{front, back} = queue
  +family = set
  judge_all(recheck_par(knobs, family, keys), Pruner{family, front, held, gone, round, removed, live, plays, checks, stored})

# Check up to `width` boards of the current round against the live set as it
# stands at the start of the batch, which contains the fixed point.
def prune_step(+knobs: F.Knobs, +width: Nat, pruner: Pruner) -> Pruner:
  Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  prune_batch(knobs, Pruner{set, [], held, gone, round, removed, live, plays, checks, stored},
    pop_many(width, Queue{todo, []}, []))

# Indices removed in a round, in a search tree ordered by a bijective mix of
# the index (so the tree stays shallow whatever the removal order).
type ISet is Data:
  ITip{}
  IBin{left: ISet, at: U32, right: ISet}

def spread(index: U32) -> U32:
  F.mix(2166136261, index)

def ihas_on(c: Cmp, lt: Unit -> Bool, gt: Unit -> Bool) -> Bool:
  match c:
    case LT{}: lt(Unit{})
    case GT{}: gt(Unit{})
    case EQ{}: True{}

def ihas(set: ISet, +at: U32) -> Bool:
  match set:
    case ITip{}: False{}
    case IBin{left, +here, right}: ihas_on(U32.cmp(at, here), _ => ihas(left, at), _ => ihas(right, at))

def iput_on(c: Cmp, +left: ISet, +here: U32, +right: ISet, lt: Unit -> ISet, gt: Unit -> ISet) -> ISet:
  match c:
    case LT{}: IBin{lt(Unit{}), here, right}
    case GT{}: IBin{left, here, gt(Unit{})}
    case EQ{}: IBin{left, here, right}

def iput(set: ISet, +at: U32) -> ISet:
  match set:
    case ITip{}: IBin{ITip{}, at, ITip{}}
    case IBin{+left, +here, +right}:
      iput_on(U32.cmp(at, here), left, here, right, _ => iput(left, at), _ => iput(right, at))

def iset_of(indices: +List<U32>, set: ISet) -> ISet:
  match indices:
    case Nil{}: set
    case Con{index, rest}: iset_of(rest, iput(set, spread(index)))

def or_else(hit: Bool, rest: Unit -> Bool) -> Bool:
  match hit:
    case True{}: True{}
    case False{}: rest(Unit{})

def any_gone(leaves: +List<U32>, +gone: ISet) -> Bool:
  match leaves:
    case Nil{}: False{}
    case Con{index, rest}: or_else(ihas(gone, spread(index)), _ => any_gone(rest, gone))

type Split is Data:
  Split{todo: +List<F.Pack>, held: +List<Held>, freed: Nat}

def split_one(dirty: Bool, held: Held, split: Split) -> Split:
  match dirty:
    case True{}:
      Held{key, known, leaves} = held
      Split{todo, keep, freed} = split
      Split{Con{key, todo}, keep, Nat.add(freed, List.length(&2, U32, leaves))}
    case False{}:
      Split{todo, keep, freed} = split
      Split{todo, Con{held, keep}, freed}

def is_dirty(+gone: ISet, held: Held) -> Bool & Held:
  Held{key, +known, +leaves} = held
  (Bool.or(Bool.not(known), any_gone(leaves, gone)), Held{key, known, leaves})

def split_pair(pair: Bool & Held, split: Split) -> Split:
  (dirty, held) = pair
  split_one(dirty, held, split)

# Round end: a held board is checked again only when its leaves are unknown
# or one of them was removed in this round. Every other held board still
# wins with the strategy it found, whose leaves all remain live.
def split_held(held: +List<Held>, +gone: ISet, split: Split) -> Split:
  match held:
    case Nil{}: split
    case Con{one, rest}: split_held(rest, gone, split_pair(is_dirty(gone, one), split))

def regrouped(split: Split, set: F.BSet, round: Nat, live: Nat, plays: Nat, checks: Nat, stored: Nat) -> Pruner:
  Split{fresh, keep, freed} = split
  Pruner{set, fresh, keep, [], 1n+round, 0n, live, plays, checks, Nat.sub(stored, freed)}

def next_round(pruner: Pruner) -> Pruner:
  Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  regrouped(split_held(held, iset_of(gone, ITip{}), Split{[], [], 0n}), set, round, live, plays, checks, stored)

type Phase is Data:
  Running{}
  RoundDone{}
  Emptied{}

def phase_of(todo_empty: Bool, live: Nat) -> Phase:
  match todo_empty live:
    case False{} _: Running{}
    case True{} 0n: Emptied{}
    case True{} _: RoundDone{}

def phase(pruner: Pruner) -> Phase:
  Pruner{set, +todo, held, gone, round, removed, +live, plays, checks, stored} = pruner
  phase_of(List.is_empty(&2, F.Pack, todo), live)

def cons_if(keep: Bool, key: F.Pack, rest: +List<F.Pack>) -> +List<F.Pack>:
  match keep:
    case True{}: Con{key, rest}
    case False{}: rest

def live_keys(entries: +List<F.Entry>) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, +tag}, rest}: cons_if(U32.is_eq(F.status(tag), 2), key, live_keys(rest))

def live_boards(set: F.BSet) -> +List<F.Pack>:
  live_keys(F.entries(set))

# Checkpoint rows: tag 1 for boards still to check, tag 2 for held boards.
def held_keys(held: +List<Held>) -> +List<F.Pack>:
  match held:
    case Nil{}: []
    case Con{Held{key, known, leaves}, rest}: Con{key, held_keys(rest)}

def tagged(keys: +List<F.Pack>, +tag: U32, rest: +List<F.Entry>) -> +List<F.Entry>:
  match keys:
    case Nil{}: rest
    case Con{key, more}: Con{F.Entry{key, tag}, tagged(more, tag, rest)}

def pruner_rows(+pruner: Pruner) -> +List<F.Entry>:
  Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  tagged(todo, 1, tagged(held_keys(held), 2, []))

def leaf_total(held: +List<Held>) -> Nat:
  match held:
    case Nil{}: 0n
    case Con{Held{key, known, leaves}, rest}: Nat.add(List.length(&2, U32, leaves), leaf_total(rest))

# Entry: wins(7, Game.init()) against the live set, as a Known search from
# the empty board with a fresh bag.
def entry(+knobs: F.Knobs, +set: F.BSet) -> F.Outcome:
  F.solve(F.Env{knobs, F.Known{}, set}, G.empty())

# ---------------------------------------------------------------- shard

# One shard of a Jacobi prune round, for process-level parallelism: the
# family is the whole seed and never changes during the round, and the shard
# checks the seed members whose position among the kept entries is R modulo
# M. Since every check sees the same family, the survivors of a round do not
# depend on M, R, the batch width or the order of checks; the union over
# R < M of the shard survivors is the round's survivor set.
def shard_of(entries: +List<F.Entry>, +seed: Seed, +index: U32, +r: U32, +m: U32) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{+key, +tag}, rest}:
      +keep = seed_keeps(seed, tag)
      cons_if(Bool.and(keep, U32.is_eq(U32.mod(index, m), r)), key,
        shard_of(rest, seed, (index + b32(keep) : U32), r, m))

# won: the checked boards that won into the family (newest first).
type Sweep is Data:
  Sweep{won: +List<F.Pack>, survived: Nat, checked: Nat, plays: Nat}

def swept_one(result: Explored, sweep: Sweep) -> Sweep:
  Explored{key, +outcome, strict, plays, nodes} = result
  Sweep{won, survived, checked, total} = sweep
  +hit = F.won_flag(outcome)
  Sweep{cons_if(hit, key, won), Nat.add(survived, bit(hit)), 1n+checked, Nat.add(total, U32.to_nat(plays))}

def swept(results: +List<Explored>, sweep: Sweep) -> Sweep:
  match results:
    case Nil{}: sweep
    case Con{result, rest}: swept(rest, swept_one(result, sweep))

def sweep_batch(+knobs: F.Knobs, +family: F.BSet, keys: +List<F.Pack>, sweep: Sweep) -> Sweep:
  swept(recheck_par(knobs, family, keys), sweep)


# ---------------------------------------------------------------- sample, bench

# Counts by walk status (1 pending, 2 solved, 3 unsolved): boards tried and
# boards won. The leaves count only won boards. out counts the boards whose
# search did not finish (F.out_flag): tried - won - out finished without a
# win for the knobs' placement class.
type Tally is Data:
  Tally{n1: U32, w1: U32, n2: U32, w2: U32, n3: U32, w3: U32, strict: U32, leaves: Nat, plays: Nat, nodes: Nat,
    out: U32}

def leaf_count(outcome: F.Outcome) -> Nat:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}: List.length(&2, F.Pack, leaves)
    case F.Unknown{nodes, plays, lost, out}: 0n

def tally_one(tally: Tally, +tag: U32, result: Explored) -> Tally:
  Tally{n1, w1, n2, w2, n3, w3, old_strict, old_leaves, old_plays, old_nodes, old_out} = tally
  Explored{key, +outcome, +strict, plays, nodes} = result
  +won = F.won_flag(outcome)
  +one = U32.is_eq(tag, 1)
  +two = U32.is_eq(tag, 2)
  +three = U32.is_eq(tag, 3)
  Tally{(n1 + b32(one) : U32), (w1 + b32(Bool.and(one, won)) : U32),
    (n2 + b32(two) : U32), (w2 + b32(Bool.and(two, won)) : U32),
    (n3 + b32(three) : U32), (w3 + b32(Bool.and(three, won)) : U32),
    (old_strict + b32(Bool.and(won, strict)) : U32), Nat.add(old_leaves, leaf_count(outcome)),
    Nat.add(old_plays, U32.to_nat(plays)), Nat.add(old_nodes, U32.to_nat(nodes)),
    (old_out + b32(F.out_flag(outcome)) : U32)}

def tally_all(tags: +List<U32>, results: +List<Explored>, tally: Tally) -> Tally:
  match tags results:
    case Con{+tag, more} Con{result, rest}: tally_all(more, rest, tally_one(tally, tag, result))
    case _ _: tally

def entry_keys(entries: +List<F.Entry>) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, tag}, rest}: Con{key, entry_keys(rest)}

def entry_tags(entries: +List<F.Entry>) -> +List<U32>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, tag}, rest}: Con{tag, entry_tags(rest)}

# Known: membership only (sample). Otherwise the walk's Known-then-Fresh
# search with the given strict budget (bench). The family never changes.
def judge_batch(+knobs: F.Knobs, +known: Bool, +strict: U32, +family: F.BSet, keys: +List<F.Pack>) -> +List<Explored>:
  match known:
    case True{}: recheck_par(knobs, family, keys)
    case False{}: explore_all(knobs, strict, family, keys)

def run_fixed(fuel: Nat, +knobs: F.Knobs, +known: Bool, +strict: U32, +family: F.BSet, +width: Nat,
  entries: +List<F.Entry>, tally: Tally) -> Tally:
  match fuel entries:
    case 0n _: tally
    case _ Nil{}: tally
    case 1n+more Con{+head, +tail}:
      +batch = List.take(&2, F.Entry, Con{head, tail}, width)
      run_fixed(more, knobs, known, strict, family, width, List.drop(&2, F.Entry, Con{head, tail}, width),
        tally_all(entry_tags(batch), judge_batch(knobs, known, strict, family, entry_keys(batch)), tally))

# Selection sampling (Knuth's algorithm S): entry i is taken when a mix of
# (rng, i) modulo the entries left is below the picks still needed, which
# yields exactly min(need, count) entries, each subset equally likely up to
# the quality of the mix.
def pick_on(take: Bool, entry: F.Entry, rest: Unit -> +List<F.Entry>) -> +List<F.Entry>:
  match take:
    case True{}: Con{entry, rest(Unit{})}
    case False{}: rest(Unit{})

def pick(entries: +List<F.Entry>, +rng: U32, +index: U32, +left: U32, +need: U32) -> +List<F.Entry>:
  match entries:
    case Nil{}: []
    case Con{entry, rest}:
      +take = U32.is_lt(U32.mod(F.mix(rng, index), left), need)
      pick_on(take, entry, _ => pick(rest, rng, (index + 1 : U32), (left - 1 : U32), (need - b32(take) : U32)))

def count32(entries: +List<F.Entry>) -> U32:
  match entries:
    case Nil{}: 0
    case Con{entry, rest}: (count32(rest) + 1 : U32)

def keep_seeded(entries: +List<F.Entry>, +seed: Seed) -> +List<F.Entry>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{+key, +tag}, rest}:
      pick_on(seed_keeps(seed, tag), F.Entry{key, tag}, _ => keep_seeded(rest, seed))

def sample_of(entries: +List<F.Entry>, +rng: U32, +need: U32) -> +List<F.Entry>:
  +all = entries
  pick(all, rng, 0, count32(all), need)

# The family a sample is tested against: the seed's boards, all live.
def set_of(pruner: Pruner) -> F.BSet:
  Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  set

def seed_set(+seed: Seed, entries: +List<F.Entry>) -> F.BSet:
  set_of(prune_start(seed, entries))

def pending_on(stop: Bool, hit: Bool, entry: F.Entry, yes: Unit -> +List<F.Entry>,
  no: Unit -> +List<F.Entry>) -> +List<F.Entry>:
  match stop hit:
    case True{} _: []
    case False{} True{}: Con{entry, yes(Unit{})}
    case False{} False{}: no(Unit{})

# The first `count` pending boards in file order.
def first_pending(entries: +List<F.Entry>, +count: Nat) -> +List<F.Entry>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{+key, +tag}, +rest}:
      pending_on(Nat.is_eq(count, 0n), U32.is_eq(tag, 1), F.Entry{key, tag},
        _ => first_pending(rest, Nat.sub(count, 1n)), _ => first_pending(rest, count))

# ---------------------------------------------------------------- text

def column_words(board: G.Board) -> +List<String>:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  [U32.show(a), U32.show(b), U32.show(c), U32.show(d), U32.show(e),
   U32.show(f), U32.show(g), U32.show(h), U32.show(i), U32.show(j)]

# Checkpoint row: tag and the ten raw columns (bit 0 is the floor).
def entry_line(entry: F.Entry) -> String:
  F.Entry{key, tag} = entry
  String.join(Con{U32.show(tag), column_words(F.unpack(key))}, " ") ++ "\n"

# Family row: the ten raw columns only.
def family_line(key: F.Pack) -> String:
  String.join(column_words(F.unpack(key)), " ") ++ "\n"

def numbers_from(value: Maybe<&2, U32>, rest: Maybe<&2, +List<U32>>) -> Maybe<&2, +List<U32>>:
  match value rest:
    case Some{x} Some{xs}: Some{Con{x, xs}}
    case _ _: None{}

def numbers(fields: +List<String>) -> Maybe<&2, +List<U32>>:
  match fields:
    case Nil{}: Some{[]}
    case Con{field, rest}: numbers_from(U32.read(field), numbers(rest))

# A checkpoint row, or a family row (ten columns, read with tag 1).
def entry_of(values: Maybe<&2, +List<U32>>) -> Maybe<&2, F.Entry>:
  match values:
    case Some{[t, a, b, c, d, e, f, g, h, i, j]}:
      Some{F.Entry{F.pack(G.Board{a, b, c, d, e, f, g, h, i, j}), t}}
    case Some{[a, b, c, d, e, f, g, h, i, j]}:
      Some{F.Entry{F.pack(G.Board{a, b, c, d, e, f, g, h, i, j}), 1}}
    case _: None{}

def parse_entry(line: String) -> Maybe<&2, F.Entry>:
  entry_of(numbers(String.split(String.trim(line), ' ')))
