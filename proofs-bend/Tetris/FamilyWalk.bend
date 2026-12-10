# Pure walk and prune drivers for the closed-family search.
#
# walk: a worklist of boundary boards, starting from the empty board. Each
# board is first searched with Known acceptance (only boards already in the
# family), then, if that misses, with Fresh acceptance (the knob predicate).
# Every leaf of a found strategy that is new joins the worklist as pending.
# A board whose two searches both miss is unsolved: UNKNOWN, not lost.
#
# prune: greatest fixed point. Start from the solved boards. In each round
# every live board is searched again with Known acceptance against the
# current live set; a miss removes it. A removal is sound for the fixed
# point because acceptance only shrinks. A round with no removal ends the
# prune. The result is a candidate only; FamilyReplay decides it.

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
  F.Knobs{height, holes, mid, beam, old} = knobs
  F.Knobs{height, holes, mid, beam, budget}

def cost_of(outcome: F.Outcome) -> U32 & U32:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}: (plays, nodes)
    case F.Unknown{nodes, plays, lost}: (plays, nodes)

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
    case F.Unknown{nodes, plays, lost}:
      +fresh = F.solve(F.Env{knobs, F.Fresh{}, family}, F.unpack(key))
      explored(key, fresh, False{}, total((plays, nodes), cost_of(fresh)))

# Known first (when strict > 0), then Fresh.
def first(skip: Bool, +knobs: F.Knobs, +strict: U32, +family: F.BSet, +key: F.Pack) -> F.Outcome:
  match skip:
    case True{}: F.Unknown{0, 0, 0}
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
    case F.Unknown{n, p, l}:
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

def enqueue_if(pending: Bool, +key: F.Pack, queue: Queue) -> Queue:
  match pending:
    case True{}: push(queue, key)
    case False{}: queue

def restore(walker: Walker, entry: F.Entry) -> Walker:
  Walker{set, queue, stats} = walker
  F.Entry{+key, +tag} = entry
  Walker{F.insert(set, key, tag), enqueue_if(U32.is_eq(tag, 1), key, queue), tally(tag, stats)}

def empty_walker() -> Walker:
  Walker{F.Tip{}, Queue{[], []}, Stats{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n}}

# ---------------------------------------------------------------- prune

# set: live boards carry tag 2, removed ones tag 4. todo: boards still to
# recheck in this round. removed: removals so far in this round.
type Pruner is Data:
  Pruner{set: F.BSet, todo: +List<F.Pack>, round: Nat, removed: Nat, live: Nat, plays: Nat}

def cons_if(keep: Bool, key: F.Pack, rest: +List<F.Pack>) -> +List<F.Pack>:
  match keep:
    case True{}: Con{key, rest}
    case False{}: rest

def live_keys(entries: +List<F.Entry>) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, +tag}, rest}: cons_if(U32.is_eq(tag, 2), key, live_keys(rest))

def count_live(entries: +List<F.Entry>) -> Nat:
  match entries:
    case Nil{}: 0n
    case Con{F.Entry{key, +tag}, rest}: Nat.add(bit(U32.is_eq(tag, 2)), count_live(rest))

# F0: the solved boards of a walk checkpoint (or the live boards of a prune
# checkpoint, which uses the same tag).
def insert_if(keep: Bool, set: F.BSet, +key: F.Pack) -> F.BSet:
  match keep:
    case True{}: F.insert(set, key, 2)
    case False{}: set

def keep_solved(entries: +List<F.Entry>, set: F.BSet) -> F.BSet:
  match entries:
    case Nil{}: set
    case Con{F.Entry{+key, +tag}, rest}:
      keep_solved(rest, insert_if(U32.is_eq(tag, 2), set, key))

def prune_start(entries: +List<F.Entry>) -> Pruner:
  +set = keep_solved(entries, F.Tip{})
  +all = F.entries(set)
  Pruner{set, live_keys(all), 1n, 0n, count_live(all), 0n}

def kept(pruner: Pruner, plays: U32) -> Pruner:
  Pruner{set, todo, round, removed, live, old} = pruner
  Pruner{set, todo, round, removed, live, Nat.add(old, U32.to_nat(plays))}

def dropped(pruner: Pruner, +key: F.Pack, plays: U32) -> Pruner:
  Pruner{set, todo, round, removed, live, old} = pruner
  Pruner{F.insert(set, key, 4), todo, round, 1n+removed, Nat.sub(live, 1n), Nat.add(old, U32.to_nat(plays))}

def judged_as(won: Bool, pruner: Pruner, +key: F.Pack, plays: U32) -> Pruner:
  match won:
    case True{}: kept(pruner, plays)
    case False{}: dropped(pruner, key, plays)

def judged(pruner: Pruner, result: Explored) -> Pruner:
  Explored{key, outcome, strict, plays, nodes} = result
  judged_as(F.won_flag(outcome), pruner, key, plays)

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

def prune_batch(+knobs: F.Knobs, set: F.BSet, round: Nat, removed: Nat, live: Nat, plays: Nat, batch: Batch) -> Pruner:
  Batch{keys, queue} = batch
  Queue{front, back} = queue
  +family = set
  judge_all(recheck_all(knobs, family, keys), Pruner{family, front, round, removed, live, plays})

# Recheck up to `width` boards of the current round against the live set as
# it stands at the start of the batch, which contains the fixed point.
def prune_step(+knobs: F.Knobs, +width: Nat, pruner: Pruner) -> Pruner:
  Pruner{set, todo, round, removed, live, plays} = pruner
  prune_batch(knobs, set, round, removed, live, plays, pop_many(width, Queue{todo, []}, []))

type Phase is Data:
  Running{}
  RoundDone{}
  Fixed{}
  Emptied{}

def phase_of(todo_empty: Bool, removed: Nat, live: Nat) -> Phase:
  match todo_empty removed live:
    case False{} _ _: Running{}
    case True{} _ 0n: Emptied{}
    case True{} 0n _: Fixed{}
    case True{} _ _: RoundDone{}

def phase(pruner: Pruner) -> Phase:
  Pruner{set, todo, round, removed, +live, plays} = pruner
  phase_of(List.is_empty(&2, F.Pack, todo), removed, live)

def next_round(pruner: Pruner) -> Pruner:
  Pruner{+set, todo, round, removed, live, plays} = pruner
  Pruner{set, live_keys(F.entries(set)), 1n+round, 0n, live, plays}

def live_boards(set: F.BSet) -> +List<F.Pack>:
  live_keys(F.entries(set))

# Entry: wins(7, Game.init()) against the live set, as a Known search from
# the empty board with a fresh bag.
def entry(+knobs: F.Knobs, +set: F.BSet) -> F.Outcome:
  F.solve(F.Env{knobs, F.Known{}, set}, G.empty())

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

def entry_of(values: Maybe<&2, +List<U32>>) -> Maybe<&2, F.Entry>:
  match values:
    case Some{[t, a, b, c, d, e, f, g, h, i, j]}:
      Some{F.Entry{F.pack(G.Board{a, b, c, d, e, f, g, h, i, j}), t}}
    case _: None{}

def parse_entry(line: String) -> Maybe<&2, F.Entry>:
  entry_of(numbers(String.split(String.trim(line), ' ')))
