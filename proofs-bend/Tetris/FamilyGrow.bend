# Grow: a closed-family producer that adds as few new boards as it can.
#
# State: a family F of boundary boards (tag 1 queued, 2 solved), a dead set
# (tag 3), a work queue of the queued members, and for every solved member
# the list of boards its found strategy ends on (its uses) together with the
# reverse list (the members that use a board).
#
#   process root b (a queued member):
#     1. strict: a win with acceptance "live member of F".  -> solved, uses = leaves
#     2. loose: acceptance "live member of F, or new and passing the knob
#        predicate". No win within budget: b is dead. It leaves F and every
#        solved member whose uses contain b is queued again.
#     3. a loose win ending on leaves L adds new = L minus F. MINIMISE first
#        looks for a small N inside new such that b still wins into F plus N
#        (Trial acceptance: members first, then those trial boards), delta-debugging style: subsets
#        of the candidate are tried by re-solving; a win replaces the candidate
#        by the leaves that strategy actually used outside F. Candidates are
#        kept sorted by the search's cost (fewer holes, lower, flatter), so the
#        better half is tried first. At most `cap` re-solves per root.
#
# An empty queue means every member was solved into the members, so the
# solved members form a closed family candidate by construction; the prune
# (seed = the solved members) and FamilyReplay must still confirm it.
# Every knob (height, holes, mid, beam, budget, cap) is a search limit, never
# a claim about the game; a dead board is UNKNOWN, not lost.
#
# Roots of one batch run in parallel against the family as it stood at the
# start of the batch; their results are folded in order. A root whose uses
# meet a board that died in the same batch is queued again.

import Base
import ./Game.bend as G
import ./FamilySearch.bend as F
import ./FamilyWalk.bend as W

# ---------------------------------------------------------------- knobs

# cap: re-solves allowed per root while minimising. lcf: lowest cost first
# (the search's cost of the board); otherwise first in, first out.
type Grow is Data:
  Grow{knobs: F.Knobs, cap: Nat, lcf: Bool}

def priority(+lcf: Bool, +key: F.Pack) -> Nat:
  Bool.pick(Nat, lcf, F.cost(F.profile(F.unpack(key))), 0n)

# ---------------------------------------------------------------- queue

# Buckets sorted by priority, each a first-in first-out queue. In FIFO
# order every board has priority 0, so there is one bucket.
type Bucket is Data:
  Bucket{cost: Nat, queue: W.Queue}

def fresh_bucket(+cost: Nat, +key: F.Pack) -> Bucket:
  Bucket{cost, W.Queue{[key], []}}

def bucket_place(o: Cmp, +cost: Nat, +key: F.Pack, +c: Nat, +q: W.Queue, +rest: +List<Bucket>,
  later: Unit -> +List<Bucket>) -> +List<Bucket>:
  match o:
    case LT{}: Con{fresh_bucket(cost, key), Con{Bucket{c, q}, rest}}
    case EQ{}: Con{Bucket{c, W.push(q, key)}, rest}
    case GT{}: Con{Bucket{c, q}, later(Unit{})}

def bucket_push(list: +List<Bucket>, +cost: Nat, +key: F.Pack) -> +List<Bucket>:
  match list:
    case Nil{}: [fresh_bucket(cost, key)]
    case Con{Bucket{+c, +q}, +rest}:
      bucket_place(Nat.cmp(cost, c), cost, key, c, q, rest, _ => bucket_push(rest, cost, key))

type Popped is Data:
  Got{key: F.Pack, rest: +List<Bucket>}
  Drained{}

def got_front(+c: Nat, front: +List<F.Pack>, rest: +List<Bucket>) -> Popped:
  match front:
    case Nil{}: Drained{}
    case Con{key, more}: Got{key, Con{Bucket{c, W.Queue{more, []}}, rest}}

def got_bucket(+c: Nat, front: +List<F.Pack>, back: +List<F.Pack>, rest: +List<Bucket>) -> Popped:
  match front:
    case Nil{}: got_front(c, List.reverse(&2, F.Pack, back), rest)
    case Con{key, more}: Got{key, Con{Bucket{c, W.Queue{more, back}}, rest}}

def queue_empty(q: W.Queue) -> Bool:
  W.idle(q)

def pop_here(+c: Nat, q: W.Queue, rest: +List<Bucket>) -> Popped:
  W.Queue{front, back} = q
  got_bucket(c, front, back, rest)

def pop_on(empty: Bool, +c: Nat, q: W.Queue, rest: +List<Bucket>, skip: Unit -> Popped) -> Popped:
  match empty:
    case True{}: skip(Unit{})
    case False{}: pop_here(c, q, rest)

# Empty buckets are skipped (and dropped) on the way.
def bucket_pop(list: +List<Bucket>) -> Popped:
  match list:
    case Nil{}: Drained{}
    case Con{Bucket{+c, +q}, +rest}:
      pop_on(queue_empty(q), c, q, rest, _ => bucket_pop(rest))

def buckets_empty(list: +List<Bucket>) -> Bool:
  match list:
    case Nil{}: True{}
    case Con{Bucket{c, q}, rest}: Bool.and(queue_empty(q), buckets_empty(rest))

type Taken is Data:
  Taken{keys: +List<F.Pack>, queue: +List<Bucket>}

def taken_one(p: Popped, acc: +List<F.Pack>, more: +List<Bucket> -> +List<F.Pack> -> Taken) -> Taken:
  match p:
    case Drained{}: Taken{acc, []}
    case Got{key, rest}: more(rest, Con{key, acc})

def pop_n(count: Nat, queue: +List<Bucket>, acc: +List<F.Pack>) -> Taken:
  match count:
    case 0n: Taken{acc, queue}
    case 1n+more: taken_one(bucket_pop(queue), acc, q => ks => pop_n(more, q, ks))

# ---------------------------------------------------------------- book

# uses: the boards a solved member's strategy ends on. users: members that
# listed this board among their uses (possibly stale; checked on use).
# plan: empty, or the one encoded bag plan (Tetris/FamilyPlan.bend) that
# solved the member; setting new uses clears it.
type Rec is Data:
  Rec{uses: +List<F.Pack>, users: +List<F.Pack>, plan: +List<F.Pack>}

type Book is Data:
  BTip{}
  BBin{left: Book, hash: U32, key: F.Pack, rec: Rec, right: Book}

type Op is Data:
  SetUses{list: +List<F.Pack>}
  AddUser{user: F.Pack}
  SetPlan{code: F.Pack}
  Forget{}

def apply(rec: Rec, op: Op) -> Rec:
  Rec{uses, users, plan} = rec
  match op:
    case SetUses{list}: Rec{list, users, []}
    case AddUser{user}: Rec{uses, Con{user, users}, plan}
    case SetPlan{code}: Rec{uses, users, [code]}
    case Forget{}: Rec{[], [], []}

def book_rebuild(o: Cmp, +left: Book, +h: U32, +key: F.Pack, +rec: Rec, +right: Book, +op: Op,
  lt: Unit -> Book, gt: Unit -> Book) -> Book:
  match o:
    case LT{}: BBin{lt(Unit{}), h, key, rec, right}
    case GT{}: BBin{left, h, key, rec, gt(Unit{})}
    case EQ{}: BBin{left, h, key, apply(rec, op), right}

def alter_at(book: Book, +h: U32, +key: F.Pack, +op: Op) -> Book:
  match book:
    case BTip{}: BBin{BTip{}, h, key, apply(Rec{[], [], []}, op), BTip{}}
    case BBin{+left, +h2, +k2, +rec, +right}:
      book_rebuild(F.order(h, key, h2, k2), left, h2, k2, rec, right, op,
        _ => alter_at(left, h, key, op), _ => alter_at(right, h, key, op))

def alter(book: Book, +key: F.Pack, +op: Op) -> Book:
  alter_at(book, F.hash(key, 0), key, op)

def rec_side(o: Cmp, +rec: Rec, lt: Unit -> Rec, gt: Unit -> Rec) -> Rec:
  match o:
    case LT{}: lt(Unit{})
    case GT{}: gt(Unit{})
    case EQ{}: rec

def get_at(book: Book, +h: U32, +key: F.Pack) -> Rec:
  match book:
    case BTip{}: Rec{[], [], []}
    case BBin{left, +h2, +k2, +rec, right}:
      rec_side(F.order(h, key, h2, k2), rec, _ => get_at(left, h, key), _ => get_at(right, h, key))

def get(book: Book, +key: F.Pack) -> Rec:
  get_at(book, F.hash(key, 0), key)

def uses_of(rec: Rec) -> +List<F.Pack>:
  Rec{uses, users, plan} = rec
  uses

def users_of(rec: Rec) -> +List<F.Pack>:
  Rec{uses, users, plan} = rec
  users

def plan_rec(rec: Rec) -> +List<F.Pack>:
  Rec{uses, users, plan} = rec
  plan

def contains(list: +List<F.Pack>, +key: F.Pack) -> Bool:
  match list:
    case Nil{}: False{}
    case Con{k, rest}: F.or_else(F.key_same(k, key), _ => contains(rest, key))

def count(list: +List<F.Pack>) -> Nat:
  List.length(&2, F.Pack, list)

# ---------------------------------------------------------------- ranking

type Ranked is Data:
  Ranked{cost: Nat, key: F.Pack}

def ranked_cost(item: Ranked) -> Nat:
  Ranked{cost, key} = item
  cost

def ranked_place(first: Bool, +item: Ranked, +head: Ranked, +tail: +List<Ranked>,
  later: Unit -> +List<Ranked>) -> +List<Ranked>:
  match first:
    case True{}: Con{item, Con{head, tail}}
    case False{}: Con{head, later(Unit{})}

# Stable insertion: an item goes after the items of equal cost.
def rank_insert(list: +List<Ranked>, +item: Ranked) -> +List<Ranked>:
  match list:
    case Nil{}: [item]
    case Con{+head, +tail}:
      ranked_place(Nat.is_lt(ranked_cost(item), ranked_cost(head)), item, head, tail, _ => rank_insert(tail, item))

def rank_all(keys: +List<F.Pack>, acc: +List<Ranked>) -> +List<Ranked>:
  match keys:
    case Nil{}: acc
    case Con{+key, rest}: rank_all(rest, rank_insert(acc, Ranked{F.cost(F.profile(F.unpack(key))), key}))

def unranked(list: +List<Ranked>) -> +List<F.Pack>:
  match list:
    case Nil{}: []
    case Con{Ranked{cost, key}, rest}: Con{key, unranked(rest)}

# Cheapest first.
def by_cost(keys: +List<F.Pack>) -> +List<F.Pack>:
  unranked(rank_all(keys, []))

def keep_absent(absent: Bool, key: F.Pack, rest: +List<F.Pack>) -> +List<F.Pack>:
  match absent:
    case True{}: Con{key, rest}
    case False{}: rest

# The leaves that are not yet in the family (tag 0).
def fresh_keys(+family: F.BSet, leaves: +List<F.Pack>) -> +List<F.Pack>:
  match leaves:
    case Nil{}: []
    case Con{+key, rest}: keep_absent(U32.is_zero(F.find(family, key)), key, fresh_keys(family, rest))

def with_keys(keys: +List<F.Pack>, set: F.BSet) -> F.BSet:
  match keys:
    case Nil{}: set
    case Con{+key, rest}: with_keys(rest, F.insert(set, key, 5))

# ---------------------------------------------------------------- minimise

# Delta debugging over the candidate list: n chunks; first each chunk alone
# (Subs), then, when n > 2, each complement (Comps); a failed round doubles
# n until n reaches the candidate size.
type Phase is Data:
  Subs{}
  Comps{}

type DD is Data:
  DD{cand: +List<F.Pack>, n: Nat, i: Nat, phase: Phase}

type Next is Data:
  Go{dd: DD}
  Stop{}

def bound(+len: Nat, +n: Nat, +i: Nat) -> Nat:
  Nat.div(Nat.mul(i, len), n)

def chunk(+cand: +List<F.Pack>, +len: Nat, +n: Nat, +i: Nat) -> +List<F.Pack>:
  +lo = bound(len, n, i)
  List.take(&2, F.Pack, List.drop(&2, F.Pack, cand, lo), Nat.sub(bound(len, n, 1n+i), lo))

def complement(+cand: +List<F.Pack>, +len: Nat, +n: Nat, +i: Nat) -> +List<F.Pack>:
  List.append(&2, F.Pack, List.take(&2, F.Pack, cand, bound(len, n, i)),
    List.drop(&2, F.Pack, cand, bound(len, n, 1n+i)))

def tested_in(phase: Phase, +cand: +List<F.Pack>, +n: Nat, +i: Nat) -> +List<F.Pack>:
  match phase:
    case Subs{}: chunk(cand, count(cand), n, i)
    case Comps{}: complement(cand, count(cand), n, i)

def tested(dd: DD) -> +List<F.Pack>:
  DD{cand, n, i, phase} = dd
  tested_in(phase, cand, n, i)

def go_if(ok: Bool, dd: DD) -> Next:
  match ok:
    case True{}: Go{dd}
    case False{}: Stop{}

def refine(+cand: +List<F.Pack>, +n: Nat) -> Next:
  +len = count(cand)
  go_if(Nat.is_lt(n, len), DD{cand, Nat.min(Nat.mul(n, 2n), len), 0n, Subs{}})

def after_subs(last: Bool, +cand: +List<F.Pack>, +n: Nat, +i: Nat) -> Next:
  match last:
    case False{}: Go{DD{cand, n, 1n+i, Subs{}}}
    case True{}: Bool.pick(Next, Nat.is_lt(2n, n), Go{DD{cand, n, 0n, Comps{}}}, refine(cand, n))

def after_comps(last: Bool, +cand: +List<F.Pack>, +n: Nat, +i: Nat) -> Next:
  match last:
    case False{}: Go{DD{cand, n, 1n+i, Comps{}}}
    case True{}: refine(cand, n)

# The test of chunk i failed: the next test, or Stop.
def advance_in(phase: Phase, +cand: +List<F.Pack>, +n: Nat, +i: Nat) -> Next:
  match phase:
    case Subs{}: after_subs(Nat.is_le(n, 1n+i), cand, n, i)
    case Comps{}: after_comps(Nat.is_le(n, 1n+i), cand, n, i)

def advance(dd: DD) -> Next:
  DD{cand, n, i, phase} = dd
  advance_in(phase, cand, n, i)

type Step is Data:
  Step{next: Next, best: +List<F.Pack>}

def won_n(phase: Phase, +n: Nat) -> Nat:
  match phase:
    case Subs{}: 2n
    case Comps{}: Nat.max(Nat.sub(n, 1n), 2n)

# A win: the candidate becomes the boards outside F the new strategy uses.
def on_won(+family: F.BSet, +n1: Nat, +leaves: +List<F.Pack>) -> Step:
  +cand = by_cost(fresh_keys(family, leaves))
  +len = count(cand)
  Step{go_if(Nat.is_le(2n, len), DD{cand, Nat.min(n1, len), 0n, Subs{}}), leaves}

def step(outcome: F.Outcome, +family: F.BSet, dd: DD, best: +List<F.Pack>) -> Step:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}:
      DD{cand, +n, i, phase} = dd
      on_won(family, won_n(phase, n), leaves)
    case F.Unknown{nodes, plays, lost, out}: Step{advance(dd), best}

def plays_of(outcome: F.Outcome) -> Nat:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}: U32.to_nat(plays)
    case F.Unknown{nodes, plays, lost, out}: U32.to_nat(plays)

type Shrunk is Data:
  Shrunk{best: +List<F.Pack>, resolves: Nat, plays: Nat}

def then_step(st: Step, +spent: Nat, go: Next -> +List<F.Pack> -> Nat -> Shrunk) -> Shrunk:
  Step{next, best} = st
  go(next, best, spent)

# At most `left` re-solves; each tests acceptance F plus the tested list.
# trial is F.Trial, or F.Guided around it (Tetris/FamilyGuided.bend).
def shrink(left: Nat, +knobs: F.Knobs, +trial: F.Mode, +family: F.BSet, +key: F.Pack, next: Next, best: +List<F.Pack>,
  +resolves: Nat, +plays: Nat) -> Shrunk:
  match left next:
    case _ Stop{}: Shrunk{best, resolves, plays}
    case 0n Go{dd}: Shrunk{best, resolves, plays}
    case 1n+more Go{+dd}:
      +outcome = F.solve(F.Env{knobs, trial, with_keys(tested(dd), family)}, F.unpack(key))
      then_step(step(outcome, family, dd, best), plays_of(outcome),
        n2 => b2 => spent => shrink(more, knobs, trial, family, key, n2, b2, 1n+resolves, Nat.add(plays, spent)))

# ---------------------------------------------------------------- one root

# Solved: uses are the leaves of the final strategy; first and last count
# its boards outside the family before and after minimising (0 for a strict
# win). Dead: neither search won within budget (UNKNOWN, not lost).
# Planned: a bag plan (FamilyPlan.bend) wins; uses are its end boards, fresh
# of them outside the family, and code is the encoded plan kept with the
# member.
type Rooted is Data:
  Solved{key: F.Pack, uses: +List<F.Pack>, strict: Bool, first: Nat, last: Nat, resolves: Nat, plays: Nat}
  Dead{key: F.Pack, plays: Nat}
  Planned{key: F.Pack, uses: +List<F.Pack>, fresh: Nat, code: F.Pack, plays: Nat}

def shrunk_result(+family: F.BSet, +key: F.Pack, +first: Nat, +spent: Nat, shrunk: Shrunk) -> Rooted:
  Shrunk{+best, resolves, plays} = shrunk
  Solved{key, best, False{}, first, count(fresh_keys(family, best)), resolves, Nat.add(spent, plays)}

def loose_won(+knobs: F.Knobs, +cap: Nat, +family: F.BSet, +key: F.Pack, +leaves: +List<F.Pack>, +spent: Nat) -> Rooted:
  +cand = by_cost(fresh_keys(family, leaves))
  +len = count(cand)
  shrunk_result(family, key, len, spent,
    shrink(cap, knobs, F.Trial{}, family, key, go_if(Nat.is_le(2n, len), DD{cand, 2n, 0n, Subs{}}), leaves, 0n, 0n))

def loose_then(+knobs: F.Knobs, +cap: Nat, +family: F.BSet, +key: F.Pack, +spent: Nat, second: F.Outcome) -> Rooted:
  match second:
    case F.Won{leaves, nodes, plays, lost}: loose_won(knobs, cap, family, key, leaves, Nat.add(spent, U32.to_nat(plays)))
    case F.Unknown{nodes, plays, lost, out}: Dead{key, Nat.add(spent, U32.to_nat(plays))}

def strict_then(+knobs: F.Knobs, +cap: Nat, +family: F.BSet, +key: F.Pack, first: F.Outcome) -> Rooted:
  match first:
    case F.Won{leaves, nodes, plays, lost}: Solved{key, leaves, True{}, 0n, 0n, 0n, U32.to_nat(plays)}
    case F.Unknown{nodes, plays, lost, out}:
      loose_then(knobs, cap, family, key, U32.to_nat(plays), F.solve(F.Env{knobs, F.Fresh{}, family}, F.unpack(key)))

def grow_one(+grow: Grow, +family: F.BSet, +key: F.Pack) -> Rooted:
  Grow{+knobs, cap, lcf} = grow
  strict_then(knobs, cap, family, key, F.solve(F.Env{knobs, F.Known{}, family}, F.unpack(key)))

# The roots of a batch run as parallel calls against one family.
def grow_all(+grow: Grow, +family: F.BSet, keys: +List<F.Pack>) -> +List<Rooted>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = grow_one(grow, family, key) grow_all(grow, family, rest)
      Con{x, xs}

# ---------------------------------------------------------------- grower

# members: live boards (queued or solved). queued: boards in the queue.
# added: boards added to the family. first, last: boards outside the family
# before and after minimising, summed over loose wins; shrunk: loose wins
# where minimising removed at least one.
type Counts is Data:
  Counts{roots: Nat, strict: Nat, loose: Nat, dead: Nat, requeues: Nat, members: Nat, queued: Nat, added: Nat,
    resolves: Nat, plays: Nat, first: Nat, last: Nat, shrunk: Nat}

# Histogram of uses sizes over the currently solved members:
# 1, 2-4, 5-16, 17-64, 65-256, 257+; total is the sum of the sizes.
type Hist is Data:
  Hist{h1: Nat, h4: Nat, h16: Nat, h64: Nat, h256: Nat, hmore: Nat, total: Nat}

# New boards per root in windows of 1000 roots: roots and fresh of the open
# window, the sums of the first and of the latest full window, windows full.
type Span is Data:
  Span{roots: Nat, fresh: Nat, early: Nat, late: Nat, full: Nat}

type Grower is Data:
  Grower{set: F.BSet, book: Book, queue: +List<Bucket>, counts: Counts, hist: Hist, window: Span}

def b1(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

# Adds (sign True) or removes one member of uses size `size`.
def hist_move(hist: Hist, +add: Bool, +size: Nat) -> Hist:
  Hist{h1, h4, h16, h64, h256, hmore, total} = hist
  +b = Bool.pick(Nat, Nat.is_le(size, 1n), 0n, Bool.pick(Nat, Nat.is_le(size, 4n), 1n,
    Bool.pick(Nat, Nat.is_le(size, 16n), 2n, Bool.pick(Nat, Nat.is_le(size, 64n), 3n,
      Bool.pick(Nat, Nat.is_le(size, 256n), 4n, 5n)))))
  +up = b1(add)
  +down = b1(Bool.not(add))
  +sz = Bool.pick(Nat, add, size, 0n)
  +dz = Bool.pick(Nat, add, 0n, size)
  Hist{Nat.sub(Nat.add(h1, Nat.mul(up, b1(Nat.is_eq(b, 0n)))), Nat.mul(down, b1(Nat.is_eq(b, 0n)))),
    Nat.sub(Nat.add(h4, Nat.mul(up, b1(Nat.is_eq(b, 1n)))), Nat.mul(down, b1(Nat.is_eq(b, 1n)))),
    Nat.sub(Nat.add(h16, Nat.mul(up, b1(Nat.is_eq(b, 2n)))), Nat.mul(down, b1(Nat.is_eq(b, 2n)))),
    Nat.sub(Nat.add(h64, Nat.mul(up, b1(Nat.is_eq(b, 3n)))), Nat.mul(down, b1(Nat.is_eq(b, 3n)))),
    Nat.sub(Nat.add(h256, Nat.mul(up, b1(Nat.is_eq(b, 4n)))), Nat.mul(down, b1(Nat.is_eq(b, 4n)))),
    Nat.sub(Nat.add(hmore, Nat.mul(up, b1(Nat.is_eq(b, 5n)))), Nat.mul(down, b1(Nat.is_eq(b, 5n)))),
    Nat.sub(Nat.add(total, sz), dz)}

def window_full(full: Bool, +roots: Nat, +fresh: Nat, +early: Nat, +late: Nat, +done: Nat) -> Span:
  match full:
    case True{}: Span{0n, 0n, Bool.pick(Nat, Nat.is_eq(done, 0n), fresh, early), fresh, 1n+done}
    case False{}: Span{roots, fresh, early, late, done}

def window_add(window: Span, +fresh: Nat) -> Span:
  Span{roots, old, early, late, full} = window
  +r : Nat = 1n+roots
  +f : Nat = Nat.add(old, fresh)
  window_full(Nat.is_le(1000n, r), r, f, early, late, full)

def zero_counts() -> Counts:
  Counts{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n}

def zero_hist() -> Hist:
  Hist{0n, 0n, 0n, 0n, 0n, 0n, 0n}

def empty_grower() -> Grower:
  Grower{F.Tip{}, BTip{}, [], zero_counts(), zero_hist(), Span{0n, 0n, 0n, 0n, 0n}}

def counts_member(counts: Counts, +fresh: Bool) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{roots, strict, loose, dead, requeues, 1n+members, 1n+queued, Nat.add(added, b1(fresh)), resolves, plays,
    first, last, shrunk}

def counts_requeue(counts: Counts) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{roots, strict, loose, dead, 1n+requeues, members, 1n+queued, added, resolves, plays, first, last, shrunk}

def counts_popped(counts: Counts, +taken: Nat) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{roots, strict, loose, dead, requeues, members, Nat.sub(queued, taken), added, resolves, plays, first, last, shrunk}

def counts_dead(counts: Counts, +spent: Nat) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{1n+roots, strict, loose, 1n+dead, requeues, Nat.sub(members, 1n), queued, added, resolves,
    Nat.add(plays, spent), first, last, shrunk}

def counts_solved(counts: Counts, +strict_win: Bool, +f: Nat, +l: Nat, +r: Nat, +spent: Nat) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{1n+roots, Nat.add(strict, b1(strict_win)), Nat.add(loose, b1(Bool.not(strict_win))), dead, requeues, members,
    queued, added, Nat.add(resolves, r), Nat.add(plays, spent), Nat.add(first, f), Nat.add(last, l),
    Nat.add(shrunk, b1(Nat.is_lt(l, f)))}

# A new member (tag 1) joins the queue.
def enqueue(g: Grower, +lcf: Bool, +key: F.Pack, +tag: U32, +fresh: Bool) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{F.insert(set, key, tag), book, bucket_push(queue, priority(lcf, key), key), counts_member(counts, fresh), hist, window}

# A solved member goes back to the queue; its uses leave the histogram.
def requeue(g: Grower, +lcf: Bool, +key: F.Pack, +size: Nat) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{F.insert(set, key, 1), alter(book, key, SetUses{[]}), bucket_push(queue, priority(lcf, key), key),
    counts_requeue(counts), hist_move(hist, False{}, size), window}

def is_absent(+set: F.BSet, +key: F.Pack) -> Bool:
  U32.is_zero(F.find(set, key))

def is_dead(+set: F.BSet, +key: F.Pack) -> Bool:
  U32.is_eq(F.status(F.find(set, key)), 3)

def count_absent(list: +List<F.Pack>, +set: F.BSet) -> Nat:
  match list:
    case Nil{}: 0n
    case Con{+key, rest}: Nat.add(b1(is_absent(set, key)), count_absent(rest, set))

def any_dead(list: +List<F.Pack>, +set: F.BSet) -> Bool:
  match list:
    case Nil{}: False{}
    case Con{+key, rest}: F.or_else(is_dead(set, key), _ => any_dead(rest, set))

def set_of(+g: Grower) -> F.BSet:
  Grower{set, book, queue, counts, hist, window} = g
  set

def book_of(+g: Grower) -> Book:
  Grower{set, book, queue, counts, hist, window} = g
  book

def with_user(g: Grower, +key: F.Pack, +user: F.Pack) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{set, alter(book, key, AddUser{user}), queue, counts, hist, window}

def add_one(absent: Bool, +lcf: Bool, +key: F.Pack, g: Grower) -> Grower:
  match absent:
    case True{}: enqueue(g, lcf, key, 1, True{})
    case False{}: g

# Every use absent from the family joins it as a queued member; every use
# records the root as a user.
def add_uses(list: +List<F.Pack>, +lcf: Bool, +root: F.Pack, +g: Grower) -> Grower:
  match list:
    case Nil{}: g
    case Con{+key, rest}:
      add_uses(rest, lcf, root, with_user(add_one(is_absent(set_of(g), key), lcf, key, g), key, root))

def mark_solved(g: Grower, +key: F.Pack, +uses: +List<F.Pack>) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{F.insert(set, key, 2), alter(book, key, SetUses{uses}), queue, counts, hist_move(hist, True{}, count(uses)), window}

def settle_root(dead_used: Bool, +lcf: Bool, +key: F.Pack, +uses: +List<F.Pack>, g: Grower) -> Grower:
  match dead_used:
    case True{}:
      Grower{set, book, queue, counts, hist, window} = g
      Grower{F.insert(set, key, 1), book, bucket_push(queue, priority(lcf, key), key), counts_requeue(counts), hist, window}
    case False{}: mark_solved(g, key, uses)

def tally_root(g: Grower, +fresh: Nat, +strict_win: Bool, +f: Nat, +l: Nat, +r: Nat, +spent: Nat) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{set, book, queue, counts_solved(counts, strict_win, f, l, r, spent), hist, window_add(window, fresh)}

def absorb_solved(+g: Grower, +lcf: Bool, +key: F.Pack, +uses: +List<F.Pack>, +strict_win: Bool, +f: Nat, +l: Nat,
  +r: Nat, +spent: Nat) -> Grower:
  +set = set_of(g)
  settle_root(any_dead(uses, set), lcf, key, uses,
    tally_root(add_uses(uses, lcf, key, g), count_absent(uses, set), strict_win, f, l, r, spent))

# A user is queued again only when it is solved and its current uses
# contain the dead board.
def requeue_if(hit: Bool, +lcf: Bool, +user: F.Pack, +size: Nat, g: Grower) -> Grower:
  match hit:
    case True{}: requeue(g, lcf, user, size)
    case False{}: g

def check_user(+g: Grower, +lcf: Bool, +dead: F.Pack, +user: F.Pack) -> Grower:
  +uses = uses_of(get(book_of(g), user))
  requeue_if(Bool.and(U32.is_eq(F.status(F.find(set_of(g), user)), 2), contains(uses, dead)), lcf, user, count(uses), g)

def requeue_users(users: +List<F.Pack>, +lcf: Bool, +dead: F.Pack, g: Grower) -> Grower:
  match users:
    case Nil{}: g
    case Con{+user, rest}: requeue_users(rest, lcf, dead, check_user(g, lcf, dead, user))

def absorb_dead(g: Grower, +lcf: Bool, +key: F.Pack, +spent: Nat) -> Grower:
  Grower{set, +book, queue, counts, hist, window} = g
  requeue_users(users_of(get(book, key)), lcf, key,
    Grower{F.insert(set, key, 3), alter(book, key, Forget{}), queue, counts_dead(counts, spent), hist, window_add(window, 0n)})

def with_plan(g: Grower, +key: F.Pack, +code: F.Pack) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{set, alter(book, key, SetPlan{code}), queue, counts, hist, window}

# A planned win counts as strict when it adds no board. Its plan is recorded
# after the uses (which clear any older plan); a root queued again because
# a use died keeps a stale plan that the next solve clears, and only solved
# rows write plans.
def absorb(g: Grower, +lcf: Bool, result: Rooted) -> Grower:
  match result:
    case Solved{key, uses, strict, first, last, resolves, plays}:
      absorb_solved(g, lcf, key, uses, strict, first, last, resolves, plays)
    case Dead{key, plays}: absorb_dead(g, lcf, key, plays)
    case Planned{+key, uses, +fresh, code, plays}:
      with_plan(absorb_solved(g, lcf, key, uses, Nat.is_eq(fresh, 0n), fresh, fresh, 0n, plays), key, code)

def absorb_all(results: +List<Rooted>, +lcf: Bool, g: Grower) -> Grower:
  match results:
    case Nil{}: g
    case Con{result, rest}: absorb_all(rest, lcf, absorb(g, lcf, result))

def grow_batch(grow: Grow, g: Grower, taken: Taken) -> Grower:
  Grow{+knobs, +cap, +lcf} = grow
  Grower{set, book, queue, counts, hist, window} = g
  Taken{+keys, rest} = taken
  +family = set
  absorb_all(grow_all(Grow{knobs, cap, lcf}, family, keys), lcf,
    Grower{family, book, rest, counts_popped(counts, count(keys)), hist, window})

# Process up to `width` queued members in parallel and fold in the results.
def grow_step(+grow: Grow, +width: Nat, g: Grower) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  grow_batch(grow, Grower{set, book, [], counts, hist, window}, pop_n(width, queue, []))

def grow_idle(g: Grower) -> Bool:
  Grower{set, book, queue, counts, hist, window} = g
  buckets_empty(queue)

# The empty board starts as the only (queued) member.
def grow_start(+lcf: Bool) -> Grower:
  enqueue(empty_grower(), lcf, F.pack(G.empty()), 1, False{})

# ---------------------------------------------------------------- checkpoint

# Rows: every board of the set with its tag (1 queued, 2 solved, 3 dead) in
# tree pre-order; each solved row is followed by one tag-9 row per board of
# its uses, then by a tag-10 row holding its encoded plan when a bag plan
# solved it (seven rule words in the first seven columns). Prune seeds
# (solved: tag 2, all: tags 1-3) ignore tag-9 and tag-10 rows.
def tagged_rows(list: +List<F.Pack>, +tag: U32, tail: +List<F.Entry>) -> +List<F.Entry>:
  match list:
    case Nil{}: tail
    case Con{key, rest}: Con{F.Entry{key, tag}, tagged_rows(rest, tag, tail)}

def use_rows(uses: +List<F.Pack>, tail: +List<F.Entry>) -> +List<F.Entry>:
  tagged_rows(uses, 9, tail)

def rec_rows(+rec: Rec, tail: +List<F.Entry>) -> +List<F.Entry>:
  use_rows(uses_of(rec), tagged_rows(plan_rec(rec), 10, tail))

def rows_after(solved: Bool, +book: Book, +key: F.Pack, tail: +List<F.Entry>) -> +List<F.Entry>:
  match solved:
    case True{}: rec_rows(get(book, key), tail)
    case False{}: tail

def rows_of(entries: +List<F.Entry>, +book: Book) -> +List<F.Entry>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{+key, +tag}, rest}:
      Con{F.Entry{key, tag}, rows_after(U32.is_eq(tag, 2), book, key, rows_of(rest, book))}

def grow_rows(g: Grower) -> +List<F.Entry>:
  Grower{set, book, queue, counts, hist, window} = g
  rows_of(F.entries(set), book)

type Uses is Data:
  Uses{uses: +List<F.Pack>, plan: +List<F.Pack>, rest: +List<F.Entry>}

def cons_use(+key: F.Pack, u: Uses) -> Uses:
  Uses{uses, plan, rest} = u
  Uses{Con{key, uses}, plan, rest}

def cons_plan(+key: F.Pack, u: Uses) -> Uses:
  Uses{uses, plan, rest} = u
  Uses{uses, Con{key, plan}, rest}

def uses_on(is_use: Bool, is_plan: Bool, +key: F.Pack, +tag: U32, +rest: +List<F.Entry>, more: Unit -> Uses) -> Uses:
  match is_use is_plan:
    case True{} _: cons_use(key, more(Unit{}))
    case False{} True{}: cons_plan(key, more(Unit{}))
    case False{} False{}: Uses{[], [], Con{F.Entry{key, tag}, rest}}

# The tag-9 and tag-10 rows at the head of a row list, and the rows after.
def split_uses(entries: +List<F.Entry>) -> Uses:
  match entries:
    case Nil{}: Uses{[], [], []}
    case Con{F.Entry{+key, +tag}, +rest}:
      uses_on(U32.is_eq(tag, 9), U32.is_eq(tag, 10), key, tag, rest, _ => split_uses(rest))

def add_users(list: +List<F.Pack>, +root: F.Pack, g: Grower) -> Grower:
  match list:
    case Nil{}: g
    case Con{+key, rest}: add_users(rest, root, with_user(g, key, root))

def counts_live(counts: Counts) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{roots, strict, loose, dead, requeues, 1n+members, queued, added, resolves, plays, first, last, shrunk}

def counts_buried(counts: Counts) -> Counts:
  Counts{roots, strict, loose, dead, requeues, members, queued, added, resolves, plays, first, last, shrunk} = counts
  Counts{roots, strict, loose, 1n+dead, requeues, members, queued, added, resolves, plays, first, last, shrunk}

def live_member(g: Grower) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{set, book, queue, counts_live(counts), hist, window}

def buried(g: Grower, +key: F.Pack) -> Grower:
  Grower{set, book, queue, counts, hist, window} = g
  Grower{F.insert(set, key, 3), book, queue, counts_buried(counts), hist, window}

type RowKind is Data:
  RowQueued{}
  RowSolved{}
  RowDead{}
  RowOther{}

def kind_of(+tag: U32) -> RowKind:
  Bool.pick(RowKind, U32.is_eq(tag, 1), RowQueued{}, Bool.pick(RowKind, U32.is_eq(tag, 2), RowSolved{},
    Bool.pick(RowKind, U32.is_eq(tag, 3), RowDead{}, RowOther{})))

def plan_back(plan: +List<F.Pack>, +key: F.Pack, g: Grower) -> Grower:
  match plan:
    case Nil{}: g
    case Con{code, rest}: with_plan(g, key, code)

def restore_one(kind: RowKind, +lcf: Bool, +key: F.Pack, +uses: +List<F.Pack>, plan: +List<F.Pack>, g: Grower) -> Grower:
  match kind:
    case RowQueued{}: enqueue(g, lcf, key, 1, False{})
    case RowSolved{}: plan_back(plan, key, mark_solved(add_users(uses, key, live_member(g)), key, uses))
    case RowDead{}: buried(g, key)
    case RowOther{}: g

def restore_with(u: Uses, +lcf: Bool, +key: F.Pack, +tag: U32, g: Grower,
  next: +List<F.Entry> -> Grower -> Grower) -> Grower:
  Uses{+uses, plan, rest} = u
  next(rest, restore_one(kind_of(tag), lcf, key, uses, plan, g))

# Rebuild a grower from checkpoint rows. Queued members rejoin the queue in
# row order (so FIFO order is not kept across slices).
def restore_rows(fuel: Nat, entries: +List<F.Entry>, +lcf: Bool, g: Grower) -> Grower:
  match fuel entries:
    case 0n _: g
    case _ Nil{}: g
    case 1n+more Con{F.Entry{+key, +tag}, rest}:
      restore_with(split_uses(rest), lcf, key, tag, g, r => g2 => restore_rows(more, r, lcf, g2))

def grow_restore(entries: +List<F.Entry>, +lcf: Bool) -> Grower:
  restore_rows(Nat.mul(Nat.mul(1000n, 1000n), 1000n), entries, lcf, empty_grower())
