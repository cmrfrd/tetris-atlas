# Plan trees: lookahead over bag plans.
#
# A bag plan (Tetris/FamilyPlan.bend) answers each piece of a bag with a
# fixed move, keyed at most on one partner piece, and is replayed over all
# 5,040 orders. Its end boards are the boards it leaves after the seventh
# piece (the last kind of a sub-bag with PlanKnobs.kinds below 127). This
# file decides, for a boundary board and a depth D,
#
#   SAFE(b, d, root) = (not root and b is in the target class)
#                   or (d > 0 and some plan of b has every end board
#                       SAFE(e, d - 1, not root))
#
# so a root always plays at least one bag, and a non-root board in the
# target class is a leaf. The target class is a knob predicate (height,
# holes, bumpiness as in F.profile), not a rule of the game.
#
# OR over plans: FP.plan_alts runs the ordinary plan search for the board
# once, with goal "end boards within the target's height and holes", and
# keeps the `cap` best plans with distinct end-board sets (FP.Pool order:
# end boards outside the target first, then D, worst end cost, largest end
# cell count, sum of end costs). A pass with width M tries the first M of
# them in that order; the list is cached per board, so passes with
# different M share the plan searches. AND over end boards: the ends of a
# plan are tried hardest first (outside the target, by F.cost descending),
# stopping at the first failure.
#
# Memo per board: the cached alternatives, the smallest depth proven SAFE
# (with the index of the plan that proved it) and the largest depth proven
# unsafe within this search. SAFE at d gives SAFE at every larger d and
# unsafe at d gives unsafe at every smaller d. "Unsafe" means no tree among
# the first M alternatives at every node, a statement about this search,
# not about the game.
#
# Budget: a root search may run at most `budget` new plan searches and
# 4096 * budget board visits; past that a board is Unknown. Unknown is
# never recorded, and a root with any Unknown on its failing branches is
# reported as cut by budget, not as unsafe.
#
# This file is a producer. Every plan it keeps was replayed over every
# order through the game, but a tree is a producer claim until a checker
# replays it; nothing here is a proof.

import Base
import ./Game.bend as G
import ./FamilySearch.bend as F
import ./FamilyPlan.bend as FP

# ---------------------------------------------------------------- knobs

# cap: alternatives computed and cached per board; width: alternatives a
# pass tries (at most cap); budget: new plan searches per root search.
type Knobs is Data:
  Knobs{target: FP.Target, plan: FP.PlanKnobs, cap: Nat, width: Nat, budget: Nat}

def target_of(knobs: Knobs) -> FP.Target:
  Knobs{target, plan, cap, width, budget} = knobs
  target

def width_of(knobs: Knobs) -> Nat:
  Knobs{target, plan, cap, width, budget} = knobs
  width

def budget_of(knobs: Knobs) -> Nat:
  Knobs{target, plan, cap, width, budget} = knobs
  budget

def with_width(knobs: Knobs, +width: Nat) -> Knobs:
  Knobs{target, plan, cap, old, budget} = knobs
  Knobs{target, plan, cap, width, budget}

# The plan search goal: end boards within the target's height and holes
# count as accepted, so FP ranks plans by how many ends leave the class.
def goal_of(target: FP.Target, kinds: U32) -> FP.Goal:
  FP.Target{height, holes, bump} = target
  FP.Into{F.Knobs{height, holes, 15n, 0n, 0, F.Unlimited{}, False{}, kinds}, F.Tip{}}

def alts_list(found: FP.Alts) -> +List<FP.Alt>:
  FP.Alts{alts, evals, plays} = found
  alts

def fresh_alts(knobs: Knobs, +key: F.Pack) -> +List<FP.Alt>:
  Knobs{+target, +plan, cap, width, budget} = knobs
  alts_list(FP.plan_alts(goal_of(target, FP.kinds_of(plan)), plan, cap, target, F.unpack(key)))

def keep_pack(keep: Bool, key: F.Pack, rest: +List<F.Pack>) -> +List<F.Pack>:
  match keep:
    case True{}: Con{key, rest}
    case False{}: rest

# ---------------------------------------------------------------- memo

type Cached is Data:
  NotYet{}
  Got{alts: +List<FP.Alt>}

# safe: 0, or 1 + the smallest depth proven SAFE (pick: the plan used);
# unsafe: 0, or 1 + the largest depth proven unsafe.
type Info is Data:
  Info{cached: Cached, safe: Nat, unsafe: Nat, pick: Nat}

type Memo is Data:
  Tip{}
  Bin{left: Memo, hash: U32, key: F.Pack, info: Info, right: Memo}

def blank() -> Info:
  Info{NotYet{}, 0n, 0n, 0n}

def info_on(c: Cmp, info: Info, lt: Unit -> Info, gt: Unit -> Info) -> Info:
  match c:
    case LT{}: lt(Unit{})
    case GT{}: gt(Unit{})
    case EQ{}: info

def get_at(memo: Memo, +h: U32, +k: F.Pack) -> Info:
  match memo:
    case Tip{}: blank()
    case Bin{left, h2, k2, info, right}:
      info_on(F.order(h, k, h2, k2), info, _ => get_at(left, h, k), _ => get_at(right, h, k))

def get(memo: Memo, +k: F.Pack) -> Info:
  get_at(memo, F.hash(k, 0), k)

def node_on(c: Cmp, +left: Memo, +h: U32, +k: F.Pack, +old: Info, +right: Memo, +info: Info,
  lt: Unit -> Memo, gt: Unit -> Memo) -> Memo:
  match c:
    case LT{}: Bin{lt(Unit{}), h, k, old, right}
    case GT{}: Bin{left, h, k, old, gt(Unit{})}
    case EQ{}: Bin{left, h, k, info, right}

def put_at(memo: Memo, +h: U32, +k: F.Pack, +info: Info) -> Memo:
  match memo:
    case Tip{}: Bin{Tip{}, h, k, info, Tip{}}
    case Bin{+left, +h2, +k2, +old, +right}:
      node_on(F.order(h, k, h2, k2), left, h2, k2, old, right, info,
        _ => put_at(left, h, k, info), _ => put_at(right, h, k, info))

def put(memo: Memo, +k: F.Pack, +info: Info) -> Memo:
  put_at(memo, F.hash(k, 0), k, info)

# Forget every verdict, keep the cached alternatives (a pass with another M).
def forget(memo: Memo) -> Memo:
  match memo:
    case Tip{}: Tip{}
    case Bin{left, h, k, Info{cached, safe, unsafe, pick}, right}:
      Bin{forget(left), h, k, Info{cached, 0n, 0n, 0n}, forget(right)}

def either(a: Cached, b: Cached) -> Cached:
  match a:
    case Got{alts}: Got{alts}
    case NotYet{}: b

def pick_b(use_b: Bool, +a: Nat, +b: Nat) -> Nat:
  Bool.pick(Nat, use_b, b, a)

# Join two consistent views of one board: either cache, the smaller SAFE
# depth with its plan, the larger unsafe depth.
def combine(a: Info, b: Info) -> Info:
  Info{ca, +sa, ua, pa} = a
  Info{cb, +sb, ub, pb} = b
  +use_b = Bool.and(Nat.is_ne(sb, 0n), Bool.or(Nat.is_eq(sa, 0n), Nat.is_lt(sb, sa)))
  Info{either(ca, cb), pick_b(use_b, sa, sb), Nat.max(ua, ub), pick_b(use_b, pa, pb)}

def merge_keys(keys: +List<F.Pack>, +src: Memo, +into: Memo) -> Memo:
  match keys:
    case Nil{}: into
    case Con{+k, rest}: merge_keys(rest, src, put(into, k, combine(get(into, k), get(src, k))))

# How close the cached boards come to the target in one bag: boards with
# alternatives, boards whose best plan has every end in the target, and the
# sum of the best plan's end boards outside the target.
type Reach is Data:
  Reach{boards: Nat, hits: Nat, outside: Nat}

def best_out(alts: +List<FP.Alt>) -> Nat:
  match alts:
    case Nil{}: 7n
    case Con{FP.Alt{plan, FP.Rank{out, d, worst, cells, sum}, sig, ends, plays}, rest}: out

def reach_add(cached: Cached, acc: Reach) -> Reach:
  match cached:
    case NotYet{}: acc
    case Got{alts}:
      Reach{boards, hits, outside} = acc
      +out = best_out(alts)
      Reach{1n+boards, Nat.add(hits, FP.one_if(Nat.is_eq(out, 0n))), Nat.add(outside, out)}

def reach(memo: Memo, acc: Reach) -> Reach:
  match memo:
    case Tip{}: acc
    case Bin{left, h, k, Info{cached, safe, unsafe, pick}, right}: reach(right, reach(left, reach_add(cached, acc)))

def size(memo: Memo) -> Nat:
  match memo:
    case Tip{}: 0n
    case Bin{left, h, k, info, right}: 1n+Nat.add(size(left), size(right))

# ---------------------------------------------------------------- search

type V is Data:
  Safe{}
  Unsafe{}
  Unknown{}

# spent: plan searches; steps: board visits; cut: a budget was hit;
# touched: boards whose memo entry changed (for merging root searches).
type Ctx is Data:
  Ctx{memo: Memo, spent: Nat, steps: Nat, cut: Bool, touched: +List<F.Pack>}

def tick(ctx: Ctx) -> Ctx:
  Ctx{memo, spent, steps, cut, touched} = ctx
  Ctx{memo, spent, 1n+steps, cut, touched}

def cut(ctx: Ctx) -> Ctx:
  Ctx{memo, spent, steps, old, touched} = ctx
  Ctx{memo, spent, steps, True{}, touched}

def info_of(ctx: Ctx, +key: F.Pack) -> Ctx & Info:
  Ctx{+memo, spent, steps, cut, touched} = ctx
  (Ctx{memo, spent, steps, cut, touched}, get(memo, key))

def record(ctx: Ctx, +key: F.Pack, f: Info -> Info) -> Ctx:
  Ctx{+memo, spent, steps, cut, touched} = ctx
  Ctx{put(memo, key, f(get(memo, key))), spent, steps, cut, Con{key, touched}}

def set_cache(info: Info, alts: +List<FP.Alt>) -> Info:
  Info{cached, safe, unsafe, pick} = info
  Info{Got{alts}, safe, unsafe, pick}

def cache(ctx: Ctx, +key: F.Pack, alts: +List<FP.Alt>) -> Ctx:
  Ctx{memo, spent, steps, cut, touched} = ctx
  record(Ctx{memo, 1n+spent, steps, cut, touched}, key, i => set_cache(i, alts))

def safe_info(keep: Bool, cached: Cached, +safe: Nat, +unsafe: Nat, +pick: Nat, +depth: Nat, +index: Nat) -> Info:
  match keep:
    case True{}: Info{cached, safe, unsafe, pick}
    case False{}: Info{cached, 1n+depth, unsafe, index}

def mark_safe(info: Info, +depth: Nat, +index: Nat) -> Info:
  Info{cached, +safe, unsafe, pick} = info
  safe_info(Bool.and(Nat.is_ne(safe, 0n), Nat.is_le(safe, 1n+depth)), cached, safe, unsafe, pick, depth, index)

def mark_unsafe(info: Info, +depth: Nat) -> Info:
  Info{cached, safe, +unsafe, pick} = info
  Info{cached, safe, Nat.max(unsafe, 1n+depth), pick}

def known_on(safe: Bool, unsafe: Bool) -> V:
  match safe unsafe:
    case True{} _: Safe{}
    case False{} True{}: Unsafe{}
    case False{} False{}: Unknown{}

def known(info: Info, +depth: Nat) -> V:
  Info{cached, +safe, +unsafe, pick} = info
  known_on(Bool.and(Nat.is_ne(safe, 0n), Nat.is_le(safe, 1n+depth)),
    Bool.and(Nat.is_ne(unsafe, 0n), Nat.is_le(1n+depth, unsafe)))

def cached_of(info: Info) -> Cached:
  Info{cached, safe, unsafe, pick} = info
  cached

# Ends hardest first: outside the target by F.cost descending, then the
# target boards (free leaves).
type Keyed is Data:
  Keyed{weight: Nat, key: F.Pack}

def weight_of(+target: FP.Target, +key: F.Pack) -> Nat:
  +shape = F.profile(F.unpack(key))
  Bool.pick(Nat, FP.in_target(target, shape), 0n, Nat.add(1n, F.cost(shape)))

def keyed_weight(item: Keyed) -> Nat:
  Keyed{weight, key} = item
  weight

def place_keyed(first: Bool, item: Keyed, head: Keyed, tail: +List<Keyed>, later: Unit -> +List<Keyed>) -> +List<Keyed>:
  match first:
    case True{}: Con{item, Con{head, tail}}
    case False{}: Con{head, later(Unit{})}

def insert_keyed(+item: Keyed, list: +List<Keyed>) -> +List<Keyed>:
  match list:
    case Nil{}: [item]
    case Con{+head, +tail}:
      place_keyed(Nat.is_lt(keyed_weight(head), keyed_weight(item)), item, head, tail, _ => insert_keyed(item, tail))

def sort_keyed(keys: +List<F.Pack>, +target: FP.Target, acc: +List<Keyed>) -> +List<Keyed>:
  match keys:
    case Nil{}: acc
    case Con{+key, rest}: sort_keyed(rest, target, insert_keyed(Keyed{weight_of(target, key), key}, acc))

def keyed_keys(list: +List<Keyed>) -> +List<F.Pack>:
  match list:
    case Nil{}: []
    case Con{Keyed{weight, key}, rest}: Con{key, keyed_keys(rest)}

def hard_first(+target: FP.Target, alt: FP.Alt) -> +List<F.Pack>:
  FP.Alt{plan, rank, sig, ends, plays} = alt
  keyed_keys(sort_keyed(ends, target, []))

type Task is Data:
  Board{key: F.Pack, depth: Nat, root: Bool}
  Tries{key: F.Pack, depth: Nat, alts: +List<FP.Alt>, index: Nat, open: Bool}
  Ends{ends: +List<F.Pack>, depth: Nat, open: Bool}

def board_on(leaf: Bool, zero: Bool, ctx: Ctx, next: Ctx -> Ctx & V) -> Ctx & V:
  match leaf zero:
    case True{} _: (ctx, Safe{})
    case False{} True{}: (ctx, Unsafe{})
    case False{} False{}: next(ctx)

def after_known(v: V, ctx: Ctx, next: Ctx -> Ctx & V) -> Ctx & V:
  match v:
    case Safe{}: (ctx, Safe{})
    case Unsafe{}: (ctx, Unsafe{})
    case Unknown{}: next(ctx)

def compute_on(over: Bool, ctx: Ctx, +knobs: Knobs, +key: F.Pack, go: Ctx -> +List<FP.Alt> -> Ctx & V) -> Ctx & V:
  match over:
    case True{}: (cut(ctx), Unknown{})
    case False{}:
      +alts = fresh_alts(knobs, key)
      go(cache(ctx, key, alts), alts)

def compute(ctx: Ctx, +knobs: Knobs, +key: F.Pack, go: Ctx -> +List<FP.Alt> -> Ctx & V) -> Ctx & V:
  Ctx{memo, +spent, +steps, cut, touched} = ctx
  +budget = budget_of(knobs)
  compute_on(Bool.or(Nat.is_le(budget, spent), Nat.is_le(Nat.mul(budget, 4096n), steps)),
    Ctx{memo, spent, steps, cut, touched}, knobs, key, go)

def fetch(cached: Cached, ctx: Ctx, +knobs: Knobs, +key: F.Pack, go: Ctx -> +List<FP.Alt> -> Ctx & V) -> Ctx & V:
  match cached:
    case Got{alts}: go(ctx, alts)
    case NotYet{}: compute(ctx, knobs, key, go)

def look(pair: Ctx & Info, +knobs: Knobs, +key: F.Pack, +depth: Nat, go: Ctx -> +List<FP.Alt> -> Ctx & V) -> Ctx & V:
  (ctx, +info) = pair
  after_known(known(info, depth), ctx, c => fetch(cached_of(info), c, knobs, key, go))

def try_on(pair: Ctx & V, +key: F.Pack, +depth: Nat, +index: Nat, next: Ctx -> Bool -> Ctx & V) -> Ctx & V:
  (ctx, v) = pair
  match v:
    case Safe{}: (record(ctx, key, i => mark_safe(i, depth, index)), Safe{})
    case Unsafe{}: next(ctx, False{})
    case Unknown{}: next(ctx, True{})

def tries_done(open: Bool, ctx: Ctx, +key: F.Pack, +depth: Nat) -> Ctx & V:
  match open:
    case True{}: (ctx, Unknown{})
    case False{}: (record(ctx, key, i => mark_unsafe(i, depth)), Unsafe{})

def all_on(pair: Ctx & V, next: Ctx -> Bool -> Ctx & V) -> Ctx & V:
  (ctx, v) = pair
  match v:
    case Safe{}: next(ctx, False{})
    case Unsafe{}: (ctx, Unsafe{})
    case Unknown{}: next(ctx, True{})

def open_v(open: Bool) -> V:
  match open:
    case True{}: Unknown{}
    case False{}: Safe{}

# One recursive machine: a board looks up its memo and tries its plans, a
# plan asks every end board, an end board is again a board one bag
# shallower. `fuel` bounds the nesting only.
def solve(fuel: Nat, +knobs: Knobs, ctx: Ctx, task: Task) -> Ctx & V:
  match fuel task:
    case 0n _: (cut(ctx), Unknown{})
    case 1n+ +more Board{+key, +depth, root}:
      board_on(Bool.and(Bool.not(root), FP.target_has(target_of(knobs), key)), Nat.is_eq(depth, 0n), tick(ctx),
        c => look(info_of(c, key), knobs, key, depth,
          c2 => alts => solve(more, knobs, c2, Tries{key, depth, List.take(&2, FP.Alt, alts, width_of(knobs)), 0n, False{}})))
    case 1n+more Tries{key, depth, Nil{}, index, open}: tries_done(open, ctx, key, depth)
    case 1n+ +more Tries{+key, +depth, Con{alt, +rest}, +index, +open}:
      try_on(solve(more, knobs, ctx, Ends{hard_first(target_of(knobs), alt), Nat.sub(depth, 1n), False{}}), key, depth, index,
        c => u => solve(more, knobs, c, Tries{key, depth, rest, 1n+index, Bool.or(open, u)}))
    case 1n+more Ends{Nil{}, depth, open}: (ctx, open_v(open))
    case 1n+ +more Ends{Con{end, +rest}, +depth, +open}:
      all_on(solve(more, knobs, ctx, Board{end, depth, False{}}),
        c => u => solve(more, knobs, c, Ends{rest, depth, Bool.or(open, u)}))

# ---------------------------------------------------------------- roots

type Out is Data:
  Out{key: F.Pack, verdict: V, spent: Nat, cut: Bool, memo: Memo, touched: +List<F.Pack>}

def out_of(+key: F.Pack, pair: Ctx & V) -> Out:
  (ctx, v) = pair
  Ctx{memo, spent, steps, cut, touched} = ctx
  Out{key, v, spent, cut, memo, touched}

def solve_root(+knobs: Knobs, memo: Memo, +depth: Nat, +key: F.Pack) -> Out:
  out_of(key, solve(Nat.mul(1000n, 1000n), knobs, Ctx{memo, 0n, 0n, False{}, []}, Board{key, depth, True{}}))

# The roots of a batch are searched as parallel calls against one memo.
def roots_par(+knobs: Knobs, +memo: Memo, +depth: Nat, keys: +List<F.Pack>) -> +List<Out>:
  match keys:
    case Nil{}: []
    case Con{key, rest}:
      x xs = solve_root(knobs, memo, depth, key) roots_par(knobs, memo, depth, rest)
      Con{x, xs}

# Verdict of one root: 1 SAFE, 2 unsafe (search exhausted), 3 cut by budget.
def code_of(v: V) -> U32:
  match v:
    case Safe{}: 1
    case Unsafe{}: 2
    case Unknown{}: 3

type Verdict is Data:
  Verdict{key: F.Pack, code: U32, spent: Nat}

type Batch is Data:
  Batch{memo: Memo, verdicts: +List<Verdict>}

def absorb(outs: +List<Out>, memo: Memo, acc: +List<Verdict>) -> Batch:
  match outs:
    case Nil{}: Batch{memo, acc}
    case Con{Out{key, v, spent, cut, m, touched}, rest}:
      absorb(rest, merge_keys(touched, m, memo), Con{Verdict{key, code_of(v), spent}, acc})

def batch(+knobs: Knobs, +memo: Memo, +depth: Nat, keys: +List<F.Pack>) -> Batch:
  absorb(roots_par(knobs, memo, depth, keys), memo, [])

# ---------------------------------------------------------------- trees

# One node of a plan tree: a board that plays a bag with `alt`.
type Node is Data:
  Node{key: F.Pack, alt: FP.Alt}

type Item is Data:
  Item{key: F.Pack, root: Bool}

# all: every distinct board of the tree (tag 1 inner, 2 leaf, 3 both);
# leaves: distinct leaves; inner: distinct boards that play a plan; edges:
# the plan edges of the inner boards (FP's plays: one per board, remaining
# set and piece the plan meets over all orders); missing: SAFE boards whose
# plan was not found (always 0 unless the memo is inconsistent); stack: the
# boards still to visit.
type Walked is Data:
  Walked{all: F.BSet, boards: Nat, inner: Nat, leaves: Nat, edges: Nat, missing: Nat, nodes: +List<Node>,
    stack: +List<Item>}

def note(walked: Walked, +key: F.Pack, +bit: U32) -> Walked & Bool:
  Walked{+all, boards, inner, leaves, edges, missing, nodes, stack} = walked
  +old = F.find(all, key)
  (Walked{F.insert(all, key, U32.or(old, bit)), Nat.add(boards, FP.one_if(U32.is_zero(old))), inner, leaves, edges,
    missing, nodes, stack}, U32.is_zero(U32.and(old, bit)))

def leaf_seen(pair: Walked & Bool) -> Walked:
  (walked, fresh) = pair
  Walked{all, boards, inner, leaves, edges, missing, nodes, stack} = walked
  Walked{all, boards, inner, Nat.add(leaves, FP.one_if(fresh)), edges, missing, nodes, stack}

def alt_ends(alt: FP.Alt) -> +List<F.Pack>:
  FP.Alt{plan, rank, sig, ends, plays} = alt
  ends

def alt_plays(alt: FP.Alt) -> Nat:
  FP.Alt{plan, rank, sig, ends, plays} = alt
  U32.to_nat(plays)

def push_ends(ends: +List<F.Pack>, stack: +List<Item>) -> +List<Item>:
  match ends:
    case Nil{}: stack
    case Con{end, rest}: push_ends(rest, Con{Item{end, False{}}, stack})

def chosen(cached: Cached, +pick: Nat) -> Maybe<&2, FP.Alt>:
  match cached:
    case NotYet{}: None{}
    case Got{alts}: List.get(&2, FP.Alt, alts, pick)

def plan_at(info: Info) -> Maybe<&2, FP.Alt>:
  Info{cached, safe, unsafe, pick} = info
  chosen(cached, pick)

def expand(found: Maybe<&2, FP.Alt>, +key: F.Pack, walked: Walked) -> Walked:
  match found:
    case None{}:
      Walked{all, boards, inner, leaves, edges, missing, nodes, stack} = walked
      Walked{all, boards, inner, leaves, edges, 1n+missing, nodes, stack}
    case Some{+alt}:
      Walked{all, boards, inner, leaves, edges, missing, nodes, stack} = walked
      Walked{all, boards, 1n+inner, leaves, Nat.add(edges, alt_plays(alt)), missing, Con{Node{key, alt}, nodes},
        push_ends(alt_ends(alt), stack)}

def inner_seen(pair: Walked & Bool, +memo: Memo, +key: F.Pack) -> Walked:
  (walked, fresh) = pair
  match fresh:
    case False{}: walked
    case True{}: expand(plan_at(get(memo, key)), key, walked)

def visit(leaf: Bool, +memo: Memo, +key: F.Pack, walked: Walked) -> Walked:
  match leaf:
    case True{}: leaf_seen(note(walked, key, 2))
    case False{}: inner_seen(note(walked, key, 1), memo, key)

# Follow the recorded plans from SAFE boards. Each inner board is expanded
# once; its plan's ends are SAFE one bag shallower, so the walk ends.
def walk(fuel: Nat, +target: FP.Target, +memo: Memo, walked: Walked) -> Walked:
  match fuel walked:
    case 0n w: w
    case 1n+more Walked{all, boards, inner, leaves, edges, missing, nodes, Nil{}}:
      Walked{all, boards, inner, leaves, edges, missing, nodes, []}
    case 1n+more Walked{all, boards, inner, leaves, edges, missing, nodes, Con{Item{+key, root}, rest}}:
      walk(more, target, memo, visit(Bool.and(Bool.not(root), FP.target_has(target, key)), memo, key,
        Walked{all, boards, inner, leaves, edges, missing, nodes, rest}))

def roots_items(keys: +List<F.Pack>) -> +List<Item>:
  match keys:
    case Nil{}: []
    case Con{key, rest}: Con{Item{key, True{}}, roots_items(rest)}

def tree_of(+target: FP.Target, +memo: Memo, keys: +List<F.Pack>) -> Walked:
  walk(Nat.mul(1000n, Nat.mul(1000n, 1000n)), target, memo, Walked{F.Tip{}, 0n, 0n, 0n, 0n, 0n, [], roots_items(keys)})

# The distinct leaves of a walk.
def leaf_keys(entries: +List<F.Entry>) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, +tag}, rest}:
      keep_pack(U32.is_ne(U32.and(tag, 2), 0), key, leaf_keys(rest))

def walked_leaves(walked: Walked) -> +List<F.Pack>:
  Walked{all, boards, inner, leaves, edges, missing, nodes, stack} = walked
  leaf_keys(F.entries(all))

# ---------------------------------------------------------------- closure

# Roots tried so far, by verdict code (Verdict). A root's leaves are
# classified as SAFE roots, unsafe roots, roots cut by budget, or untried.
type Split is Data:
  Split{safe: Nat, unsafe: Nat, open: Nat, untried: +List<F.Pack>}

def split_add(+code: U32, +key: F.Pack, split: Split) -> Split:
  Split{safe, unsafe, open, untried} = split
  Split{Nat.add(safe, FP.one_if(U32.is_eq(code, 1))), Nat.add(unsafe, FP.one_if(U32.is_eq(code, 2))),
    Nat.add(open, FP.one_if(U32.is_eq(code, 3))), keep_pack(U32.is_eq(code, 0), key, untried)}

def split(keys: +List<F.Pack>, +tried: F.BSet, acc: Split) -> Split:
  match keys:
    case Nil{}: acc
    case Con{+key, rest}: split(rest, tried, split_add(F.find(tried, key), key, acc))

def tried_add(verdicts: +List<Verdict>, set: F.BSet) -> F.BSet:
  match verdicts:
    case Nil{}: set
    case Con{Verdict{key, code, spent}, rest}: tried_add(rest, F.insert(set, key, code))

# SAFE roots with their own leaves.
type Rooted is Data:
  Rooted{key: F.Pack, leaves: +List<F.Pack>}

def all_in(keys: +List<F.Pack>, +set: F.BSet) -> Bool:
  match keys:
    case Nil{}: True{}
    case Con{+key, rest}: Bool.and(U32.is_eq(F.find(set, key), 1), all_in(rest, set))

def rooted_keep(keep: Bool, +r: Rooted, rest: +List<Rooted>) -> +List<Rooted>:
  match keep:
    case True{}: Con{r, rest}
    case False{}: rest

def rooted_leaves(r: Rooted) -> +List<F.Pack>:
  Rooted{key, leaves} = r
  leaves

def rooted_key(r: Rooted) -> F.Pack:
  Rooted{key, leaves} = r
  key

def survivors(list: +List<Rooted>, +set: F.BSet) -> +List<Rooted>:
  match list:
    case Nil{}: []
    case Con{+r, rest}: rooted_keep(all_in(rooted_leaves(r), set), r, survivors(rest, set))

def set_of_rooted(list: +List<Rooted>, set: F.BSet) -> F.BSet:
  match list:
    case Nil{}: set
    case Con{r, rest}: set_of_rooted(rest, F.insert(set, rooted_key(r), 1))

def core_on(same: Bool, list: +List<Rooted>, next: +List<Rooted> -> +List<Rooted>) -> +List<Rooted>:
  match same:
    case True{}: list
    case False{}: next(list)

# The largest set of SAFE roots whose leaves are all in the set: a closed
# family candidate (with the inner boards of its trees), or empty.
def core(fuel: Nat, +list: +List<Rooted>) -> +List<Rooted>:
  match fuel:
    case 0n: list
    case 1n+more:
      +next = survivors(list, set_of_rooted(list, F.Tip{}))
      core_on(Nat.is_eq(List.length(&2, Rooted, next), List.length(&2, Rooted, list)), next, l => core(more, l))

def rooted_of(+target: FP.Target, +memo: Memo, keys: +List<F.Pack>) -> +List<Rooted>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}: Con{Rooted{key, walked_leaves(tree_of(target, memo, [key]))}, rooted_of(target, memo, rest)}

def safe_keys(verdicts: +List<Verdict>) -> +List<F.Pack>:
  match verdicts:
    case Nil{}: []
    case Con{Verdict{key, +code, spent}, rest}: keep_pack(U32.is_eq(code, 1), key, safe_keys(rest))

def tried_safe(entries: +List<F.Entry>) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, +tag}, rest}: keep_pack(U32.is_eq(tag, 1), key, tried_safe(rest))
