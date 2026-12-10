# Guided search: a bag plan chooses where pieces go, the AND-OR search
# repairs only the orders where the plan ends badly.
#
#   guided root b:
#     1. plan  P := best bag plan for b (FamilyPlan.plan_root), end boards E.
#        T := the end boards the goal accepts (targets): live members of the
#        family, or boards passing the knobs (height, holes) not marked dead.
#     2. solve b with acceptance "target, or any other board passing the knobs
#        and not dead" (F.Fresh over the family plus T as live boards) and
#        candidates "P's move for (piece, remaining set) first, then the
#        cost-ranked beam" (F.Guided). On the last piece targets come first.
#     3. MINIMISE (FamilyGrow.shrink, F.Guided around F.Trial) the boards the
#        strategy uses outside the family plus T, keeping T.
#
# probe (stage 1, a measurement) runs this from N sampled boards with an
# empty family and reports |T|, plan D, the final number of end boards, how
# many of them are in T, and solved or not. plain runs the same roots
# without a plan (grow's loose step and minimiser on an empty family), for
# comparison.
#
# grow-guided (stage 2) is FamilyGrow's grow loop with the guided step: a
# queued member is first searched into the family (strict, as in grow);
# otherwise a plan is searched with goal FP.Into (fewest rejected ends, then
# fewest ends outside the family: plans ending on members are preferred) and
# the guided step runs with the members and T as live targets. A guided
# search that does not win (in stage 1, 11 of 300 roots: the budget went to
# the plan's branches) falls back to grow's plain step; no win at all marks
# the member dead, as in grow. The checkpoint is grow's (tags 1, 2, 3, 9).
#
# Measured (H 6, K 2, MID 12, BEAM 4, BUDGET 20000, CAP 40; plan MID 14):
# probe on 300 grow members, median final end boards 20 (plain 494), 11
# unsolved. grow-guided, 15 minutes: 877 roots, 263 dead, 448 fallbacks,
# about 135-165 new boards per root with no downward trend (plain grow: 11
# dead, 60 per root late). Guidance shrinks a strategy's end boards on smooth
# boards but feeds the queue rougher boards it cannot sustain.
#
# This file is a producer. Every knob is a search limit, not a game rule; an
# unsolved root is UNKNOWN. A family it closes must pass the prune and
# FamilyReplay like any other.

import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./FamilySearch.bend as F
import ./FamilyGrow.bend as R
import ./FamilyPlan.bend as FP

# guided False: no plan (plain grow step, for comparison).
type Guide is Data:
  Guide{grow: R.Grow, plan: FP.PlanKnobs, guided: Bool}

# ---------------------------------------------------------------- hints

def hrule(rule: FP.Rule) -> F.HRule:
  FP.Rule{absent, present, partner} = rule
  F.HRule{absent, present, partner}

def hint_of(plan: FP.Plan, +mid: Nat) -> F.Hint:
  FP.Plan{o, i, s, z, t, l, j} = plan
  F.Hint{hrule(o), hrule(i), hrule(s), hrule(z), hrule(t), hrule(l), hrule(j), mid}

# ---------------------------------------------------------------- targets

def is_target(+knobs: F.Knobs, +family: F.BSet, +key: F.Pack) -> Bool:
  +tag = F.find(family, key)
  Bool.or(F.live(tag), Bool.and(U32.is_ne(F.status(tag), 3), F.board_passes(knobs, F.unpack(key))))

def add_target(ok: Bool, +key: F.Pack, set: F.BSet) -> F.BSet:
  match ok:
    case True{}: F.insert(set, key, 2)
    case False{}: set

# The family with every target end board marked live (tag 2).
def with_targets(ends: +List<F.Pack>, +knobs: F.Knobs, +family: F.BSet, set: F.BSet) -> F.BSet:
  match ends:
    case Nil{}: set
    case Con{+key, rest}: with_targets(rest, knobs, family, add_target(is_target(knobs, family, key), key, set))

def count_targets(ends: +List<F.Pack>, +knobs: F.Knobs, +family: F.BSet) -> Nat:
  match ends:
    case Nil{}: 0n
    case Con{+key, rest}: Nat.add(R.b1(is_target(knobs, family, key)), count_targets(rest, knobs, family))

# ---------------------------------------------------------------- one search

# uses: the end boards of the final strategy. first: the first strategy's
# end boards outside `base` (before minimising; base is the family without
# the targets, so for a probe on an empty family it counts them all).
type Ran is Data:
  Ran{solved: Bool, uses: +List<F.Pack>, first: Nat, resolves: Nat, plays: Nat}

def shrunk_ran(+first: Nat, +spent: Nat, shrunk: R.Shrunk) -> Ran:
  R.Shrunk{best, resolves, plays} = shrunk
  Ran{True{}, best, first, resolves, Nat.add(spent, plays)}

def ran_of(outcome: F.Outcome, +knobs: F.Knobs, +cap: Nat, +trial: F.Mode, +family: F.BSet, +base: F.BSet,
  +key: F.Pack) -> Ran:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}:
      +all = leaves
      +cand = R.by_cost(R.fresh_keys(family, all))
      +len = R.count(cand)
      shrunk_ran(R.count(R.fresh_keys(base, all)), U32.to_nat(plays),
        R.shrink(cap, knobs, trial, family, key, R.go_if(Nat.is_le(2n, len), R.DD{cand, 2n, 0n, R.Subs{}}), all, 0n, 0n))
    case F.Unknown{nodes, plays, lost, out}: Ran{False{}, [], 0n, 0n, U32.to_nat(plays)}

# Search with `loose` acceptance into `family`, then minimise with `trial`.
def run(+knobs: F.Knobs, +cap: Nat, +loose: F.Mode, +trial: F.Mode, +family: F.BSet, +base: F.BSet, +key: F.Pack) -> Ran:
  ran_of(F.solve(F.Env{knobs, loose, family}, F.unpack(key)), knobs, cap, trial, family, base, key)

# A guided run from a plan search's result: targets marked live, hinted
# modes. A root without a valid plan runs unguided (d = 0).
type Step is Data:
  Step{ran: Ran, d: Nat, g: Nat, set: F.BSet}

def knobs_of(gd: Guide) -> F.Knobs:
  Guide{R.Grow{knobs, cap, lcf}, plan, guided} = gd
  knobs

def cap_of(gd: Guide) -> Nat:
  Guide{R.Grow{knobs, cap, lcf}, plan, guided} = gd
  cap

def pknobs_of(gd: Guide) -> FP.PlanKnobs:
  Guide{grow, plan, guided} = gd
  plan

def unguided(+gd: Guide, +family: F.BSet, +key: F.Pack) -> Step:
  Step{run(knobs_of(gd), cap_of(gd), F.Fresh{}, F.Trial{}, family, family, key), 0n, 0n, family}

def hinted_step(+gd: Guide, +family: F.BSet, +key: F.Pack, +d: Nat, +hint: F.Hint, +ends: +List<F.Pack>) -> Step:
  +knobs = knobs_of(gd)
  +set = with_targets(ends, knobs, family, family)
  Step{run(knobs, cap_of(gd), F.Guided{F.Fresh{}, hint}, F.Guided{F.Trial{}, hint}, set, family, key), d,
    count_targets(ends, knobs, family), set}

def step_of(found: FP.Found, +gd: Guide, +family: F.BSet, +key: F.Pack) -> Step:
  FP.Found{root, plan, eval, evals, plays} = found
  match eval:
    case FP.Bad{p}: unguided(gd, family, key)
    case FP.Good{FP.Score{viol, fresh, d, worst, sum}, top, holes, ends, p}:
      hinted_step(gd, family, key, d, hint_of(plan, FP.mid_of(pknobs_of(gd))), ends)

def guided_of(gd: Guide) -> Bool:
  Guide{grow, plan, guided} = gd
  guided

def plan_step(guided: Bool, +gd: Guide, +goal: FP.Goal, +family: F.BSet, +key: F.Pack) -> Step:
  match guided:
    case True{}: step_of(FP.plan_root(goal, pknobs_of(gd), F.unpack(key)), gd, family, key)
    case False{}: unguided(gd, family, key)

# ---------------------------------------------------------------- probe

# g: target end boards of the plan; d: its D (0 without a plan); ends: end
# boards of the final strategy, in_g: how many of them are targets; first:
# end boards before minimising.
type Probe is Data:
  Probe{key: F.Pack, g: Nat, d: Nat, solved: Bool, first: Nat, ends: Nat, in_g: Nat, resolves: Nat, plays: Nat}

def probe_of(+key: F.Pack, step: Step) -> Probe:
  Step{Ran{solved, +uses, first, resolves, plays}, d, g, +set} = step
  +n = R.count(uses)
  Probe{key, g, d, solved, first, n, Nat.sub(n, R.count(R.fresh_keys(set, uses))), resolves, plays}

# Stage 1 runs on an empty family: every target is a board passing the knobs.
def probe(+gd: Guide, +key: F.Pack) -> Probe:
  probe_of(key, plan_step(guided_of(gd), gd, FP.Open{}, F.Tip{}, key))

def probe_all(+gd: Guide, keys: +List<F.Pack>) -> +List<Probe>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = probe(gd, key) probe_all(gd, rest)
      Con{x, xs}

# Balanced halves at every level, so each core gets a share (as
# FamilyWalk.recheck_par). Results keep the order of `keys`.
def probe_tree(fuel: Nat, +gd: Guide, count: Nat, keys: +List<F.Pack>) -> +List<Probe>:
  match fuel count:
    case 0n _: probe_all(gd, keys)
    case _ 0n: probe_all(gd, keys)
    case _ 1n: probe_all(gd, keys)
    case 1n+ +more 2n+ +rest:
      +half = Nat.div(2n+rest, 2n)
      +all = keys
      a b = probe_tree(more, gd, half, List.take(&2, F.Pack, all, half)) probe_tree(more, gd, Nat.sub(2n+rest, half), List.drop(&2, F.Pack, all, half))
      List.append(&2, Probe, a, b)

def probe_par(+gd: Guide, keys: +List<F.Pack>) -> +List<Probe>:
  +all = keys
  +count = List.length(&2, F.Pack, all)
  probe_tree(count, gd, count, all)

# ---------------------------------------------------------------- grow-guided

# Per root: the grow result and the guided step's plan D and target count
# (both 0 for a strict win or a root without a plan), and whether it was
# guided.
# fell: the guided search did not win and the plain step ran instead.
type Member is Data:
  Member{rooted: R.Rooted, d: Nat, g: Nat, guided: Bool, in_g: Nat, ends: Nat, fell: Bool}

def member_on(solved: Bool, +family: F.BSet, +key: F.Pack, +uses: +List<F.Pack>, +first: Nat, +resolves: Nat,
  +plays: Nat, +d: Nat, +g: Nat, +in_g: Nat, +fell: Bool) -> Member:
  match solved:
    case True{}:
      Member{R.Solved{key, uses, False{}, first, R.count(R.fresh_keys(family, uses)), resolves, plays}, d, g,
        Bool.not(Nat.is_eq(d, 0n)), in_g, R.count(uses), fell}
    case False{}: Member{R.Dead{key, plays}, d, g, Bool.not(Nat.is_eq(d, 0n)), 0n, 0n, fell}

def member_of(+family: F.BSet, +key: F.Pack, +fell: Bool, step: Step) -> Member:
  Step{Ran{solved, +uses, first, resolves, plays}, d, g, +set} = step
  member_on(solved, family, key, uses, first, resolves, plays, d, g, Nat.sub(R.count(uses), R.count(R.fresh_keys(set, uses))),
    fell)

def kept(step: Step) -> Bool:
  Step{Ran{solved, uses, first, resolves, plays}, +d, g, set} = step
  Bool.or(solved, Nat.is_eq(d, 0n))

# A guided step that does not win (its budget spent on the plan's branches)
# falls back to the plain step, so guidance never loses a root grow keeps.
def fall_on(keep: Bool, step: Step, +gd: Guide, +family: F.BSet, +key: F.Pack) -> Member:
  match keep:
    case True{}: member_of(family, key, False{}, step)
    case False{}: member_of(family, key, True{}, unguided(gd, family, key))

def settle(+step: Step, +gd: Guide, +family: F.BSet, +key: F.Pack) -> Member:
  fall_on(kept(step), step, gd, family, key)

def strict_member(first: F.Outcome, +gd: Guide, +family: F.BSet, +key: F.Pack) -> Member:
  match first:
    case F.Won{leaves, nodes, plays, lost}:
      Member{R.Solved{key, leaves, True{}, 0n, 0n, 0n, U32.to_nat(plays)}, 0n, 0n, False{}, 0n, 0n, False{}}
    case F.Unknown{nodes, plays, lost, out}:
      settle(plan_step(guided_of(gd), gd, FP.Into{knobs_of(gd), family}, family, key), gd, family, key)

def grow_member(+gd: Guide, +family: F.BSet, +key: F.Pack) -> Member:
  strict_member(F.solve(F.Env{knobs_of(gd), F.Known{}, family}, F.unpack(key)), gd, family, key)

def member_all(+gd: Guide, +family: F.BSet, keys: +List<F.Pack>) -> +List<Member>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = grow_member(gd, family, key) member_all(gd, family, rest)
      Con{x, xs}

def member_tree(fuel: Nat, +gd: Guide, +family: F.BSet, count: Nat, keys: +List<F.Pack>) -> +List<Member>:
  match fuel count:
    case 0n _: member_all(gd, family, keys)
    case _ 0n: member_all(gd, family, keys)
    case _ 1n: member_all(gd, family, keys)
    case 1n+ +more 2n+ +rest:
      +half = Nat.div(2n+rest, 2n)
      +all = keys
      a b = member_tree(more, gd, family, half, List.take(&2, F.Pack, all, half)) member_tree(more, gd, family, Nat.sub(2n+rest, half), List.drop(&2, F.Pack, all, half))
      List.append(&2, Member, a, b)

def member_par(+gd: Guide, +family: F.BSet, keys: +List<F.Pack>) -> +List<Member>:
  +all = keys
  +count = List.length(&2, F.Pack, all)
  member_tree(count, gd, family, count, all)

# Counters of a grow-guided slice: guided steps, roots that found no valid
# plan, guided steps that did not win (fell back to the plain step), roots
# left dead, and sums over guided wins of
# plan D, targets, end boards and end boards among the targets; ends_hist
# bins the end boards of guided wins (1-4, 5-8, 9-16, 17-32, 33-64, 65-256,
# 257+).
type Stats is Data:
  Stats{guided: Nat, noplan: Nat, fell: Nat, dead: Nat, wins: Nat, d: Nat, g: Nat, ends: Nat, in_g: Nat,
    h4: Nat, h8: Nat, h16: Nat, h32: Nat, h64: Nat, h256: Nat, hmore: Nat}

def zero_stats() -> Stats:
  Stats{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n}

def in_range(+n: Nat, lo: Nat, hi: Nat) -> Nat:
  R.b1(Bool.and(Nat.is_le(lo, n), Nat.is_le(n, hi)))

def is_dead(rooted: R.Rooted) -> Bool:
  match rooted:
    case R.Dead{key, plays}: True{}
    case _: False{}

def is_strict(rooted: R.Rooted) -> Bool:
  match rooted:
    case R.Solved{key, uses, strict, first, last, resolves, plays}: strict
    case _: False{}

# win: a guided step that solved the root (ends > 0 then).
def stat_win(+win: Nat, +d: Nat, +g: Nat, +ends: Nat, +in_g: Nat, stats: Stats) -> Stats:
  Stats{guided, noplan, fell, dead, wins, sd, sg, se, si, h4, h8, h16, h32, h64, h256, hmore} = stats
  Stats{guided, noplan, fell, dead, Nat.add(wins, win), Nat.add(sd, Nat.mul(win, d)), Nat.add(sg, Nat.mul(win, g)),
    Nat.add(se, Nat.mul(win, ends)), Nat.add(si, Nat.mul(win, in_g)),
    Nat.add(h4, Nat.mul(win, in_range(ends, 1n, 4n))), Nat.add(h8, Nat.mul(win, in_range(ends, 5n, 8n))),
    Nat.add(h16, Nat.mul(win, in_range(ends, 9n, 16n))), Nat.add(h32, Nat.mul(win, in_range(ends, 17n, 32n))),
    Nat.add(h64, Nat.mul(win, in_range(ends, 33n, 64n))), Nat.add(h256, Nat.mul(win, in_range(ends, 65n, 256n))),
    Nat.add(hmore, Nat.mul(win, R.b1(Nat.is_le(257n, ends))))}

# A guided win is a root solved by the guided step itself (not strict, not
# fallen back).
def stat_member(+dead_root: Bool, +strict: Bool, +d: Nat, +g: Nat, +guided: Bool, +in_g: Nat, +ends: Nat, +fell: Bool,
  stats: Stats) -> Stats:
  Stats{sguided, noplan, sfell, dead, wins, sd, sg, se, si, h4, h8, h16, h32, h64, h256, hmore} = stats
  +tried = Bool.not(strict)
  +planned = Bool.or(guided, fell)
  stat_win(R.b1(Bool.and(guided, Bool.not(dead_root))), d, g, ends, in_g,
    Stats{Nat.add(sguided, R.b1(planned)), Nat.add(noplan, R.b1(Bool.and(tried, Bool.not(planned)))), Nat.add(sfell, R.b1(fell)),
      Nat.add(dead, R.b1(dead_root)), wins, sd, sg, se, si, h4, h8, h16, h32, h64, h256, hmore})

def stat_members(members: +List<Member>, stats: Stats) -> Stats:
  match members:
    case Nil{}: stats
    case Con{Member{+rooted, d, g, guided, in_g, ends, fell}, rest}:
      stat_members(rest, stat_member(is_dead(rooted), is_strict(rooted), d, g, guided, in_g, ends, fell, stats))

def rooted_of(members: +List<Member>) -> +List<R.Rooted>:
  match members:
    case Nil{}: []
    case Con{Member{rooted, d, g, guided, in_g, ends, fell}, rest}: Con{rooted, rooted_of(rest)}

type Grower is Data:
  Grower{grower: R.Grower, stats: Stats}

def lcf_of(gd: Guide) -> Bool:
  Guide{R.Grow{knobs, cap, lcf}, plan, guided} = gd
  lcf

def guided_batch(+gd: Guide, g: R.Grower, taken: R.Taken, stats: Stats) -> Grower:
  R.Grower{set, book, queue, counts, hist, window} = g
  R.Taken{+keys, rest} = taken
  +family = set
  +members = member_par(gd, family, keys)
  Grower{R.absorb_all(rooted_of(members), lcf_of(gd),
    R.Grower{family, book, rest, R.counts_popped(counts, R.count(keys)), hist, window}), stat_members(members, stats)}

# Process up to `width` queued members in parallel and fold in the results.
def guided_step(+gd: Guide, +width: Nat, gg: Grower) -> Grower:
  Grower{g, stats} = gg
  R.Grower{set, book, queue, counts, hist, window} = g
  guided_batch(gd, R.Grower{set, book, [], counts, hist, window}, R.pop_n(width, queue, []), stats)
