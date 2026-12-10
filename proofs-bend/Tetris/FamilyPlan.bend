# Bag plans: one move per piece, optionally keyed on one partner piece.
#
# A plan answers each piece of a bag with a fixed move (rotation, column). A
# rule may instead name one partner piece and play a second move while that
# partner is still in the bag after the current piece is drawn, as T, L and
# J do in Proofs/BagOpening.bend. A plan has no other memory, so its play
# over all 5,040 orders of a full bag is a walk over remaining sets: a board
# with remaining set m comes from a board with set m + p by playing p.
# `evaluate` runs that walk once per remaining set, from 127 down to 1,
# keeping each set's boards distinct, and reports the end boards (set 0).
# With PlanKnobs.kinds below 127 (a sub-bag game, F.draw_sub) the bag is
# that set: the walk starts at `kinds`, and the beam and the sweeps place
# and vary only the kinds of the set (the rules of other kinds stay blank).
# A plan is valid when no order makes an invalid play, tops out or enters a
# board above MID (the boards are packed in sixteen bits per column).
#
# Score, smaller first: end boards outside the family (always 0 for the Open
# goal), then D (the number of distinct end boards), then the worst end
# board's F.cost, then the sum of end costs (the mean, at equal D).
#
# Search per root: a cooperative beam places the seven pieces once in a
# canonical order, ranking partial boards by F.cost plus LANE per column the
# new piece shares with pieces already placed, and keeps BEAM partial plans.
# Each final static plan seeds a local search (restarts): coordinate descent
# changes one piece's static move at a time while the score improves, then
# a partner pass lets a piece play a second move while one piece whose
# footprint meets its own is still in the bag, a pair pass makes two such
# pieces commute (see below), and these alternate with static sweeps while
# the score improves. The best plan over all seeds is kept.
# BUDGET bounds the plan evaluations per root, over all seeds.
#
# grow-plan (the end of this file) runs FamilyGrow's grow loop with a plan
# search first for every queued member: end boards must be live members or
# pass the grow knobs (height, holes) without being dead, and the score puts
# the number of end boards outside the family first. A member with no valid
# plan falls back to grow's AND-OR step. The plan is stored with the member
# (FamilyGrow tag-10 rows) so a checker can replay it without searching.
#
# This file is a producer. MID, BEAM, LANE and BUDGET are search knobs, not
# rules of the game; a root without a valid plan is UNKNOWN. A plan stored
# with a family member is replayed by FamilyReplay without any search.

import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as Pre
import ./Occupancy.bend as O
import ./FamilySearch.bend as F
import ./FamilyGrow.bend as R

# ---------------------------------------------------------------- plans

type PlanKnobs is Data:
  PlanKnobs{mid: Nat, beam: Nat, budget: Nat, lane: Nat, kinds: U32}

# partner is a piece mask; 0 makes the rule static (absent always).
type Rule is Data:
  Rule{absent: P.AtlasMove, present: P.AtlasMove, partner: U32}

type Plan is Data:
  Plan{o: Rule, i: Rule, s: Rule, z: Rule, t: Rule, l: Rule, j: Rule}

def mv(rotation: G.Rotation, column: Nat) -> P.AtlasMove:
  P.AtlasMove{rotation, column}

def static(+move: P.AtlasMove) -> Rule:
  Rule{move, move, 0}

def blank() -> Plan:
  +r = static(mv(G.R0{}, 0n))
  Plan{r, r, r, r, r, r, r}

def rule_of(piece: G.Piece, plan: Plan) -> Rule:
  match piece plan:
    case G.O{} Plan{o, i, s, z, t, l, j}: o
    case G.I{} Plan{o, i, s, z, t, l, j}: i
    case G.S{} Plan{o, i, s, z, t, l, j}: s
    case G.Z{} Plan{o, i, s, z, t, l, j}: z
    case G.T{} Plan{o, i, s, z, t, l, j}: t
    case G.L{} Plan{o, i, s, z, t, l, j}: l
    case G.J{} Plan{o, i, s, z, t, l, j}: j

def with_rule(piece: G.Piece, plan: Plan, rule: Rule) -> Plan:
  match piece plan:
    case G.O{} Plan{o, i, s, z, t, l, j}: Plan{rule, i, s, z, t, l, j}
    case G.I{} Plan{o, i, s, z, t, l, j}: Plan{o, rule, s, z, t, l, j}
    case G.S{} Plan{o, i, s, z, t, l, j}: Plan{o, i, rule, z, t, l, j}
    case G.Z{} Plan{o, i, s, z, t, l, j}: Plan{o, i, s, rule, t, l, j}
    case G.T{} Plan{o, i, s, z, t, l, j}: Plan{o, i, s, z, rule, l, j}
    case G.L{} Plan{o, i, s, z, t, l, j}: Plan{o, i, s, z, t, rule, j}
    case G.J{} Plan{o, i, s, z, t, l, j}: Plan{o, i, s, z, t, l, rule}

def pick_move(rule: Rule, after: U32) -> P.AtlasMove:
  Rule{absent, present, partner} = rule
  Bool.pick(P.AtlasMove, U32.is_ne(U32.and(after, partner), 0), present, absent)

# The move for a piece drawn when `after` is the set still in the bag.
def move_of(plan: Plan, piece: G.Piece, after: U32) -> P.AtlasMove:
  pick_move(rule_of(piece, plan), after)

# The fixed-lane opening of Proofs/BagOpening.bend as a plan.
def opening_plan() -> Plan:
  Plan{static(mv(G.R0{}, 5n)), static(mv(G.R90{}, 2n)), static(mv(G.R90{}, 3n)), static(mv(G.R90{}, 0n)),
    Rule{mv(G.R270{}, 0n), mv(G.R90{}, 0n), G.piece_mask(G.Z{})},
    Rule{mv(G.R90{}, 8n), mv(G.R0{}, 7n), G.piece_mask(G.J{})},
    Rule{mv(G.R90{}, 7n), mv(G.R0{}, 7n), G.piece_mask(G.L{})}}

# ---------------------------------------------------------------- goals

# Open accepts every end board. Into accepts live members of the family
# (counted as old) and, as new boards, boards passing the knob predicate
# that the family does not mark dead (status 3).
type Goal is Data:
  Open{}
  Into{knobs: F.Knobs, family: F.BSet}

# fresh: 1 for a board outside the family; bad: 1 for a rejected board.
type Mark is Data:
  Mark{fresh: Nat, bad: Nat}

def mark_of(+tag: U32, +fits: Bool) -> Mark:
  Mark{Bool.pick(Nat, F.live(tag), 0n, 1n),
    Bool.pick(Nat, Bool.or(F.live(tag), Bool.and(U32.is_ne(F.status(tag), 3), fits)), 0n, 1n)}

def end_mark(goal: Goal, +key: F.Pack, +shape: F.Profile) -> Mark:
  match goal:
    case Open{}: Mark{0n, 0n}
    case Into{knobs, family}: mark_of(F.find(family, key), F.passes(knobs, shape))

# ---------------------------------------------------------------- evaluation

type Run is Type:
  Run{sets: Array<F.BSet>, plays: U32, ok: Bool}

def landed(mid: Nat, outcome: G.Outcome) -> Maybe<&2, G.Board>:
  match outcome:
    case G.Played{G.State{+board, remaining}, lines}:
      Bool.pick(Maybe<&2, G.Board>, Nat.is_le(G.height(O.rows(board)), mid), Some{board}, None{})
    case _: None{}

def insert_at(pair: Array<F.BSet> & F.BSet, +mask: U32, +key: F.Pack) -> Array<F.BSet>:
  (sets, set) = pair
  Array.set(F.BSet, sets, mask, F.insert(set, key, 1))

def stored_at(found: Maybe<&2, G.Board>, +after: U32, sets: Array<F.BSet>, plays: U32) -> Run:
  match found:
    case None{}: Run{sets, plays, False{}}
    case Some{board}: Run{insert_at(Array.swap(F.BSet, sets, after, F.Tip{}), after, F.pack(board)), plays, True{}}

def play_piece(go: Bool, +plan: Plan, +mid: Nat, +board: G.Board, +mask: U32, +piece: G.Piece,
  sets: Array<F.BSet>, plays: U32, ok: Bool) -> Run:
  match go:
    case False{}: Run{sets, plays, ok}
    case True{}:
      +after = U32.and(mask, U32.not(G.piece_mask(piece)))
      stored_at(landed(mid, P.play_move(G.Turn{board, after, piece}, move_of(plan, piece, after))), after, sets,
        (plays + 1 : U32))

def expand_pieces(pieces: +List<G.Piece>, +plan: Plan, +mid: Nat, +board: G.Board, +mask: U32, run: Run) -> Run:
  match pieces:
    case Nil{}: run
    case Con{+piece, rest}:
      Run{sets, plays, +ok} = run
      expand_pieces(rest, plan, mid, board, mask,
        play_piece(Bool.and(ok, U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0)), plan, mid, board, mask, piece,
          sets, plays, ok))

def expand_boards(boards: +List<F.Entry>, +plan: Plan, +mid: Nat, +mask: U32, run: Run) -> Run:
  match boards:
    case Nil{}: run
    case Con{F.Entry{key, tag}, rest}:
      expand_boards(rest, plan, mid, mask, expand_pieces(G.pieces(), plan, mid, F.unpack(key), mask, run))

def sweep_set(ok: Bool, pair: Array<F.BSet> & F.BSet, +plan: Plan, +mid: Nat, +mask: U32, plays: U32) -> Run:
  match ok:
    case False{}:
      (sets, set) = pair
      Run{sets, plays, False{}}
    case True{}:
      (sets, set) = pair
      expand_boards(F.entries(set), plan, mid, mask, Run{sets, plays, True{}})

def sweep(count: Nat, +plan: Plan, +mid: Nat, +mask: U32, run: Run) -> Run:
  match count:
    case 0n: run
    case 1n+more:
      Run{sets, plays, ok} = run
      sweep(more, plan, mid, (mask - 1 : U32), sweep_set(ok, Array.swap(F.BSet, sets, mask, F.Tip{}), plan, mid, mask, plays))

type Ends is Data:
  Ends{d: Nat, worst: Nat, sum: Nat, top: Nat, holes: Nat, fresh: Nat, viol: Nat, keys: +List<F.Pack>}

def add_end(mark: Mark, shape: F.Profile, key: F.Pack, acc: Ends) -> Ends:
  Mark{more, good} = mark
  F.Profile{+top, +holes, +total, +bump, +cells} = shape
  Ends{d, worst, sum, t, h, fresh, viol, keys} = acc
  +c = F.cost(F.Profile{top, holes, total, bump, cells})
  Ends{1n+d, Nat.max(worst, c), Nat.add(sum, c), Nat.max(t, top), Nat.max(h, holes), Nat.add(fresh, more),
    Nat.add(viol, good), Con{key, keys}}

def tally_ends(+goal: Goal, entries: +List<F.Entry>, acc: Ends) -> Ends:
  match entries:
    case Nil{}: acc
    case Con{F.Entry{+key, tag}, rest}:
      +shape = F.profile(F.unpack(key))
      tally_ends(goal, rest, add_end(end_mark(goal, key, shape), shape, key, acc))

# viol: end boards the goal rejects. A plan with viol > 0 is not valid but
# still ranks, so the search can walk towards valid plans.
type Score is Data:
  Score{viol: Nat, fresh: Nat, d: Nat, worst: Nat, sum: Nat}

# Good carries the end boards; Bad is a plan that plays invalidly, tops out
# or leaves MID on some order.
type Eval is Data:
  Bad{plays: U32}
  Good{score: Score, top: Nat, holes: Nat, ends: +List<F.Pack>, plays: U32}

def graded(ends: Ends, plays: U32) -> Eval:
  Ends{d, worst, sum, top, holes, fresh, viol, keys} = ends
  Good{Score{viol, fresh, d, worst, sum}, top, holes, keys, plays}

def judged(ok: Bool, pair: Array<F.BSet> & F.BSet, goal: Goal, plays: U32) -> Eval:
  match ok:
    case False{}: Bad{plays}
    case True{}:
      (sets, set) = pair
      graded(tally_ends(goal, F.entries(set), Ends{0n, 0n, 0n, 0n, 0n, 0n, 0n, []}), plays)

def finish(goal: Goal, run: Run) -> Eval:
  Run{sets, plays, ok} = run
  judged(ok, Array.swap(F.BSet, sets, 0, F.Tip{}), goal, plays)

# Replay a plan over every order of one full bag from a boundary board.
def evaluate(goal: Goal, +plan: Plan, +mid: Nat, +kinds: U32, root: G.Board) -> Eval:
  start = Array.set(F.BSet, Array.new(F.BSet, 7n, F.Tip{}), kinds, F.insert(F.Tip{}, F.pack(root), 1))
  finish(goal, sweep(U32.to_nat(kinds), plan, mid, kinds, Run{start, 0, True{}}))

def eval_plays(e: Eval) -> Nat:
  match e:
    case Bad{plays}: U32.to_nat(plays)
    case Good{score, top, holes, ends, plays}: U32.to_nat(plays)

# A valid plan: no order fails and the goal accepts every end board.
def valid(e: Eval) -> Bool:
  match e:
    case Bad{plays}: False{}
    case Good{Score{viol, fresh, d, worst, sum}, top, holes, ends, plays}: Nat.is_eq(viol, 0n)

# ---------------------------------------------------------------- comparison

def is_lt(c: Cmp) -> Bool:
  match c:
    case LT{}: True{}
    case _: False{}

def score_cmp(a: Score, b: Score) -> Cmp:
  Score{v1, f1, d1, w1, s1} = a
  Score{v2, f2, d2, w2, s2} = b
  F.then_cmp(Nat.cmp(v1, v2), F.then_cmp(Nat.cmp(f1, f2), F.then_cmp(Nat.cmp(d1, d2), F.then_cmp(Nat.cmp(w1, w2), Nat.cmp(s1, s2)))))

def improves(cand: Eval, best: Eval) -> Bool:
  match cand best:
    case Bad{p} _: False{}
    case Good{s, t, h, e, p} Bad{q}: True{}
    case Good{s, t, h, e, p} Good{s2, t2, h2, e2, q}: is_lt(score_cmp(s, s2))

# ---------------------------------------------------------------- alternatives

# The plan-tree search (Tetris/FamilyPlanTree.bend) needs several plans per
# board, not only the best. Every plan the search below evaluates that plays
# every order (Good, whatever its goal score) is offered to a pool of up to
# `room` alternatives with distinct end-board sets, kept in Rank order: end
# boards outside the target class first, then D, the worst end cost, the
# largest end cell count (fewest rows cleared in the worst order: an end
# board has root cells + 28 - 10 * rows, or 4 |kinds| for a sub-bag) and
# the sum of end costs. Two plans
# have the same end set when D and an order-free hash of the end keys agree;
# the first one kept stays. A pool with room 0 keeps nothing and leaves the
# search exactly as it was.
type Target is Data:
  Target{height: Nat, holes: Nat, bump: Nat}

def in_target(target: Target, shape: F.Profile) -> Bool:
  Target{height, limit, most} = target
  F.Profile{top, holes, total, bump, cells} = shape
  Bool.and(Nat.is_le(top, height), Bool.and(Nat.is_le(holes, limit), Nat.is_le(bump, most)))

def target_has(target: Target, key: F.Pack) -> Bool:
  in_target(target, F.profile(F.unpack(key)))

type Rank is Data:
  Rank{out: Nat, d: Nat, worst: Nat, cells: Nat, sum: Nat}

type Alt is Data:
  Alt{plan: Plan, rank: Rank, sig: U32, ends: +List<F.Pack>, plays: U32}

type Pool is Data:
  Pool{room: Nat, target: Target, alts: +List<Alt>}

def no_pool() -> Pool:
  Pool{0n, Target{0n, 0n, 0n}, []}

def one_if(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

def cells_of(shape: F.Profile) -> Nat:
  F.Profile{top, holes, total, bump, cells} = shape
  cells

def rank_end(+target: Target, +key: F.Pack, acc: Rank & U32) -> Rank & U32:
  (rank, sig) = acc
  Rank{out, d, worst, cells, sum} = rank
  +shape = F.profile(F.unpack(key))
  +c = F.cost(shape)
  (Rank{Nat.add(out, one_if(Bool.not(in_target(target, shape)))), 1n+d, Nat.max(worst, c), Nat.max(cells, cells_of(shape)),
    Nat.add(sum, c)}, (sig + F.hash(key, 0) : U32))

def rank_ends(keys: +List<F.Pack>, +target: Target, acc: Rank & U32) -> Rank & U32:
  match keys:
    case Nil{}: acc
    case Con{+key, rest}: rank_ends(rest, target, rank_end(target, key, acc))

def rank_cmp(a: Rank, b: Rank) -> Cmp:
  Rank{o1, d1, w1, c1, s1} = a
  Rank{o2, d2, w2, c2, s2} = b
  F.then_cmp(Nat.cmp(o1, o2), F.then_cmp(Nat.cmp(d1, d2), F.then_cmp(Nat.cmp(w1, w2),
    F.then_cmp(Nat.cmp(c1, c2), Nat.cmp(s1, s2)))))

def not_gt(c: Cmp) -> Bool:
  match c:
    case GT{}: False{}
    case _: True{}

def rank_le(a: Rank, b: Rank) -> Bool:
  not_gt(rank_cmp(a, b))

def alt_rank(alt: Alt) -> Rank:
  Alt{plan, rank, sig, ends, plays} = alt
  rank

def rank_d(rank: Rank) -> Nat:
  Rank{o, d, w, c, s} = rank
  d

def same_set(alt: Alt, +sig: U32, +d: Nat) -> Bool:
  Alt{plan, rank, sig2, ends, plays} = alt
  Bool.and(U32.is_eq(sig, sig2), Nat.is_eq(d, rank_d(rank)))

def has_set(alts: +List<Alt>, +sig: U32, +d: Nat) -> Bool:
  match alts:
    case Nil{}: False{}
    case Con{alt, rest}: Bool.or(same_set(alt, sig, d), has_set(rest, sig, d))

def place_alt(later_than_head: Bool, +room: Nat, alt: Alt, head: Alt, tail: +List<Alt>,
  later: Unit -> +List<Alt>) -> +List<Alt>:
  match later_than_head:
    case True{}: Con{head, later(Unit{})}
    case False{}: Con{alt, List.take(&2, Alt, Con{head, tail}, room)}

# Insert after every alternative of equal or better rank; keep `width`.
def insert_alt(width: Nat, +alt: Alt, list: +List<Alt>) -> +List<Alt>:
  match width list:
    case 0n _: []
    case 1n+room Nil{}: [alt]
    case 1n+ +room Con{+head, +tail}:
      place_alt(rank_le(alt_rank(head), alt_rank(alt)), room, alt, head, tail, _ => insert_alt(room, alt, tail))

def offer_new(fresh: Bool, +room: Nat, alt: Alt, alts: +List<Alt>) -> +List<Alt>:
  match fresh:
    case True{}: insert_alt(room, alt, alts)
    case False{}: alts

def offer_ranked(pair: Rank & U32, plan: Plan, +ends: +List<F.Pack>, plays: U32, +room: Nat, +alts: +List<Alt>) ->
  +List<Alt>:
  (rank, +sig) = pair
  Rank{o, +d, w, c, s} = rank
  offer_new(Bool.not(has_set(alts, sig, d)), room, Alt{plan, Rank{o, d, w, c, s}, sig, ends, plays}, alts)

def offer(+eval: Eval, plan: Plan, +room: Nat, +target: Target, alts: +List<Alt>) -> +List<Alt>:
  match eval:
    case Bad{p}: alts
    case Good{score, top, holes, +ends, plays}:
      offer_ranked(rank_ends(ends, target, (Rank{0n, 0n, 0n, 0n, 0n}, 0)), plan, ends, plays, room, alts)

def pool_if(empty: Bool, +room: Nat, +target: Target, alts: +List<Alt>, +eval: Eval, plan: Plan) -> Pool:
  match empty:
    case True{}: Pool{room, target, alts}
    case False{}: Pool{room, target, offer(eval, plan, room, target, alts)}

def pool_add(pool: Pool, +eval: Eval, plan: Plan) -> Pool:
  Pool{+room, +target, alts} = pool
  pool_if(Nat.is_eq(room, 0n), room, target, alts, eval, plan)

def pool_alts(pool: Pool) -> +List<Alt>:
  Pool{room, target, alts} = pool
  alts

# ---------------------------------------------------------------- search

type Job is Data:
  Job{goal: Goal, knobs: PlanKnobs, root: G.Board}

type Best is Data:
  Best{plan: Plan, eval: Eval, evals: Nat, gains: Nat, plays: Nat, pool: Pool}

def none_with(pool: Pool) -> Best:
  Best{blank(), Bad{0}, 0n, 0n, 0n, pool}

def none_yet() -> Best:
  none_with(no_pool())

def plan_of(best: Best) -> Plan:
  Best{plan, eval, evals, gains, plays, pool} = best
  plan

def gains_of(best: Best) -> Nat:
  Best{plan, eval, evals, gains, plays, pool} = best
  gains

def budget_of(job: Job) -> Nat:
  Job{goal, PlanKnobs{mid, beam, budget, lane, kinds}, root} = job
  budget

def keep_on(better: Bool, cand: Eval, plan: Plan, bplan: Plan, beval: Eval, +evals: Nat, +gains: Nat,
  +plays: Nat, +pool: Pool) -> Best:
  match better:
    case True{}: Best{plan, cand, evals, 1n+gains, plays, pool}
    case False{}: Best{bplan, beval, evals, gains, plays, pool}

def keep_better(+cand: Eval, +plan: Plan, best: Best) -> Best:
  Best{bplan, +beval, evals, gains, plays, pool} = best
  keep_on(improves(cand, beval), cand, plan, bplan, beval, 1n+evals, gains, Nat.add(plays, eval_plays(cand)),
    pool_add(pool, cand, plan))

def spend(open: Bool, +job: Job, +plan: Plan, best: Best) -> Best:
  match open:
    case False{}: best
    case True{}:
      Job{goal, PlanKnobs{mid, beam, budget, lane, kinds}, root} = job
      keep_better(evaluate(goal, plan, mid, kinds, root), plan, best)

# Evaluate a candidate plan while the budget lasts; keep it if it scores better.
def consider(+job: Job, plan: Plan, best: Best) -> Best:
  Best{bplan, beval, +evals, gains, plays, pool} = best
  spend(Nat.is_lt(evals, budget_of(job)), job, plan, Best{bplan, beval, evals, gains, plays, pool})

# Static descent: one piece's move at a time.
def try_static(+job: Job, piece: G.Piece, +move: P.AtlasMove, best: Best) -> Best:
  Best{+plan, eval, evals, gains, plays, pool} = best
  consider(job, with_rule(piece, plan, static(move)), Best{plan, eval, evals, gains, plays, pool})

def try_moves(moves: +List<P.AtlasMove>, +job: Job, +piece: G.Piece, best: Best) -> Best:
  match moves:
    case Nil{}: best
    case Con{move, rest}: try_moves(rest, job, piece, try_static(job, piece, move, best))

def static_sweep(pieces: +List<G.Piece>, +job: Job, best: Best) -> Best:
  match pieces:
    case Nil{}: best
    case Con{+piece, rest}: static_sweep(rest, job, try_moves(Pre.actions(piece), job, piece, best))

def go_on(gained: Bool, best: Best, next: Best -> Best) -> Best:
  match gained:
    case True{}: next(best)
    case False{}: best

# The kinds of a sub-bag (all seven for 127), in the given order.
def kind_if(keep: Bool, piece: G.Piece, rest: +List<G.Piece>) -> +List<G.Piece>:
  match keep:
    case True{}: Con{piece, rest}
    case False{}: rest

def in_kinds(pieces: +List<G.Piece>, +kinds: U32) -> +List<G.Piece>:
  match pieces:
    case Nil{}: []
    case Con{+piece, rest}:
      kind_if(U32.is_ne(U32.and(kinds, G.piece_mask(piece)), 0), piece, in_kinds(rest, kinds))

def kinds_of(knobs: PlanKnobs) -> U32:
  PlanKnobs{mid, beam, budget, lane, kinds} = knobs
  kinds

def job_pieces(job: Job) -> +List<G.Piece>:
  Job{goal, knobs, root} = job
  in_kinds(G.pieces(), kinds_of(knobs))

def descend(fuel: Nat, +job: Job, +best: Best) -> Best:
  match fuel:
    case 0n: best
    case 1n+more:
      +after = static_sweep(job_pieces(job), job, best)
      go_on(Nat.is_lt(gains_of(best), gains_of(after)), after, b => descend(more, job, b))

# Partner pass: footprints decide which pieces may serve as partners.
def span(shape: G.Shape, column: Nat) -> U32:
  G.Shape{a, b, c, d, width} = shape
  U32.shln((U32.shln(1, width) - 1 : U32), column)

def foot(piece: G.Piece, move: P.AtlasMove) -> U32:
  P.AtlasMove{rotation, column} = move
  span(G.shape(piece, rotation), column)

def rule_foot(+piece: G.Piece, rule: Rule) -> U32:
  Rule{absent, present, partner} = rule
  U32.or(foot(piece, absent), foot(piece, present))

def keep_piece(keep: Bool, piece: G.Piece, rest: +List<G.Piece>) -> +List<G.Piece>:
  match keep:
    case True{}: Con{piece, rest}
    case False{}: rest

def overlaps(others: +List<G.Piece>, +piece: G.Piece, +plan: Plan, +mine: U32) -> +List<G.Piece>:
  match others:
    case Nil{}: []
    case Con{+q, rest}:
      keep_piece(Bool.and(U32.is_ne(G.piece_mask(q), G.piece_mask(piece)),
        U32.is_ne(U32.and(mine, rule_foot(q, rule_of(q, plan))), 0)), q, overlaps(rest, piece, plan, mine))

def side_rule(side: Bool, rule: Rule, move: P.AtlasMove, partner: U32) -> Rule:
  match side:
    case True{}:
      Rule{absent, present, old} = rule
      Rule{absent, move, partner}
    case False{}:
      Rule{absent, present, old} = rule
      Rule{move, present, partner}

def try_side(side: Bool, +job: Job, +piece: G.Piece, partner: U32, move: P.AtlasMove, best: Best) -> Best:
  Best{+plan, eval, evals, gains, plays, pool} = best
  consider(job, with_rule(piece, plan, side_rule(side, rule_of(piece, plan), move, partner)),
    Best{plan, eval, evals, gains, plays, pool})

def try_partner_moves(moves: +List<P.AtlasMove>, +job: Job, +piece: G.Piece, +partner: U32, best: Best) -> Best:
  match moves:
    case Nil{}: best
    case Con{+move, rest}:
      try_partner_moves(rest, job, piece, partner,
        try_side(False{}, job, piece, partner, move, try_side(True{}, job, piece, partner, move, best)))

def try_partners(partners: +List<G.Piece>, +job: Job, +piece: G.Piece, best: Best) -> Best:
  match partners:
    case Nil{}: best
    case Con{q, rest}:
      try_partners(rest, job, piece, try_partner_moves(Pre.actions(piece), job, piece, G.piece_mask(q), best))

def partner_sweep(pieces: +List<G.Piece>, +job: Job, +best: Best) -> Best:
  match pieces:
    case Nil{}: best
    case Con{+piece, rest}:
      +plan = plan_of(best)
      partner_sweep(rest, job,
        try_partners(overlaps(job_pieces(job), piece, plan, rule_foot(piece, rule_of(piece, plan))), job, piece, best))

# Commuting pairs. Two pieces p, q sharing a lane can make the lane's board
# independent of their order: p plays a1 when it comes first (q still in the
# bag) and b2 after q, q plays a2 after p and b1 when it comes first, with
# a1 then a2 and b1 then b2 leaving the same board. The pair pass finds such
# move quadruples on the root board (other lanes ignored), with every move
# inside the pair's lane (their current footprints, one column wider), keeps the
# `pairs()` cheapest common boards, and evaluates each as a whole plan.
def rot_code(rotation: G.Rotation) -> U32:
  match rotation:
    case G.R0{}: 0
    case G.R90{}: 1
    case G.R180{}: 2
    case G.R270{}: 3

def code_rot(+code: U32) -> G.Rotation:
  Bool.pick(G.Rotation, U32.is_eq(code, 0), G.R0{}, Bool.pick(G.Rotation, U32.is_eq(code, 1), G.R90{},
    Bool.pick(G.Rotation, U32.is_eq(code, 2), G.R180{}, G.R270{})))

def code_of(move: P.AtlasMove) -> U32:
  P.AtlasMove{rotation, column} = move
  U32.or(U32.shln(rot_code(rotation), 4n), U32.from_nat(column))

def move_code(+code: U32) -> P.AtlasMove:
  mv(code_rot(U32.and(U32.shrn(code, 4n), 3)), U32.to_nat(U32.and(code, 15)))

# Tag of a two-move board: bit 16 set (never 0), first move code in bits
# 8..15, second in bits 0..7.
def two_tag(first: U32, second: U32) -> U32:
  U32.or(U32.shln(1, 16n), U32.or(U32.shln(first, 8n), second))

def put_two(found: Maybe<&2, G.Board>, first: U32, second: U32, set: F.BSet) -> F.BSet:
  match found:
    case None{}: set
    case Some{board}: F.insert(set, F.pack(board), two_tag(first, second))

def second_moves(moves: +List<P.AtlasMove>, +mid: Nat, +board: G.Board, +piece: G.Piece, +first: U32,
  set: F.BSet) -> F.BSet:
  match moves:
    case Nil{}: set
    case Con{+move, rest}:
      second_moves(rest, mid, board, piece, first,
        put_two(landed(mid, P.play_move(G.Turn{board, 0, piece}, move)), first, code_of(move), set))

def keep_move(keep: Bool, move: P.AtlasMove, rest: +List<P.AtlasMove>) -> +List<P.AtlasMove>:
  match keep:
    case True{}: Con{move, rest}
    case False{}: rest

# The moves of a piece whose footprint lies inside the lane columns.
def in_lane(moves: +List<P.AtlasMove>, +piece: G.Piece, +lane: U32) -> +List<P.AtlasMove>:
  match moves:
    case Nil{}: []
    case Con{+move, rest}:
      keep_move(U32.is_zero(U32.and(foot(piece, move), U32.not(lane))), move, in_lane(rest, piece, lane))

def after_first(found: Maybe<&2, G.Board>, +mid: Nat, +second: G.Piece, +lane: U32, first: U32, set: F.BSet) -> F.BSet:
  match found:
    case None{}: set
    case Some{+board}: second_moves(in_lane(Pre.actions(second), second, lane), mid, board, second, first, set)

# Every board left by p then q from the root, both inside the lane, tagged
# with both moves.
def two_boards(moves: +List<P.AtlasMove>, +mid: Nat, +root: G.Board, +p: G.Piece, +q: G.Piece, +lane: U32,
  set: F.BSet) -> F.BSet:
  match moves:
    case Nil{}: set
    case Con{+move, rest}:
      two_boards(rest, mid, root, p, q, lane,
        after_first(landed(mid, P.play_move(G.Turn{root, 0, p}, move)), mid, q, lane, code_of(move), set))

type Pairing is Data:
  Pairing{forward: U32, backward: U32, rank: Nat}

def pairing_rank(pairing: Pairing) -> Nat:
  Pairing{forward, backward, rank} = pairing
  rank

def place_pairing(later_than_head: Bool, +room: Nat, item: Pairing, head: Pairing, tail: +List<Pairing>,
  later: Unit -> +List<Pairing>) -> +List<Pairing>:
  match later_than_head:
    case True{}: Con{head, later(Unit{})}
    case False{}: Con{item, List.take(&2, Pairing, Con{head, tail}, room)}

def insert_pairing(width: Nat, +item: Pairing, list: +List<Pairing>) -> +List<Pairing>:
  match width list:
    case 0n _: []
    case 1n+room Nil{}: [item]
    case 1n+ +room Con{+head, +tail}:
      place_pairing(Nat.is_le(pairing_rank(head), pairing_rank(item)), room, item, head, tail,
        _ => insert_pairing(room, item, tail))

def pairs() -> Nat:
  6n

def pairing_if(missing: Bool, forward: U32, backward: U32, key: F.Pack, list: +List<Pairing>) -> +List<Pairing>:
  match missing:
    case True{}: list
    case False{}: insert_pairing(pairs(), Pairing{forward, backward, F.cost(F.profile(F.unpack(key)))}, list)

def pairing_of(+forward: U32, backward: U32, key: F.Pack, list: +List<Pairing>) -> +List<Pairing>:
  pairing_if(U32.is_zero(forward), forward, backward, key, list)

def common(entries: +List<F.Entry>, +forward: F.BSet, list: +List<Pairing>) -> +List<Pairing>:
  match entries:
    case Nil{}: list
    case Con{F.Entry{+key, tag}, rest}: common(rest, forward, pairing_of(F.find(forward, key), tag, key, list))

# p's rule keys on q and q's on p; forward = (p first, q after), backward =
# (q first, p after).
def paired_plan(+p: G.Piece, +q: G.Piece, +forward: U32, +backward: U32, plan: Plan) -> Plan:
  with_rule(q, with_rule(p, plan, Rule{move_code(U32.and(backward, 255)), move_code(U32.and(U32.shrn(forward, 8n), 255)),
    G.piece_mask(q)}), Rule{move_code(U32.and(forward, 255)), move_code(U32.and(U32.shrn(backward, 8n), 255)),
    G.piece_mask(p)})

def try_pairings(list: +List<Pairing>, +job: Job, +p: G.Piece, +q: G.Piece, best: Best) -> Best:
  match list:
    case Nil{}: best
    case Con{Pairing{forward, backward, rank}, rest}:
      Best{+plan, eval, evals, gains, plays, pool} = best
      try_pairings(rest, job, p, q,
        consider(job, paired_plan(p, q, forward, backward, plan), Best{plan, eval, evals, gains, plays, pool}))

def pair_with(+job: Job, +p: G.Piece, +q: G.Piece, +lane: U32, best: Best) -> Best:
  Job{goal, PlanKnobs{+mid, beam, budget, weight, kinds}, +root} = job
  try_pairings(common(F.entries(two_boards(in_lane(Pre.actions(q), q, lane), mid, root, q, p, lane, F.Tip{})),
    two_boards(in_lane(Pre.actions(p), p, lane), mid, root, p, q, lane, F.Tip{}), []), job, p, q, best)

# The lane of a pair: both pieces' current footprints, one column wider on
# each side.
def widen(+lane: U32) -> U32:
  U32.and(U32.or(lane, U32.or(U32.shln(lane, 1n), U32.shrn(lane, 1n))), 1023)

def pair_partners(partners: +List<G.Piece>, +job: Job, +piece: G.Piece, +plan: Plan, best: Best) -> Best:
  match partners:
    case Nil{}: best
    case Con{+q, rest}:
      pair_partners(rest, job, piece, plan,
        pair_with(job, piece, q, widen(U32.or(rule_foot(piece, rule_of(piece, plan)), rule_foot(q, rule_of(q, plan)))), best))

def later_only(others: +List<G.Piece>, +piece: G.Piece) -> +List<G.Piece>:
  match others:
    case Nil{}: []
    case Con{+q, rest}: keep_piece(U32.is_lt(G.piece_mask(piece), G.piece_mask(q)), q, later_only(rest, piece))

def pair_sweep(pieces: +List<G.Piece>, +job: Job, +best: Best) -> Best:
  match pieces:
    case Nil{}: best
    case Con{+piece, rest}:
      +plan = plan_of(best)
      pair_sweep(rest, job,
        pair_partners(later_only(overlaps(job_pieces(job), piece, plan, rule_foot(piece, rule_of(piece, plan))), piece), job,
          piece, plan, best))

def partner_loop(fuel: Nat, +job: Job, +best: Best) -> Best:
  match fuel:
    case 0n: best
    case 1n+more:
      +after = static_sweep(job_pieces(job), job, partner_sweep(job_pieces(job), job, pair_sweep(job_pieces(job), job, best)))
      go_on(Nat.is_lt(gains_of(best), gains_of(after)), after, b => partner_loop(more, job, b))

# Cooperative beam over one canonical order.
type Part is Data:
  Part{board: G.Board, cols: U32, plan: Plan, rank: Nat}

def canonical() -> +List<G.Piece>:
  [G.I{}, G.O{}, G.S{}, G.Z{}, G.T{}, G.L{}, G.J{}]

def rank_of(part: Part) -> Nat:
  Part{board, cols, plan, rank} = part
  rank

def place_part(later_than_head: Bool, +room: Nat, part: Part, head: Part, tail: +List<Part>,
  later: Unit -> +List<Part>) -> +List<Part>:
  match later_than_head:
    case True{}: Con{head, later(Unit{})}
    case False{}: Con{part, List.take(&2, Part, Con{head, tail}, room)}

def insert_part(width: Nat, +part: Part, list: +List<Part>) -> +List<Part>:
  match width list:
    case 0n _: []
    case 1n+room Nil{}: [part]
    case 1n+ +room Con{+head, +tail}:
      place_part(Nat.is_le(rank_of(head), rank_of(part)), room, part, head, tail, _ => insert_part(room, part, tail))

def grow_part(found: Maybe<&2, G.Board>, lane: Nat, +cols: U32, +foot: U32, plan: Plan, width: Nat,
  list: +List<Part>) -> +List<Part>:
  match found:
    case None{}: list
    case Some{+board}:
      insert_part(width, Part{board, U32.or(cols, foot),  plan,
        Nat.add(F.cost(F.profile(board)), Nat.mul(lane, U32.popcount(U32.and(cols, foot))))}, list)

def extend_moves(moves: +List<P.AtlasMove>, +knobs: PlanKnobs, +piece: G.Piece, +part: Part, +width: Nat,
  list: +List<Part>) -> +List<Part>:
  match moves:
    case Nil{}: list
    case Con{+move, rest}:
      PlanKnobs{mid, beam, budget, lane, kinds} = knobs
      Part{board, cols, plan, rank} = part
      extend_moves(rest, knobs, piece, part, width,
        grow_part(landed(mid, P.play_move(G.Turn{board, 0, piece}, move)), lane, cols, foot(piece, move),
          with_rule(piece, plan, static(move)), width, list))

def extend_all(parts: +List<Part>, +knobs: PlanKnobs, +piece: G.Piece, +width: Nat, list: +List<Part>) -> +List<Part>:
  match parts:
    case Nil{}: list
    case Con{part, rest}: extend_all(rest, knobs, piece, width, extend_moves(Pre.actions(piece), knobs, piece, part, width, list))

def beam_pieces(pieces: +List<G.Piece>, +knobs: PlanKnobs, +width: Nat, parts: +List<Part>) -> +List<Part>:
  match pieces:
    case Nil{}: parts
    case Con{+piece, rest}: beam_pieces(rest, knobs, width, extend_all(parts, knobs, piece, width, []))

def eval_of(best: Best) -> Eval:
  Best{plan, eval, evals, gains, plays, pool} = best
  eval

# The pool of the later search already holds the earlier one's.
def merged(+use_local: Bool, global: Best, local: Best) -> Best:
  Best{gplan, geval, gevals, ggains, gplays, gpool} = global
  Best{lplan, leval, levals, lgains, lplays, lpool} = local
  Best{Bool.pick(Plan, use_local, lplan, gplan), Bool.pick(Eval, use_local, leval, geval), levals,
    Nat.add(ggains, lgains), lplays, lpool}

# The better of two searches; the budget counters come from the later one.
def merge(+global: Best, +local: Best) -> Best:
  merged(improves(eval_of(local), eval_of(global)), global, local)

# Static descent and the partner pass from one seed plan, sharing the budget.
def local_search(+job: Job, +plan: Plan, global: Best) -> Best:
  Best{gplan, geval, evals, gains, plays, pool} = global
  partner_loop(16n, job, descend(16n, job, consider(job, plan, Best{plan, Bad{0}, evals, 0n, plays, pool})))

# Every final beam plan seeds its own local search (restarts).
def restarts(parts: +List<Part>, +job: Job, +global: Best) -> Best:
  match parts:
    case Nil{}: global
    case Con{Part{board, cols, plan, rank}, rest}: restarts(rest, job, merge(global, local_search(job, plan, global)))

# ---------------------------------------------------------------- roots

type Found is Data:
  Found{root: F.Pack, plan: Plan, eval: Eval, evals: Nat, plays: Nat}

def found_of(+root: G.Board, best: Best) -> Found:
  Best{plan, eval, evals, gains, plays, pool} = best
  Found{F.pack(root), plan, eval, evals, plays}

# Search a plan for one boundary board: beam, static descent, partner pass.
def beam_of(knobs: PlanKnobs) -> Nat:
  PlanKnobs{mid, beam, budget, lane, kinds} = knobs
  beam

def plan_root(+goal: Goal, +knobs: PlanKnobs, +root: G.Board) -> Found:
  +beam = beam_of(knobs)
  +job : Job = Job{goal, knobs, root}
  found_of(root, restarts(beam_pieces(in_kinds(canonical(), kinds_of(knobs)), knobs, beam, [Part{root, 0, blank(), 0n}]), job,
    none_yet()))

# The same search, keeping the `room` best alternatives (see Pool) for the
# plan-tree search. Search order and budget are those of plan_root.
type Alts is Data:
  Alts{alts: +List<Alt>, evals: Nat, plays: Nat}

def alts_of(best: Best) -> Alts:
  Best{plan, eval, evals, gains, plays, pool} = best
  Alts{pool_alts(pool), evals, plays}

def plan_alts(+goal: Goal, +knobs: PlanKnobs, +room: Nat, +target: Target, +root: G.Board) -> Alts:
  +beam = beam_of(knobs)
  +job : Job = Job{goal, knobs, root}
  alts_of(restarts(beam_pieces(in_kinds(canonical(), kinds_of(knobs)), knobs, beam, [Part{root, 0, blank(), 0n}]), job,
    none_with(Pool{room, target, []})))

# ---------------------------------------------------------------- text

def rot_text(rotation: G.Rotation) -> String:
  match rotation:
    case G.R0{}: "R0"
    case G.R90{}: "R90"
    case G.R180{}: "R180"
    case G.R270{}: "R270"

def move_text(move: P.AtlasMove) -> String:
  P.AtlasMove{rotation, column} = move
  rot_text(rotation) ++ "@" ++ Nat.show(column)

def mask_name(+mask: U32) -> String:
  Bool.pick(String, U32.is_eq(mask, 1), "O", Bool.pick(String, U32.is_eq(mask, 2), "I",
    Bool.pick(String, U32.is_eq(mask, 4), "S", Bool.pick(String, U32.is_eq(mask, 8), "Z",
      Bool.pick(String, U32.is_eq(mask, 16), "T", Bool.pick(String, U32.is_eq(mask, 32), "L", "J"))))))

def rule_body(is_static: Bool, absent: P.AtlasMove, present: P.AtlasMove, partner: U32) -> String:
  match is_static:
    case True{}: move_text(absent)
    case False{}: mask_name(partner) ++ "?" ++ move_text(present) ++ ":" ++ move_text(absent)

# Piece:move, or Piece:Partner?present:absent for a keyed rule.
def rule_text(name: String, rule: Rule) -> String:
  Rule{absent, present, +partner} = rule
  name ++ ":" ++ rule_body(U32.is_zero(partner), absent, present, partner)

def plan_text(plan: Plan) -> String:
  Plan{o, i, s, z, t, l, j} = plan
  String.join([rule_text("O", o), rule_text("I", i), rule_text("S", s), rule_text("Z", z), rule_text("T", t),
    rule_text("L", l), rule_text("J", j)], ",")

# ---------------------------------------------------------------- plan codes

# A rule in sixteen bits: absent move code (bits 0..5), present move code
# (bits 6..11), partner index (bits 12..14: 0 none, k for piece mask 2^(k-1)).
# A plan is seven rule words (O I S Z T L J) and three zeros, packed as a
# board so it fits a checkpoint row.
def partner_index(+mask: U32) -> U32:
  Bool.pick(U32, U32.is_zero(mask), 0, (U32.from_nat(U32.popcount((mask - 1 : U32))) + 1 : U32))

def rule_word(rule: Rule) -> U32:
  Rule{absent, present, partner} = rule
  U32.or(code_of(absent), U32.or(U32.shln(code_of(present), 6n), U32.shln(partner_index(partner), 12n)))

def encode_plan(plan: Plan) -> F.Pack:
  Plan{o, i, s, z, t, l, j} = plan
  F.pack(G.Board{rule_word(o), rule_word(i), rule_word(s), rule_word(z), rule_word(t), rule_word(l), rule_word(j), 0, 0, 0})

def word_rule(+word: U32) -> Rule:
  +index = U32.and(U32.shrn(word, 12n), 7)
  Rule{move_code(U32.and(word, 63)), move_code(U32.and(U32.shrn(word, 6n), 63)),
    Bool.pick(U32, U32.is_zero(index), 0, U32.shln(1, U32.to_nat((index - 1 : U32))))}

def decode_board(board: G.Board) -> Plan:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  Plan{word_rule(a), word_rule(b), word_rule(c), word_rule(d), word_rule(e), word_rule(f), word_rule(g)}

def decode_plan(code: F.Pack) -> Plan:
  decode_board(F.unpack(code))

# ---------------------------------------------------------------- grow-plan

type PlanGrow is Data:
  PlanGrow{grow: R.Grow, knobs: PlanKnobs}

# Per root: the grow result, D (0 for a fallback) and whether the decoded
# plan replays to the same score (always True for a fallback).
type Member is Data:
  Member{rooted: R.Rooted, d: Nat, same: Bool}

def score_is(e: Eval, +f1: Nat, +d1: Nat, +w1: Nat, +u1: Nat) -> Bool:
  match e:
    case Good{Score{v2, f2, d2, w2, u2}, t, h, ends, p}:
      Bool.and(Nat.is_eq(v2, 0n), Bool.and(Nat.is_eq(f1, f2), Bool.and(Nat.is_eq(d1, d2), Bool.and(Nat.is_eq(w1, w2), Nat.is_eq(u1, u2)))))
    case Bad{p}: False{}

def planned_goal(grow: R.Grow, family: F.BSet) -> Goal:
  R.Grow{knobs, cap, lcf} = grow
  Into{knobs, family}

def mid_of(knobs: PlanKnobs) -> Nat:
  PlanKnobs{mid, beam, budget, lane, kinds} = knobs
  mid

def member_if(ok: Bool, ends: +List<F.Pack>, +fresh: Nat, +d: Nat, +worst: Nat, +sum: Nat, plan: Plan, +grow: R.Grow,
  +knobs: PlanKnobs, +family: F.BSet, +key: F.Pack, +plays: Nat) -> Member:
  match ok:
    case False{}: Member{R.grow_one(grow, family, key), 0n, True{}}
    case True{}:
      +code = encode_plan(plan)
      Member{R.Planned{key, ends, fresh, code, plays}, d,
        score_is(evaluate(planned_goal(grow, family), decode_plan(code), mid_of(knobs), kinds_of(knobs), F.unpack(key)), fresh, d,
          worst, sum)}

# A valid plan makes the member Planned; otherwise grow's AND-OR step runs.
def member_of(eval: Eval, plan: Plan, +grow: R.Grow, +knobs: PlanKnobs, +family: F.BSet, +key: F.Pack, +plays: Nat) -> Member:
  match eval:
    case Bad{p}: Member{R.grow_one(grow, family, key), 0n, True{}}
    case Good{Score{viol, fresh, d, worst, sum}, top, holes, ends, p}:
      member_if(Nat.is_eq(viol, 0n), ends, fresh, d, worst, sum, plan, grow, knobs, family, key, plays)

def found_member(found: Found, +grow: R.Grow, +knobs: PlanKnobs, +family: F.BSet, +key: F.Pack) -> Member:
  Found{root, plan, eval, evals, plays} = found
  member_of(eval, plan, grow, knobs, family, key, plays)

def plan_member(+pg: PlanGrow, +family: F.BSet, +key: F.Pack) -> Member:
  PlanGrow{+grow, +knobs} = pg
  found_member(plan_root(planned_goal(grow, family), knobs, F.unpack(key)), grow, knobs, family, key)

# The roots of a batch run as parallel calls against one family.
def plan_members(+pg: PlanGrow, +family: F.BSet, keys: +List<F.Pack>) -> +List<Member>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = plan_member(pg, family, key) plan_members(pg, family, rest)
      Con{x, xs}

# Plan counters of a grow-plan slice: plan wins, fallbacks (with their
# AND-OR outcome), decoded plans that replayed to another score, and the D
# histogram of plan wins (1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65+).
type PlanStats is Data:
  PlanStats{planned: Nat, fallback: Nat, fell_dead: Nat, mismatch: Nat, h1: Nat, h2: Nat, h4: Nat, h8: Nat, h16: Nat,
    h32: Nat, h64: Nat, hmore: Nat}

def zero_stats() -> PlanStats:
  PlanStats{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n}

def bit(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

def in_range(+d: Nat, lo: Nat, hi: Nat) -> Nat:
  bit(Bool.and(Nat.is_le(lo, d), Nat.is_le(d, hi)))

def is_dead_root(rooted: R.Rooted) -> Bool:
  match rooted:
    case R.Dead{key, plays}: True{}
    case _: False{}

def stat_member(+rooted_dead: Bool, +d: Nat, +same: Bool, stats: PlanStats) -> PlanStats:
  PlanStats{planned, fallback, fell_dead, mismatch, h1, h2, h4, h8, h16, h32, h64, hmore} = stats
  +fell = Nat.is_eq(d, 0n)
  PlanStats{Nat.add(planned, bit(Bool.not(fell))), Nat.add(fallback, bit(fell)), Nat.add(fell_dead, bit(rooted_dead)),
    Nat.add(mismatch, bit(Bool.not(same))), Nat.add(h1, in_range(d, 1n, 1n)), Nat.add(h2, in_range(d, 2n, 2n)),
    Nat.add(h4, in_range(d, 3n, 4n)), Nat.add(h8, in_range(d, 5n, 8n)), Nat.add(h16, in_range(d, 9n, 16n)),
    Nat.add(h32, in_range(d, 17n, 32n)), Nat.add(h64, in_range(d, 33n, 64n)), Nat.add(hmore, bit(Nat.is_le(65n, d)))}

def stat_members(members: +List<Member>, stats: PlanStats) -> PlanStats:
  match members:
    case Nil{}: stats
    case Con{Member{rooted, d, same}, rest}: stat_members(rest, stat_member(is_dead_root(rooted), d, same, stats))

def rooted_of(members: +List<Member>) -> +List<R.Rooted>:
  match members:
    case Nil{}: []
    case Con{Member{rooted, d, same}, rest}: Con{rooted, rooted_of(rest)}

type PlanGrower is Data:
  PlanGrower{grower: R.Grower, stats: PlanStats}

def lcf_of(pg: PlanGrow) -> Bool:
  PlanGrow{R.Grow{knobs, cap, lcf}, plan} = pg
  lcf

def plan_batch(+pg: PlanGrow, g: R.Grower, taken: R.Taken, stats: PlanStats) -> PlanGrower:
  R.Grower{set, book, queue, counts, hist, window} = g
  R.Taken{+keys, rest} = taken
  +family = set
  +members = plan_members(pg, family, keys)
  PlanGrower{R.absorb_all(rooted_of(members), lcf_of(pg),
    R.Grower{family, book, rest, R.counts_popped(counts, R.count(keys)), hist, window}), stat_members(members, stats)}

# Process up to `width` queued members in parallel and fold in the results.
def plan_grow_step(+pg: PlanGrow, +width: Nat, pgr: PlanGrower) -> PlanGrower:
  PlanGrower{g, stats} = pgr
  R.Grower{set, book, queue, counts, hist, window} = g
  plan_batch(pg, R.Grower{set, book, [], counts, hist, window}, R.pop_n(width, queue, []), stats)
