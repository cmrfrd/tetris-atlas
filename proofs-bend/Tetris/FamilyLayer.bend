# Build the next layer of the chain of one-bag handoffs (Tetris/Chain.bend).
#
#   layer k (roots) ──one bag, every order──> earlier boards ∪ NEW ∪ mirrors
#
# Input: the boards of the current layer (the roots), the boards of every
# earlier layer (one per mirror pair) and search knobs. For each root the
# builder finds a winning one-bag strategy and keeps the number of NEW end
# boards small across the whole layer, where
#
#   - a board and its left-right mirror count as one board; the layer stores
#     the smaller of the two in column order (column 0 first, then 1, ...);
#   - an end board in an earlier layer, or whose mirror is, is a FOLD: free;
#   - an end board shared by several roots is counted once (a MERGE);
#   - every new end board must itself win its next bag in the search
#     (Fresh acceptance under the same knobs). An end board that does not is
#     marked dead and the root is searched again, up to TRIES times; a root
#     left without an acceptable strategy is reported, never dropped.
#
# Greedy set cover in two passes:
#
#   1. Roots in file order, WIDTH at a time in parallel against the family F
#      as it stood at the start of the batch (earlier layers, the new boards
#      of earlier batches, all with mirrors). Per root, cheapest first:
#        a. strict: a strategy into F alone (Known acceptance). New: none.
#        b. guided: a bag plan (FamilyPlan, goal Into F: plans ending on F
#           first, then on few boards), the plan-guided AND-OR search and
#           FamilyGrow's delta-debugging minimiser of the boards outside F
#           (FamilyGuided.run). A root without a valid plan, or whose guided
#           search does not win, runs the same step unguided (plain).
#        c. the strategy itself is then walked by FamilyTable with Known
#           acceptance over F plus the chosen end boards (the plan's hint
#           first, then unguided); only if both walks miss (the budget is not
#           monotone in the accepted set) does a Fresh walk over the same set
#           take any board passing the knobs (loose).
#      The end boards outside F are checked one by one (step 1's "alive").
#   2. Merge: for each root whose new end boards include some used by no
#      other root (exclusive), a strict search into F minus those boards; a
#      win replaces the strategy, so the exclusive boards leave the layer
#      unless another root uses them. Earlier roots thus land on boards that
#      later roots introduced.
#
# The output is a strategy per root in FamilyTable's row format (R, E, L), so
# scripts/gen-strategy-table.py turns the won roots into a literal table
# whose landing test is ML.either_side over the layers; the new layer is the
# list of canonical new boards. Nothing here is trusted: a link is proven
# only when the checker re-decides the table with T.check.
#
# Cell count: a bag adds 28 cells and a cleared row removes 10, so a board
# with c cells lands only on boards with c + 28 (mod 10) cells; layer k can
# fold only onto layers k - 5, k - 10, ... (layer 5 onto layer 0, the empty
# board; layer 6 onto layer 1). A sub-bag game (F.Knobs kinds, n kinds)
# adds 4n cells a bag: with n = 5 every layer may fold onto every earlier
# one, with n = 2, 3, 4 or 6 again only every fifth.
#
# Mirror pairs are merged only when the piece set is mirror-closed
# (sym_kinds); for another sub-bag set each board stands for itself.
#
# This file is a producer. Every knob (height, holes, mid, beam, budget,
# cap, plan knobs, tries) is a search limit, never a rule of the game; a
# root without a strategy is UNKNOWN, and a short layer proves nothing.

import Base
import ./Game.bend as G
import ./Mirror.bend as M
import ./FamilySearch.bend as F
import ./FamilyGrow.bend as R
import ./FamilyPlan.bend as FP
import ./FamilyGuided.bend as FG
import ./FamilyTable.bend as FT

# ---------------------------------------------------------------- mirror pairs

def board_cmp(x: G.Board, y: G.Board) -> Cmp:
  G.Board{a0, a1, a2, a3, a4, a5, a6, a7, a8, a9} = x
  G.Board{b0, b1, b2, b3, b4, b5, b6, b7, b8, b9} = y
  F.then_cmp(U32.cmp(a0, b0), F.then_cmp(U32.cmp(a1, b1), F.then_cmp(U32.cmp(a2, b2), F.then_cmp(U32.cmp(a3, b3),
    F.then_cmp(U32.cmp(a4, b4), F.then_cmp(U32.cmp(a5, b5), F.then_cmp(U32.cmp(a6, b6), F.then_cmp(U32.cmp(a7, b7),
      F.then_cmp(U32.cmp(a8, b8), U32.cmp(a9, b9))))))))))

def canon_pick(c: Cmp, board: G.Board, mirror: G.Board) -> G.Board:
  match c:
    case GT{}: mirror
    case LT{}: board
    case EQ{}: board

# sym: whether a board and its mirror count as one. The mirror of a board
# is equivalent only when the piece set is mirror-closed (M.mask(kinds) =
# kinds: S with Z, L with J), as for the 7-bag. For any other sub-bag set
# (FamilySearch kinds) sym is False and every board stands for itself.
def sym_kinds(+kinds: U32) -> Bool:
  U32.is_eq(M.mask(kinds), kinds)

def mirror_on(sym: Bool, +board: G.Board) -> G.Board:
  match sym:
    case True{}: M.board(board)
    case False{}: board

# The representative of a mirror pair: the smaller board in column order.
def canon(+sym: Bool, +board: G.Board) -> G.Board:
  +mirror = mirror_on(sym, board)
  canon_pick(board_cmp(board, mirror), board, mirror)

def canon_key(+sym: Bool, key: F.Pack) -> F.Pack:
  F.pack(canon(sym, F.unpack(key)))

def mirror_key(+sym: Bool, key: F.Pack) -> F.Pack:
  F.pack(mirror_on(sym, F.unpack(key)))

# A board and its mirror image, with one tag.
def insert_both(+sym: Bool, set: F.BSet, +key: F.Pack, +tag: U32) -> F.BSet:
  F.insert(F.insert(set, key, tag), mirror_key(sym, key), tag)

def insert_all(+sym: Bool, keys: +List<F.Pack>, +tag: U32, set: F.BSet) -> F.BSet:
  match keys:
    case Nil{}: set
    case Con{+key, rest}: insert_all(sym, rest, tag, insert_both(sym, set, key, tag))

def is_live(+set: F.BSet, +key: F.Pack) -> Bool:
  F.live(F.find(set, key))

# The keys whose tag is not live (absent, dead or removed).
def outside(+set: F.BSet, keys: +List<F.Pack>) -> +List<F.Pack>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}: R.keep_absent(Bool.not(is_live(set, key)), key, outside(set, rest))

def add_canon(fresh: Bool, +key: F.Pack, acc: +List<F.Pack>) -> +List<F.Pack>:
  match fresh:
    case True{}: Con{key, acc}
    case False{}: acc

# The canonical keys of the end boards outside `earlier`, each once.
def canon_new(+sym: Bool, leaves: +List<F.Pack>, +earlier: F.BSet, +acc: +List<F.Pack>) -> +List<F.Pack>:
  match leaves:
    case Nil{}: acc
    case Con{+key, rest}:
      +c = canon_key(sym, key)
      canon_new(sym, rest, earlier, add_canon(Bool.and(Bool.not(is_live(earlier, key)), Bool.not(R.contains(acc, c))), c, acc))

# The canonical keys of the end boards inside `earlier`, each once.
def canon_old(+sym: Bool, leaves: +List<F.Pack>, +earlier: F.BSet, +acc: +List<F.Pack>) -> +List<F.Pack>:
  match leaves:
    case Nil{}: acc
    case Con{+key, rest}:
      +c = canon_key(sym, key)
      canon_old(sym, rest, earlier, add_canon(Bool.and(is_live(earlier, key), Bool.not(R.contains(acc, c))), c, acc))

# ---------------------------------------------------------------- knobs

# knobs: H, K (end boards), MID, BEAM, BUDGET of every search; cap:
# re-solves of the minimiser per root; plan: the bag-plan search; tries:
# searches per root (a retry follows an end board that failed its own bag).
type Layer is Data:
  LLayer{knobs: F.Knobs, cap: Nat, plan: FP.PlanKnobs, tries: Nat}

def knobs_of(lay: Layer) -> F.Knobs:
  LLayer{knobs, cap, plan, tries} = lay
  knobs

def cap_of(lay: Layer) -> Nat:
  LLayer{knobs, cap, plan, tries} = lay
  cap

def plan_of(lay: Layer) -> FP.PlanKnobs:
  LLayer{knobs, cap, plan, tries} = lay
  plan

def tries_of(lay: Layer) -> Nat:
  LLayer{knobs, cap, plan, tries} = lay
  tries

# Mirror pairs are merged only for a mirror-closed piece set.
def sym_of(lay: Layer) -> Bool:
  LLayer{knobs, cap, plan, tries} = lay
  sym_kinds(F.knob_kinds(knobs))

# ---------------------------------------------------------------- one root

# How the root's strategy was found (see the header).
type Way is Data:
  WStrict{}
  WGuided{}
  WPlain{}
  WLoose{}
  WNone{}
  WSkipped{}

# found: the strategy (FT.Solved) or the last failure; dead: end boards that
# failed their own bag; outs: how many of those checks ran out of budget
# (UNKNOWN, not lost); tries: searches used; merged: replaced in pass 2.
type Done is Data:
  LDone{key: F.Pack, found: FT.Found, dead: +List<F.Pack>, outs: Nat, tries: Nat, way: Way, merged: Bool}

def found_leaves(found: FT.Found) -> +List<F.Pack>:
  match found:
    case FT.Solved{lines, leaves, nodes, plays}: leaves
    case FT.Unsolved{nodes, plays, out}: []

def found_lines(found: FT.Found) -> Nat:
  match found:
    case FT.Solved{lines, leaves, nodes, plays}: List.length(&2, FT.Line, lines)
    case FT.Unsolved{nodes, plays, out}: 0n

# The minimised end set of step b and the hint that guided it.
type Loose is Data:
  LLoose{ran: FG.Ran, hint: Maybe<&2, F.Hint>}

def plain_ran(+lay: Layer, +fam: F.BSet, +key: F.Pack) -> Loose:
  LLoose{FG.run(knobs_of(lay), cap_of(lay), F.Fresh{}, F.Trial{}, fam, fam, key), None{}}

def ran_solved(ran: FG.Ran) -> Bool:
  FG.Ran{solved, uses, first, resolves, plays} = ran
  solved

def guided_or(ok: Bool, +ran: FG.Ran, +hint: F.Hint, +lay: Layer, +fam: F.BSet, +key: F.Pack) -> Loose:
  match ok:
    case True{}: LLoose{ran, Some{hint}}
    case False{}: plain_ran(lay, fam, key)

def hinted_ran(+lay: Layer, +fam: F.BSet, +key: F.Pack, +hint: F.Hint, +ends: +List<F.Pack>) -> Loose:
  +knobs = knobs_of(lay)
  +set = FG.with_targets(ends, knobs, fam, fam)
  +ran = FG.run(knobs, cap_of(lay), F.Guided{F.Fresh{}, hint}, F.Guided{F.Trial{}, hint}, set, fam, key)
  guided_or(ran_solved(ran), ran, hint, lay, fam, key)

def loose_of(found: FP.Found, +lay: Layer, +fam: F.BSet, +key: F.Pack) -> Loose:
  FP.Found{root, plan, eval, evals, plays} = found
  match eval:
    case FP.Bad{p}: plain_ran(lay, fam, key)
    case FP.Good{score, top, holes, ends, p}: hinted_ran(lay, fam, key, FG.hint_of(plan, FP.mid_of(plan_of(lay))), ends)

type Walked is Data:
  LWalked{found: FT.Found, way: Way}

def walk_or(won: Bool, +found: FT.Found, +way: Way, next: Unit -> Walked) -> Walked:
  match won:
    case True{}: LWalked{found, way}
    case False{}: next(Unit{})

def walk_fresh(+lay: Layer, +set: F.BSet, +board: G.Board) -> Walked:
  +found = FT.strategy(F.Env{knobs_of(lay), F.Fresh{}, set}, board)
  LWalked{found, Bool.pick(Way, FT.is_won(found), WLoose{}, WNone{})}

def walk_known(+lay: Layer, +set: F.BSet, +board: G.Board, +way: Way) -> Walked:
  +found = FT.strategy(F.Env{knobs_of(lay), F.Known{}, set}, board)
  walk_or(FT.is_won(found), found, way, _ => walk_fresh(lay, set, board))

def walk_hinted(+lay: Layer, +set: F.BSet, +board: G.Board, +hint: F.Hint, +way: Way) -> Walked:
  +found = FT.strategy(F.Env{knobs_of(lay), F.Guided{F.Known{}, hint}, set}, board)
  walk_or(FT.is_won(found), found, way, _ => walk_known(lay, set, board, way))

def walk_with(hint: Maybe<&2, F.Hint>, +lay: Layer, +set: F.BSet, +board: G.Board) -> Walked:
  match hint:
    case Some{h}: walk_hinted(lay, set, board, h, WGuided{})
    case None{}: walk_known(lay, set, board, WPlain{})

def live_uses(uses: +List<F.Pack>, set: F.BSet) -> F.BSet:
  match uses:
    case Nil{}: set
    case Con{+key, rest}: live_uses(rest, F.insert(set, key, 2))

def walk_loose(loose: Loose, +lay: Layer, +fam: F.BSet, +board: G.Board) -> Walked:
  LLoose{FG.Ran{solved, uses, first, resolves, plays}, hint} = loose
  match solved:
    case False{}: LWalked{FT.Unsolved{0, U32.from_nat(plays), True{}}, WNone{}}
    case True{}: walk_with(hint, lay, live_uses(uses, fam), board)

def attempt(+lay: Layer, +fam: F.BSet, +key: F.Pack) -> Walked:
  +board = F.unpack(key)
  +strict = FT.strategy(F.Env{knobs_of(lay), F.Known{}, fam}, board)
  walk_or(FT.is_won(strict), strict, WStrict{},
    _ => walk_loose(loose_of(FP.plan_root(FP.Into{knobs_of(lay), fam}, plan_of(lay), board), lay, fam, key), lay, fam, board))

# ---------------------------------------------------------------- alive

# An end board is alive when it wins its own next bag in the search (Fresh:
# any board passing H and K that is not dead).
def alive(+lay: Layer, +fam: F.BSet, +key: F.Pack) -> F.Outcome:
  F.solve(F.Env{knobs_of(lay), F.Fresh{}, fam}, F.unpack(key))

# outs: dead checks that ran out of budget rather than finishing.
type Checked is Data:
  LChecked{good: +List<F.Pack>, bad: +List<F.Pack>, outs: Nat}

def sort_end(outcome: F.Outcome, +key: F.Pack, acc: Checked) -> Checked:
  match outcome acc:
    case F.Won{leaves, nodes, plays, lost} LChecked{good, bad, outs}: LChecked{Con{key, good}, bad, outs}
    case F.Unknown{nodes, plays, lost, out} LChecked{good, bad, outs}: LChecked{good, Con{key, bad}, Nat.add(outs, R.b1(out))}

def check_ends(keys: +List<F.Pack>, +lay: Layer, +fam: F.BSet, acc: Checked) -> Checked:
  match keys:
    case Nil{}: acc
    case Con{+key, rest}: check_ends(rest, lay, fam, sort_end(alive(lay, fam, key), key, acc))

# ---------------------------------------------------------------- tries

# A search whose new end boards all win their own bag is final; otherwise
# `again` searches once more with the family the root has learned.
def settle_bad(bad: +List<F.Pack>, good: +List<F.Pack>, +sym: Bool, +found: FT.Found, +way: Way, +fam: F.BSet, +key: F.Pack,
  dead: +List<F.Pack>, +outs: Nat, +used: Nat, again: F.BSet -> +List<F.Pack> -> Nat -> Done) -> Done:
  match bad:
    case Nil{}: LDone{key, found, dead, outs, used, way, False{}}
    case Con{+b, +bs}:
      again(insert_all(sym, Con{b, bs}, 3, insert_all(sym, good, 2, fam)), List.append(&2, F.Pack, Con{b, bs}, dead), outs)

def settle_checked(checked: Checked, +sym: Bool, +found: FT.Found, +way: Way, +fam: F.BSet, +key: F.Pack,
  dead: +List<F.Pack>, +outs: Nat, +used: Nat, again: F.BSet -> +List<F.Pack> -> Nat -> Done) -> Done:
  LChecked{good, bad, more} = checked
  settle_bad(bad, good, sym, found, way, fam, key, dead, Nat.add(outs, more), used, again)

def settle_try(walked: Walked, +lay: Layer, +fam: F.BSet, +key: F.Pack, dead: +List<F.Pack>, +outs: Nat,
  +used: Nat, again: F.BSet -> +List<F.Pack> -> Nat -> Done) -> Done:
  LWalked{+found, +way} = walked
  settle_checked(check_ends(outside(fam, found_leaves(found)), lay, fam, LChecked{[], [], 0n}), sym_of(lay), found, way, fam, key,
    dead, outs, used, again)

# fam: the batch's family plus this root's checked end boards (alive: tag 2,
# dead: tag 3), so a retry avoids the dead ones and reuses the live ones.
def root_try(tries: Nat, +lay: Layer, +fam: F.BSet, +key: F.Pack, dead: +List<F.Pack>, +outs: Nat, +used: Nat) -> Done:
  match tries:
    case 0n: LDone{key, FT.Unsolved{0, 0, True{}}, dead, outs, used, WNone{}, False{}}
    case 1n+more:
      settle_try(attempt(lay, fam, key), lay, fam, key, dead, outs, 1n+used,
        f => d => o => root_try(more, lay, f, key, d, o, 1n+used))

def root_one(+lay: Layer, +fam: F.BSet, +key: F.Pack) -> Done:
  root_try(tries_of(lay), lay, fam, key, [], 0n, 0n)

# The roots of a batch run as parallel calls against one family.
def root_all(+lay: Layer, +fam: F.BSet, keys: +List<F.Pack>) -> +List<Done>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = root_one(lay, fam, key) root_all(lay, fam, rest)
      Con{x, xs}

# ---------------------------------------------------------------- pass 1

# fam: earlier boards and the new end boards chosen so far (tag 2) and dead
# boards (tag 3), all with mirrors; earlier: the earlier boards with mirrors;
# done: finished roots, latest first; queue: roots still to search.
type Builder is Data:
  LBuilder{fam: F.BSet, earlier: F.BSet, done: +List<Done>, queue: +List<F.Pack>}

def start(+sym: Bool, earlier: +List<F.Pack>, roots: +List<F.Pack>) -> Builder:
  +set = insert_all(sym, earlier, 2, F.Tip{})
  LBuilder{set, set, [], roots}

def build_idle(b: Builder) -> Bool:
  LBuilder{fam, earlier, done, queue} = b
  List.is_empty(&2, F.Pack, queue)

# A dead mark never overrides a live board: a board that won its bag in one
# root's check satisfies the requirement even if another root's check missed.
def mark_dead(+sym: Bool, +set: F.BSet, +key: F.Pack) -> F.BSet:
  Bool.pick(F.BSet, is_live(set, key), set, insert_both(sym, set, key, 3))

def dead_all(+sym: Bool, keys: +List<F.Pack>, set: F.BSet) -> F.BSet:
  match keys:
    case Nil{}: set
    case Con{+key, rest}: dead_all(sym, rest, mark_dead(sym, set, key))

def fold(+sym: Bool, +done: Done, fam: F.BSet) -> F.BSet:
  LDone{key, found, dead, outs, tries, way, merged} = done
  insert_all(sym, found_leaves(found), 2, dead_all(sym, dead, fam))

def fold_all(+sym: Bool, results: +List<Done>, b: Builder) -> Builder:
  match results:
    case Nil{}: b
    case Con{+done, rest}:
      LBuilder{fam, earlier, list, queue} = b
      fold_all(sym, rest, LBuilder{fold(sym, done, fam), earlier, Con{done, list}, queue})

def build_step(+lay: Layer, +width: Nat, b: Builder) -> Builder:
  LBuilder{+fam, earlier, done, +queue} = b
  fold_all(sym_of(lay), root_all(lay, fam, List.take(&2, F.Pack, queue, width)),
    LBuilder{fam, earlier, done, List.drop(&2, F.Pack, queue, width)})

def skipped(keys: +List<F.Pack>, acc: +List<Done>) -> +List<Done>:
  match keys:
    case Nil{}: acc
    case Con{key, rest}: skipped(rest, Con{LDone{key, FT.Unsolved{0, 0, True{}}, [], 0n, 0n, WSkipped{}, False{}}, acc})

# Out of time: the roots still queued are reported as skipped.
def build_stop(b: Builder) -> Builder:
  LBuilder{fam, earlier, done, queue} = b
  LBuilder{fam, earlier, skipped(queue, done), []}

# ---------------------------------------------------------------- pass 2

# counts: canonical new board -> number of roots whose strategy uses it.
def bump_one(+delta: Bool, +key: F.Pack, +counts: F.BSet) -> F.BSet:
  +old = F.find(counts, key)
  F.insert(counts, key, Bool.pick(U32, delta, (old + 1 : U32), (old - 1 : U32)))

def bump(keys: +List<F.Pack>, +delta: Bool, counts: F.BSet) -> F.BSet:
  match keys:
    case Nil{}: counts
    case Con{+key, rest}: bump(rest, delta, bump_one(delta, key, counts))

def mine(+sym: Bool, +done: Done, +earlier: F.BSet) -> +List<F.Pack>:
  LDone{key, found, dead, outs, tries, way, merged} = done
  canon_new(sym, found_leaves(found), earlier, [])

def count_all(+sym: Bool, list: +List<Done>, +earlier: F.BSet, counts: F.BSet) -> F.BSet:
  match list:
    case Nil{}: counts
    case Con{+done, rest}: count_all(sym, rest, earlier, bump(mine(sym, done, earlier), True{}, counts))

def exclusive(keys: +List<F.Pack>, +counts: F.BSet) -> +List<F.Pack>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}: R.keep_absent(U32.is_eq(F.find(counts, key), 1), key, exclusive(rest, counts))

# todo: roots still to try, in order; out: tried roots, latest first.
type Merger is Data:
  LMerger{fam: F.BSet, earlier: F.BSet, counts: F.BSet, todo: +List<Done>, out: +List<Done>, tried: Nat, merged: Nat}

def merge_start(+sym: Bool, b: Builder) -> Merger:
  LBuilder{fam, +earlier, +done, queue} = b
  +order = List.reverse(&2, Done, done)
  LMerger{fam, earlier, count_all(sym, order, earlier, F.Tip{}), order, [], 0n, 0n}

def merge_idle(m: Merger) -> Bool:
  LMerger{fam, earlier, counts, todo, out, tried, merged} = m
  List.is_empty(&2, Done, todo)

# A merge result: the root's Done and whether it changed.
type Merged is Data:
  LMerged{done: Done, tried: Bool, changed: Bool}

def merged_if(won: Bool, +found: FT.Found, +done: Done) -> Merged:
  match won done:
    case True{} LDone{key, old, dead, outs, tries, way, merged}: LMerged{LDone{key, found, dead, outs, tries, way, True{}}, True{}, True{}}
    case False{} LDone{key, old, dead, outs, tries, way, merged}: LMerged{LDone{key, old, dead, outs, tries, way, merged}, True{}, False{}}

def merge_try(excl: +List<F.Pack>, +lay: Layer, +fam: F.BSet, +done: Done) -> Merged:
  match excl:
    case Nil{}: LMerged{done, False{}, False{}}
    case Con{+k, +ks}:
      LDone{+key, found, dead, outs, tries, way, merged} = done
      +again = FT.strategy(F.Env{knobs_of(lay), F.Known{}, insert_all(sym_of(lay), Con{k, ks}, 4, fam)}, F.unpack(key))
      merged_if(FT.is_won(again), again, done)

def merge_one(+lay: Layer, +fam: F.BSet, +earlier: F.BSet, +counts: F.BSet, +done: Done) -> Merged:
  merge_try(exclusive(mine(sym_of(lay), done, earlier), counts), lay, fam, done)

def merge_all(+lay: Layer, +fam: F.BSet, +earlier: F.BSet, +counts: F.BSet, list: +List<Done>) -> +List<Merged>:
  match list:
    case Nil{}: []
    case Con{+done, rest}:
      x xs = merge_one(lay, fam, earlier, counts, done) merge_all(lay, fam, earlier, counts, rest)
      Con{x, xs}

# The tag of a canonical new board after a count change, on both sides.
def retag(+sym: Bool, keys: +List<F.Pack>, +counts: F.BSet, fam: F.BSet) -> F.BSet:
  match keys:
    case Nil{}: fam
    case Con{+key, rest}:
      retag(sym, rest, counts, insert_both(sym, fam, key, Bool.pick(U32, U32.is_zero(F.find(counts, key)), 4, 2)))

def b1(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

def absorb_merge(changed: Bool, +sym: Bool, +old: +List<F.Pack>, +new: +List<F.Pack>, +counts: F.BSet, +fam: F.BSet) ->
  F.BSet & F.BSet:
  match changed:
    case False{}: (counts, fam)
    case True{}:
      +next = bump(new, True{}, bump(old, False{}, counts))
      (next, retag(sym, new, next, retag(sym, old, next, fam)))

def merge_put(pair: F.BSet & F.BSet, +earlier: F.BSet, todo: +List<Done>, out: +List<Done>, +tried: Nat, +merged: Nat) -> Merger:
  (counts, fam) = pair
  LMerger{fam, earlier, counts, todo, out, tried, merged}

def merge_fold(+sym: Bool, results: +List<Merged>, +before: +List<Done>, m: Merger) -> Merger:
  match results before:
    case Nil{} _: m
    case Con{LMerged{+done, +tried, +changed}, rest} Nil{}: m
    case Con{LMerged{+done, +tried, +changed}, rest} Con{+prev, prevs}:
      LMerger{fam, +earlier, counts, todo, out, n, k} = m
      merge_fold(sym, rest, prevs, merge_put(absorb_merge(changed, sym, mine(sym, prev, earlier), mine(sym, done, earlier), counts,
        fam), earlier,
        todo, Con{done, out}, Nat.add(n, b1(tried)), Nat.add(k, b1(changed))))

def merge_step(+lay: Layer, +width: Nat, m: Merger) -> Merger:
  LMerger{+fam, +earlier, +counts, +todo, out, tried, merged} = m
  +batch = List.take(&2, Done, todo, width)
  merge_fold(sym_of(lay), merge_all(lay, fam, earlier, counts, batch), batch,
    LMerger{fam, earlier, counts, List.drop(&2, Done, todo, width), out, tried, merged})

# Out of time: the roots not yet tried keep their pass-1 strategies.
def merge_stop(m: Merger) -> Merger:
  LMerger{fam, earlier, counts, todo, out, tried, merged} = m
  LMerger{fam, earlier, counts, [], List.append(&2, Done, List.reverse(&2, Done, todo), out), tried, merged}

# ---------------------------------------------------------------- results

# The finished layer: roots in input order, the counts and earlier set.
def final_done(m: Merger) -> +List<Done>:
  LMerger{fam, earlier, counts, todo, out, tried, merged} = m
  List.reverse(&2, Done, out)

# The canonical new boards used by at least one root.
def used_keys(entries: +List<F.Entry>) -> +List<F.Pack>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, +tag}, rest}: R.keep_absent(Bool.not(U32.is_zero(tag)), key, used_keys(rest))

def shared_count(entries: +List<F.Entry>) -> Nat:
  match entries:
    case Nil{}: 0n
    case Con{F.Entry{key, +tag}, rest}: Nat.add(b1(U32.is_le(2, tag)), shared_count(rest))

def layer_keys(m: Merger) -> +List<F.Pack>:
  LMerger{fam, earlier, counts, todo, out, tried, merged} = m
  used_keys(F.entries(counts))

# Summary counters over the finished roots.
type Tally is Data:
  LTally{roots: Nat, won: Nat, none: Nat, skipped: Nat, strict: Nat, guided: Nat, plain: Nat, loose: Nat, retries: Nat,
    dead: Nat, outs: Nat, merged: Nat, folded_roots: Nat, lines: Nat, ends: Nat, olds: +List<F.Pack>}

def zero_tally() -> Tally:
  LTally{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, []}

def is_way(way: Way, +n: Nat) -> Nat:
  match way:
    case WStrict{}: b1(Nat.is_eq(n, 0n))
    case WGuided{}: b1(Nat.is_eq(n, 1n))
    case WPlain{}: b1(Nat.is_eq(n, 2n))
    case WLoose{}: b1(Nat.is_eq(n, 3n))
    case WNone{}: b1(Nat.is_eq(n, 4n))
    case WSkipped{}: b1(Nat.is_eq(n, 5n))

def union(keys: +List<F.Pack>, +acc: +List<F.Pack>) -> +List<F.Pack>:
  match keys:
    case Nil{}: acc
    case Con{+key, rest}: union(rest, add_canon(Bool.not(R.contains(acc, key)), key, acc))

def tally_one(+sym: Bool, +done: Done, +earlier: F.BSet, t: Tally) -> Tally:
  LDone{key, +found, dead, douts, +tries, +way, merged} = done
  LTally{roots, won, none, skip, strict, guided, plain, loose, retries, dd, oo, mm, fr, lines, ends, olds} = t
  +won1 = FT.is_won(found)
  +leaves = found_leaves(found)
  +new = canon_new(sym, leaves, earlier, [])
  LTally{1n+roots, Nat.add(won, b1(won1)), Nat.add(none, is_way(way, 4n)), Nat.add(skip, is_way(way, 5n)),
    Nat.add(strict, is_way(way, 0n)), Nat.add(guided, is_way(way, 1n)), Nat.add(plain, is_way(way, 2n)),
    Nat.add(loose, is_way(way, 3n)), Nat.add(retries, Nat.sub(tries, 1n)), Nat.add(dd, List.length(&2, F.Pack, dead)), Nat.add(oo, douts),
    Nat.add(mm, b1(merged)), Nat.add(fr, b1(Bool.and(won1, List.is_empty(&2, F.Pack, new)))),
    Nat.add(lines, found_lines(found)), Nat.add(ends, List.length(&2, F.Pack, leaves)),
    union(canon_old(sym, leaves, earlier, []), olds)}

def tally_all(+sym: Bool, list: +List<Done>, +earlier: F.BSet, t: Tally) -> Tally:
  match list:
    case Nil{}: t
    case Con{+done, rest}: tally_all(sym, rest, earlier, tally_one(sym, done, earlier, t))

def tally_text(t: Tally) -> String:
  LTally{roots, won, none, skip, strict, guided, plain, loose, retries, dead, outs, merged, fr, lines, ends, +olds} = t
  "roots=" ++ Nat.show(roots) ++ " won=" ++ Nat.show(won) ++ " no_strategy=" ++ Nat.show(none) ++ " skipped=" ++
    Nat.show(skip) ++ " strict=" ++ Nat.show(strict) ++ " guided=" ++ Nat.show(guided) ++ " plain=" ++ Nat.show(plain) ++
    " loose=" ++ Nat.show(loose) ++ " retries=" ++ Nat.show(retries) ++ " dead_ends=" ++ Nat.show(dead) ++ " dead_out_of_budget=" ++ Nat.show(outs) ++
    " merged_roots=" ++ Nat.show(merged) ++ " all_fold_roots=" ++ Nat.show(fr) ++ " folded_boards=" ++
    Nat.show(List.length(&2, F.Pack, olds)) ++ " lines=" ++ Nat.show(lines) ++ " end_boards_summed=" ++ Nat.show(ends)

def merger_text(+sym: Bool, m: Merger) -> String:
  LMerger{fam, +earlier, +counts, todo, +out, tried, merged} = m
  +entries = F.entries(counts)
  "new=" ++ Nat.show(List.length(&2, F.Pack, used_keys(entries))) ++ " shared=" ++ Nat.show(shared_count(entries)) ++
    " merge_tried=" ++ Nat.show(tried) ++ " merge_won=" ++ Nat.show(merged) ++ " " ++
    tally_text(tally_all(sym, List.reverse(&2, Done, out), earlier, zero_tally()))

def way_text(way: Way) -> String:
  match way:
    case WStrict{}: "strict"
    case WGuided{}: "guided"
    case WPlain{}: "plain"
    case WLoose{}: "loose"
    case WNone{}: "none"
    case WSkipped{}: "skipped"

# Per root: FamilyTable's rows for a won root (R ... won, E rows, L rows),
# else "R <board> no_strategy" or "R <board> skipped"; then a "W" row with
# the way, the searches used and the dead end boards found.
def done_text(+sym: Bool, +earlier: F.BSet, done: Done) -> +List<String>:
  LDone{+key, +found, +dead, outs, tries, +way, merged} = done
  +board = F.unpack(key)
  +head = Bool.pick(+List<String>, FT.is_won(found), FT.result_text(board, found),
    ["R " ++ FT.board_words(board) ++ " " ++ Bool.pick(String, Nat.is_eq(is_way(way, 5n), 1n), "skipped", "no_strategy") ++ "\n"])
  List.append(&2, String, head,
    ["W " ++ FT.board_words(board) ++ " way=" ++ way_text(way) ++ " searches=" ++ Nat.show(tries) ++ " dead=" ++
      Nat.show(List.length(&2, F.Pack, dead)) ++ " dead_out_of_budget=" ++ Nat.show(outs) ++ " new=" ++ Nat.show(List.length(&2, F.Pack, canon_new(sym, found_leaves(found), earlier, []))) ++
      " merged=" ++ Bool.pick(String, merged, "yes", "no") ++ "\n"])

def done_rows(+sym: Bool, list: +List<Done>, +earlier: F.BSet) -> +List<String>:
  match list:
    case Nil{}: []
    case Con{done, rest}: List.append(&2, String, done_text(sym, earlier, done), done_rows(sym, rest, earlier))

# The table rows of every root, in input order.
def rows_text(+sym: Bool, m: Merger) -> +List<String>:
  LMerger{fam, +earlier, counts, todo, out, tried, merged} = m
  done_rows(sym, List.reverse(&2, Done, out), earlier)

def builder_text(+sym: Bool, b: Builder) -> String:
  LBuilder{fam, +earlier, +done, queue} = b
  "pass=1 done=" ++ Nat.show(List.length(&2, Done, done)) ++ " queued=" ++ Nat.show(List.length(&2, F.Pack, queue)) ++ " " ++
    tally_text(tally_all(sym, List.reverse(&2, Done, done), earlier, zero_tally()))

def merging_text(m: Merger) -> String:
  LMerger{fam, earlier, counts, todo, out, tried, merged} = m
  "pass=2 todo=" ++ Nat.show(List.length(&2, Done, todo)) ++ " merge_tried=" ++ Nat.show(tried) ++ " merge_won=" ++
    Nat.show(merged)
