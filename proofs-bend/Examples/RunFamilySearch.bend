# Native entry for the closed-family producer (walk and prune).
#
#   walk   H K MID BEAM BUDGET STRICT WIDTH IN OUT SECONDS
#   prune  SEED H K MID BEAM BUDGET WIDTH IN OUT FAMILY SECONDS
#   sample SEED H K MID BEAM BUDGET WIDTH IN N RNG
#   shard  H K MID BEAM BUDGET WIDTH IN OUT R M
#   family H K MID BEAM BUDGET IN FAMILY
#   bench  H K MID BEAM BUDGET STRICT WIDTH IN COUNT
#   grow   H K MID BEAM BUDGET CAP ORDER WIDTH IN OUT FAMILY SECONDS
#   plan   MID BEAM BUDGET LANE WIDTH IN N RNG [H K]
#   grow-plan H K MID BEAM BUDGET CAP ORDER WIDTH IN OUT FAMILY SECONDS PBEAM PBUDGET LANE
#   probe  H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE WIDTH IN N RNG STYLE
#   grow-guided H K MID BEAM BUDGET CAP ORDER WIDTH IN OUT FAMILY SECONDS PMID PBEAM PBUDGET LANE
#   table  H K MID BEAM BUDGET WIDTH ROOTS LANDING OUT [PLANS PMID]
#   layer  H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE TRIES WIDTH ROOTS EARLIER OUTDIR SECONDS
#   plan-tree TH TK TB MID PBEAM PBUDGET LANE MS DS BUDGET WIDTH IN N RNG ROUNDS RN SECONDS OUTDIR
#
# H, K: acceptance height and holes for new boundary boards (walk).
# MID: highest board entered inside a bag (<= 15); "M/I" also limits the
# holes of every board entered before the last piece to I. BEAM: placements
# tried per piece before the last one (0 = all); "wB" widens iteratively at
# beam 1, 2, 4, ... up to B (F.solve), BUDGET applying to each stage.
# BUDGET: memo misses per root search. STRICT: budget of the Known-only first search (0 skips it).
# WIDTH: roots searched in parallel per batch. IN: a checkpoint, or "-" to
# start from the empty board. OUT: the checkpoint written at the end.
# FAMILY: the live boards written at a prune fixed point. SECONDS: slice
# wall limit, after which the run checkpoints and stops. SEED: the prune's
# first set, from a walk checkpoint: solved (its solved boards) or all (every
# board it lists); resume reads a prune checkpoint (tag 1 still to check this
# round, tag 2 passed with unsaved leaves, so checked again next round).
# Prune rounds are incremental: a board that passed is checked again only
# when a leaf board of its found strategy is removed.
# sample: N boards of the seed picked by selection sampling with seed RNG,
# each searched for a Known win into the whole seed set; prints won/tried by
# walk status. shard: one shard of a Jacobi prune round for process-level
# parallelism: every board of the walk checkpoint IN is in the family, which
# stays fixed; the boards at positions R modulo M are checked and the winners
# written to OUT as solved rows (scripts/run-family-prune-parallel.sh merges
# the shards and repeats to a fixed point). family: writes the boards of IN
# to FAMILY in prune's format, with the entry check of the empty board.
# bench: the walk's two searches on the first COUNT pending
# boards of IN against its fixed set; prints plays/s and roots/s.
#
# grow (Tetris/FamilyGrow.bend): each queued member is searched into the
# family first; else into the family plus new boards passing H and K, after
# which at most CAP re-solves minimise the new boards it adds. A board with
# no win is dead and requeues the members whose strategy used it. ORDER is
# fifo or cost (lowest search cost first). IN is a grow checkpoint or "-"
# (start: the empty board queued). An empty queue writes the solved members
# to FAMILY with the entry check and prints GROW_CLOSED.
#
# plan (Tetris/FamilyPlan.bend): a measurement. It first replays the
# fixed-lane opening plan from the empty board (OPENING_CHECK, expect D=2),
# then searches a bag plan for the empty board and the two opening end
# boards (PLAN_NAMED), then for N solved members of the grow checkpoint IN
# picked with seed RNG (PLAN_ROOT; IN "-" skips them). BEAM partial plans,
# LANE cost per shared column, BUDGET plan evaluations per root; with H K a
# plan must also end every order on a board of height <= H and holes <= K.
# Prints D,
# the worst end board's height and holes, and a histogram and median of D.
#
# grow-plan: grow, with a bag-plan search (PBEAM, PBUDGET, LANE as in plan)
# first for every queued member; its end boards must be live members or new
# boards passing H and K. No valid plan falls back to grow's AND-OR step
# (BEAM, BUDGET, CAP). The plan is kept with the member (tag-10 rows of the
# grow checkpoint). Prints grow's counters plus plan wins, fallbacks, the D
# histogram of plan wins and decoded-plan replay mismatches.
#
# probe (Tetris/FamilyGuided.bend): a measurement on N solved members of the
# grow checkpoint IN picked with seed RNG. STYLE guided: a bag plan (PMID
# PBEAM PBUDGET LANE as in plan, any end board) gives targets T (end boards
# passing H K) and the first move tried per piece; the AND-OR search
# (MID BEAM BUDGET) accepts T first, then any board passing H K, and CAP
# re-solves minimise the boards outside T. STYLE plain: no plan (grow's
# loose step and minimiser on an empty family). Prints per root (GUIDED_ROOT)
# |T|, plan D, end boards before and after minimising, how many are in T,
# and a histogram and median of the final count (GUIDED_HIST).
#
# grow-guided: grow, whose loose step is the guided step (plan goal: fewest
# rejected ends, then fewest ends outside the family; members and T are
# targets; a guided search that does not win falls back to grow's plain
# step). Shares grow.txt's format. Prints grow's counters plus guided steps,
# roots without a valid plan, fallbacks, and the end-board histogram, means
# of D, |T|, end boards and end boards in T over guided wins.
#
# table (Tetris/FamilyTable.bend): every board of ROOTS (walk checkpoint
# rows, tag ignored) is searched for one bag, WIDTH roots in parallel. With
# LANDING a file of the same format, the bag must end on one of its boards
# (Known acceptance; H K must bound them); with LANDING "-", on any board of
# height <= H and holes <= K (Fresh acceptance). OUT receives, per root, an
# "R" row (won, out_of_budget or finished_lost), and for a won root its
# strategy as "E" rows (state, piece, move, successor) and its end boards as
# "L" rows; scripts/gen-strategy-table.py turns them into a literal table.
# PLANS (optional) holds one plan row per root, in root order: a tag and
# the ten words of FP.encode_plan (gen-strategy-table.py plan-row writes one
# from a printed plan). The search then tries the plan's move first at every
# turn before the last piece (boards up to PMID), so a valid plan's own
# strategy is found at once.
#
# layer (Tetris/FamilyLayer.bend): builds the next layer of the chain from
# the boards of ROOTS (the current layer) given EARLIER (every board of the
# earlier layers, one per mirror pair; rows of ten columns or walk rows).
# Per root, a strategy into EARLIER plus the new boards chosen so far (all
# with mirrors); else a bag plan (PMID PBEAM PBUDGET LANE, goal: end on
# known boards first), the plan-guided AND-OR search and CAP re-solves of
# the minimiser; every new end board must win its own next bag (else it is
# marked dead and the root searched again, TRIES searches per root). A
# second pass re-solves roots without their exclusive new boards. WIDTH
# roots in parallel, both passes within SECONDS. Writes OUTDIR/layer.txt
# (one canonical board per mirror pair, ten columns, the smaller board in
# column order) and OUTDIR/table.txt (table's R/E/L rows per root, then a W
# row with how it was found), and prints a LAYER summary.
#
# plan-tree (Tetris/FamilyPlanTree.bend): lookahead over bag plans. The
# target class is height <= TH, holes <= TK, bumpiness <= TB. Roots: the
# empty board and N boards of IN (walk rows; "-" for none) in the target
# class, picked with seed RNG. Per board, the plan search (MID PBEAM PBUDGET
# LANE as in plan) keeps the best max(MS) plans with distinct end sets.
# For every M in MS (comma list) and D in DS (comma list) a root is SAFE
# when some plan among the first M has every end board in the target class
# (a leaf) or SAFE one bag shallower (D bags at most); BUDGET bounds the
# plan searches per root search, WIDTH roots run in parallel. Prints
# PT_ROOT per root, PT_PASS per (M, D) (SAFE, unsafe within the search,
# cut by budget, not run before SECONDS, tree sizes of the SAFE roots) and
# PT_UNION per M (the union of the SAFE roots' trees and whether its
# leaves are SAFE roots, plus the closed core: the largest set of SAFE
# roots whose leaves all lie in it). OUTDIR/trees-mM.txt holds the root
# verdicts (R rows) and the union's plan-tree nodes (N rows: board, plan,
# end boards). Then up to ROUNDS closure rounds at the last M and D take at
# most RN untried leaves of the SAFE roots' trees as new roots and print
# PT_CLOSURE.
#
# All of these are search knobs. Every printed verdict is a producer claim
# that Examples/RunFamilyReplay.bend must confirm from the game alone.

import Base
import ../Tetris/Game.bend as G
import ../Tetris/FamilySearch.bend as F
import ../Tetris/FamilyWalk.bend as W
import ../Tetris/FamilyGrow.bend as R
import ../Tetris/FamilyPlan.bend as FP
import ../Tetris/FamilyGuided.bend as FG
import ../Tetris/FamilyTable.bend as FT
import ../Tetris/FamilyLayer.bend as FL
import ../Tetris/FamilyPlanTree.bend as PT

type Cfg is Data:
  Cfg{knobs: F.Knobs, strict: U32, width: Nat, limit: Nat}

# ---------------------------------------------------------------- files

def written(result: File & Result<&1, &1, U32 & String, Unit>, next: File -> IO(File)) -> IO(File):
  (file, status) = result
  do IO<File>:
    Unit <- IO.pass(Unit, status)
    next(file)

def write_blocks(blocks: +List<String>, file: File) -> IO(File):
  match blocks:
    case Nil{}: IO.pure(File, file)
    case Con{block, rest}:
      do IO<File>:
        result : File & Result<&1, &1, U32 & String, Unit> <- File.write(file, block)
        written(result, f => write_blocks(rest, f))

def entry_lines(entries: +List<F.Entry>) -> +List<String>:
  match entries:
    case Nil{}: []
    case Con{entry, rest}: Con{W.entry_line(entry), entry_lines(rest)}

def family_lines(keys: +List<F.Pack>) -> +List<String>:
  match keys:
    case Nil{}: []
    case Con{key, rest}: Con{W.family_line(key), family_lines(rest)}

# Rows are rendered and written 256 at a time, so a large checkpoint never
# holds all of its text at once.
type Rows is Data:
  Entries{list: +List<F.Entry>}
  Keys{list: +List<F.Pack>}

def rows_empty(rows: Rows) -> Bool:
  match rows:
    case Entries{list}: List.is_empty(&2, F.Entry, list)
    case Keys{list}: List.is_empty(&2, F.Pack, list)

def rows_block(rows: Rows) -> String:
  match rows:
    case Entries{+list}: String.join(entry_lines(List.take(&2, F.Entry, list, 256n)), "")
    case Keys{+list}: String.join(family_lines(List.take(&2, F.Pack, list, 256n)), "")

def rows_rest(rows: Rows) -> Rows:
  match rows:
    case Entries{list}: Entries{List.drop(&2, F.Entry, list, 256n)}
    case Keys{list}: Keys{List.drop(&2, F.Pack, list, 256n)}

def write_rows_if(done: Bool, +rows: Rows, file: File, more: Rows -> File -> IO(File)) -> IO(File):
  match done:
    case True{}: IO.pure(File, file)
    case False{}:
      do IO<File>:
        result : File & Result<&1, &1, U32 & String, Unit> <- File.write(file, rows_block(rows))
        written(result, f => more(rows_rest(rows), f))

def write_rows(fuel: Nat, +rows: Rows, file: File) -> IO(File):
  match fuel:
    case 0n: IO.die(File, 2, "checkpoint too large")
    case 1n+more: write_rows_if(rows_empty(rows), rows, file, r => f => write_rows(more, r, f))

def save(path: String, header: String, +rows: Rows) -> IO(Unit):
  do IO<Unit>:
    file : File <- IO.try(File, File.open(path, "w"))
    file1 : File <- write_blocks([header ++ "\n"], file)
    file2 : File <- write_rows(Nat.mul(Nat.mul(1000n, 1000n), 1000n), rows, file1)
    File.close(file2)

def read_entry(parsed: Maybe<&2, F.Entry>, +line: String, entries: +List<F.Entry>) -> IO(+List<F.Entry>):
  match parsed:
    case Some{entry}: IO.pure(+List<F.Entry>, Con{entry, entries})
    case None{}: IO.die(+List<F.Entry>, 2, "unreadable checkpoint row: " ++ line)

def keep_if(skip: Bool, +line: String, entries: +List<F.Entry>) -> IO(+List<F.Entry>):
  match skip:
    case True{}: IO.pure(+List<F.Entry>, entries)
    case False{}: read_entry(W.parse_entry(line), line, entries)

def keep_line(+line: String, entries: +List<F.Entry>) -> IO(+List<F.Entry>):
  keep_if(Bool.or(String.is_empty(String.trim(line)), String.starts_with(line, "#")), line, entries)

def finish_or(eof: Bool, file: File, +line: String, entries: +List<F.Entry>,
  next: File -> +List<F.Entry> -> IO(+List<F.Entry>)) -> IO(+List<F.Entry>):
  match eof:
    case True{}:
      do IO<+List<F.Entry>>:
        Unit <- File.close(file)
        return entries
    case False{}:
      do IO<+List<F.Entry>>:
        kept : +List<F.Entry> <- keep_line(line, entries)
        next(file, kept)

def got_line(result: File & Result<&1, &1, U32 & String, String>, entries: +List<F.Entry>,
  next: File -> +List<F.Entry> -> IO(+List<F.Entry>)) -> IO(+List<F.Entry>):
  (file, contents) = result
  do IO<+List<F.Entry>>:
    +line : String <- IO.pass(String, contents)
    finish_or(String.is_empty(line), file, line, entries, next)

def read_lines(fuel: Nat, file: File, entries: +List<F.Entry>) -> IO(+List<F.Entry>):
  match fuel:
    case 0n: IO.die(+List<F.Entry>, 2, "checkpoint has too many rows")
    case 1n+more:
      do IO<+List<F.Entry>>:
        result : File & Result<&1, &1, U32 & String, String> <- File.read_line(file, 1024)
        got_line(result, entries, f => es => read_lines(more, f, es))

# Rows come back in file order, which the producer writes in tree pre-order.
def load(path: String) -> IO(+List<F.Entry>):
  do IO<+List<F.Entry>>:
    file : File <- IO.try(File, File.open(path, "r"))
    rows : +List<F.Entry> <- read_lines(Nat.mul(Nat.mul(1000n, 1000n), 64n), file, [])
    return List.reverse(&2, F.Entry, rows)

# ---------------------------------------------------------------- walk

def inner_text(inner: F.Limit) -> String:
  match inner:
    case F.Unlimited{}: ""
    case F.AtMost{most}: " inner_holes<=" ++ Nat.show(most)

def widen_text(widen: Bool) -> String:
  match widen:
    case True{}: " widen"
    case False{}: ""

# The piece set of a sub-bag game (FAMILY_KINDS); nothing for the 7-bag, so
# default output is unchanged.
def kinds_text(+kinds: U32) -> String:
  Bool.pick(String, U32.is_eq(kinds, 127), "", " kinds=" ++ U32.show(kinds))

def knob_text(knobs: F.Knobs) -> String:
  F.Knobs{height, holes, mid, beam, budget, inner, widen, kinds} = knobs
  "height<=" ++ Nat.show(height) ++ " holes<=" ++ Nat.show(holes) ++ " mid<=" ++ Nat.show(mid) ++
    " beam=" ++ Nat.show(beam) ++ " budget=" ++ U32.show(budget) ++ inner_text(inner) ++ widen_text(widen) ++ kinds_text(kinds)

def stats_text(stats: W.Stats) -> String:
  W.Stats{roots, solved, strict, unsolved, pending, known, plays, nodes} = stats
  "roots=" ++ Nat.show(roots) ++ " solved=" ++ Nat.show(solved) ++ " solved_known_leaves=" ++ Nat.show(strict) ++
    " unsolved=" ++ Nat.show(unsolved) ++ " pending=" ++ Nat.show(pending) ++ " known=" ++ Nat.show(known) ++
    " plays=" ++ Nat.show(plays) ++ " nodes=" ++ Nat.show(nodes)

def walker_text(walker: W.Walker) -> String:
  W.Walker{set, queue, stats} = walker
  stats_text(stats)

def walk_save(path: String, +cfg: Cfg, +verdict: String, walker: W.Walker) -> IO(Unit):
  Cfg{knobs, strict, width, limit} = cfg
  W.Walker{+set, queue, +stats} = walker
  do IO<Unit>:
    save(path, "# family-walk " ++ knob_text(knobs) ++ " strict=" ++ U32.show(strict) ++ " " ++ verdict ++ " " ++
      stats_text(stats), Entries{F.entries(set)})
    IO.print(verdict ++ " " ++ stats_text(stats))

def progress(due: Bool, +text: String) -> IO(Unit):
  match due:
    case True{}: IO.print_err("progress " ++ text)
    case False{}: IO.pure(Unit, Unit{})

def walk_continue(+cfg: Cfg, walker: W.Walker, +start: Nat, +last: Nat, +now: Nat,
  again: W.Walker -> Nat -> IO(W.Walker & String)) -> IO(W.Walker & String):
  Cfg{knobs, strict, width, limit} = cfg
  +next = W.walk_step(knobs, strict, width, walker)
  +due = Nat.is_le(10000n, Nat.sub(now, last))
  do IO<W.Walker & String>:
    progress(due, walker_text(next) ++ " ms=" ++ Nat.show(Nat.sub(now, start)))
    again(next, Bool.pick(Nat, due, now, last))

def walk_choose(idle: Bool, late: Bool, walker: W.Walker, go: W.Walker -> IO(W.Walker & String)) -> IO(W.Walker & String):
  match idle late:
    case True{} _: IO.pure(W.Walker & String, (walker, "WALK_CLOSED"))
    case False{} True{}: IO.pure(W.Walker & String, (walker, "WALK_PAUSED"))
    case False{} False{}: go(walker)

def walk_loop(fuel: Nat, +cfg: Cfg, +walker: W.Walker, +start: Nat, +last: Nat) -> IO(W.Walker & String):
  match fuel:
    case 0n: IO.pure(W.Walker & String, (walker, "WALK_PAUSED"))
    case 1n+ +more:
      Cfg{knobs, strict, width, +limit} = cfg
      do IO<W.Walker & String>:
        +now : Nat <- IO.now()
        result : W.Walker & String <- walk_choose(W.walk_idle(walker), Nat.is_le(limit, Nat.sub(now, start)), walker,
          w => walk_continue(cfg, w, start, last, now, w2 => l => walk_loop(more, cfg, w2, start, l)))
        return result

def walk_done(path: String, +cfg: Cfg, result: W.Walker & String) -> IO(Unit):
  (walker, +verdict) = result
  walk_save(path, cfg, verdict, walker)

def restored(entries: +List<F.Entry>, walker: W.Walker) -> W.Walker:
  match entries:
    case Nil{}: walker
    case Con{entry, rest}: restored(rest, W.restore(walker, entry))

def walk_from_if(fresh: Bool, input: String) -> IO(W.Walker):
  match fresh:
    case True{}: IO.pure(W.Walker, W.start())
    case False{}:
      do IO<W.Walker>:
        entries : +List<F.Entry> <- load(input)
        return restored(entries, W.empty_walker())

def walk_from(+input: String) -> IO(W.Walker):
  walk_from_if(String.eq(input, "-"), input)

def walk(+cfg: Cfg, input: String, output: String) -> IO(Unit):
  Cfg{+knobs, +strict, +width, +limit} = cfg
  do IO<Unit>:
    +walker : W.Walker <- walk_from(input)
    IO.print_err("Bend family walk " ++ knob_text(knobs) ++ " strict=" ++ U32.show(strict) ++ " width=" ++
      Nat.show(width) ++ " start " ++ walker_text(walker))
    +start : Nat <- IO.now()
    result : W.Walker & String <- walk_loop(Nat.mul(Nat.mul(1000n, 1000n), 1000n), Cfg{knobs, strict, width, limit},
      walker, start, start)
    walk_done(output, Cfg{knobs, strict, width, limit}, result)

# ---------------------------------------------------------------- prune

def pruner_text(pruner: W.Pruner) -> String:
  W.Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored} = pruner
  "round=" ++ Nat.show(round) ++ " live=" ++ Nat.show(live) ++ " removed_this_round=" ++ Nat.show(removed) ++
    " todo=" ++ Nat.show(List.length(&2, F.Pack, todo)) ++ " checks=" ++ Nat.show(checks) ++ " plays=" ++ Nat.show(plays)

def round_text(pruner: W.Pruner) -> String:
  W.Pruner{set, todo, +held, gone, round, removed, live, plays, checks, +stored} = pruner
  pruner_text(W.Pruner{set, todo, held, gone, round, removed, live, plays, checks, stored}) ++
    " held=" ++ Nat.show(List.length(&2, W.Held, held)) ++ " held_leaves=" ++ Nat.show(stored)

def prune_save(path: String, knobs: F.Knobs, +pruner: W.Pruner) -> IO(Unit):
  save(path, "# family-prune " ++ knob_text(knobs) ++ " " ++ pruner_text(pruner), Entries{W.pruner_rows(pruner)})

def prune_continue(+cfg: Cfg, pruner: W.Pruner, +start: Nat, +last: Nat, +now: Nat,
  again: W.Pruner -> Nat -> IO(W.Pruner & String)) -> IO(W.Pruner & String):
  Cfg{knobs, strict, width, limit} = cfg
  +next = W.prune_step(knobs, width, pruner)
  +due = Nat.is_le(10000n, Nat.sub(now, last))
  do IO<W.Pruner & String>:
    progress(due, pruner_text(next) ++ " ms=" ++ Nat.show(Nat.sub(now, start)))
    again(next, Bool.pick(Nat, due, now, last))

# A round has ended: the held boards with a removed or unknown leaf form the
# next round. None left means every live board still wins: a fixed point.
def round_choose(phase: W.Phase, output: String, +cfg: Cfg, +pruner: W.Pruner,
  go: W.Pruner -> IO(W.Pruner & String)) -> IO(W.Pruner & String):
  match phase:
    case W.Running{}:
      Cfg{knobs, strict, width, limit} = cfg
      do IO<W.Pruner & String>:
        IO.print_err("round_start " ++ round_text(pruner))
        prune_save(output, knobs, pruner)
        go(pruner)
    case _: IO.pure(W.Pruner & String, (pruner, "PRUNE_FIXED_POINT"))

def prune_round(output: String, +cfg: Cfg, pruner: W.Pruner, go: W.Pruner -> IO(W.Pruner & String)) -> IO(W.Pruner & String):
  +next = W.next_round(pruner)
  round_choose(W.phase(next), output, cfg, next, go)

def prune_choose(phase: W.Phase, late: Bool, output: String, +cfg: Cfg, +pruner: W.Pruner,
  go: W.Pruner -> IO(W.Pruner & String)) -> IO(W.Pruner & String):
  match phase late:
    case W.Emptied{} _: IO.pure(W.Pruner & String, (pruner, "PRUNE_EMPTY"))
    case _ True{}: IO.pure(W.Pruner & String, (pruner, "PRUNE_PAUSED"))
    case W.RoundDone{} False{}:
      do IO<W.Pruner & String>:
        IO.print_err("round_end " ++ round_text(pruner))
        prune_round(output, cfg, pruner, go)
    case W.Running{} False{}: go(pruner)

def prune_loop(fuel: Nat, output: String, +cfg: Cfg, +pruner: W.Pruner, +start: Nat, +last: Nat) -> IO(W.Pruner & String):
  match fuel:
    case 0n: IO.pure(W.Pruner & String, (pruner, "PRUNE_PAUSED"))
    case 1n+ +more:
      Cfg{knobs, strict, width, +limit} = cfg
      +out = output
      do IO<W.Pruner & String>:
        +now : Nat <- IO.now()
        result : W.Pruner & String <- prune_choose(W.phase(pruner), Nat.is_le(limit, Nat.sub(now, start)), out, cfg, pruner,
          p => prune_continue(cfg, p, start, last, now, p2 => l => prune_loop(more, out, cfg, p2, start, l)))
        return result

def entry_text(outcome: F.Outcome) -> String:
  match outcome:
    case F.Won{leaves, nodes, plays, lost}: "entry=WON"
    case F.Unknown{nodes, plays, lost, out}: "entry=UNKNOWN"

def write_family(fixed: Bool, path: String, knobs: F.Knobs, +keys: +List<F.Pack>, entry: String) -> IO(Unit):
  match fixed:
    case False{}: IO.pure(Unit, Unit{})
    case True{}:
      save(path, "# family " ++ knob_text(knobs) ++ " size=" ++ Nat.show(List.length(&2, F.Pack, keys)) ++ " " ++ entry,
        Keys{keys})

def prune_done(output: String, family: String, +cfg: Cfg, result: W.Pruner & String) -> IO(Unit):
  Cfg{+knobs, strict, width, limit} = cfg
  (+pruner, +verdict) = result
  W.Pruner{+set, todo, held, gone, +round, removed, live, plays, checks, stored} = pruner
  +keys = W.live_boards(set)
  +entry = entry_text(W.entry(knobs, set))
  do IO<Unit>:
    prune_save(output, knobs, pruner)
    write_family(String.eq(verdict, "PRUNE_FIXED_POINT"), family, knobs, keys, entry)
    IO.print(verdict ++ " live=" ++ Nat.show(List.length(&2, F.Pack, keys)) ++ " rounds=" ++ Nat.show(round) ++
      " checks=" ++ Nat.show(checks) ++ " " ++ entry ++ " " ++ knob_text(knobs))

def seed_name(seed: W.Seed) -> String:
  match seed:
    case W.Solved{}: "solved"
    case W.All{}: "all"
    case W.Resume{}: "resume"

# Known acceptance runs with the seed's own height and holes as knobs, so
# the knob predicate spares lookups without rejecting a member.
def prune(+seed: W.Seed, +cfg: Cfg, input: String, output: String, family: String) -> IO(Unit):
  Cfg{given, +strict, +width, +limit} = cfg
  +out = output
  do IO<Unit>:
    +entries : +List<F.Entry> <- load(input)
    +knobs : F.Knobs = W.bounded(seed, given, entries)
    +pruner : W.Pruner = W.prune_start(seed, entries)
    IO.print_err("Bend family prune seed=" ++ seed_name(seed) ++ " " ++ knob_text(knobs) ++ " width=" ++ Nat.show(width) ++
      " start " ++ round_text(pruner))
    +start : Nat <- IO.now()
    result : W.Pruner & String <- prune_loop(Nat.mul(Nat.mul(1000n, 1000n), 1000n), out, Cfg{knobs, strict, width, limit},
      pruner, start, start)
    prune_done(out, family, Cfg{knobs, strict, width, limit}, result)

# ---------------------------------------------------------------- shard, family

def sweep_counts(+survived: Nat, +checked: Nat, +plays: Nat) -> String:
  "checked=" ++ Nat.show(checked) ++ " survived=" ++ Nat.show(survived) ++ " plays=" ++ Nat.show(plays)

def sweep_text(sweep: W.Sweep) -> W.Sweep & String:
  W.Sweep{won, +survived, +checked, +plays} = sweep
  (W.Sweep{won, survived, checked, plays}, sweep_counts(survived, checked, plays))

def shard_tick(pair: W.Sweep & String, +start: Nat, +last: Nat, +now: Nat,
  again: W.Sweep -> Nat -> IO(W.Sweep)) -> IO(W.Sweep):
  (sweep, text) = pair
  +due = Nat.is_le(10000n, Nat.sub(now, last))
  do IO<W.Sweep>:
    progress(due, text ++ " ms=" ++ Nat.show(Nat.sub(now, start)))
    again(sweep, Bool.pick(Nat, due, now, last))

# Checks the shard's boards WIDTH at a time against the fixed family.
def shard_loop(fuel: Nat, +knobs: F.Knobs, +family: F.BSet, +width: Nat, +start: Nat, +last: Nat,
  keys: +List<F.Pack>, sweep: W.Sweep) -> IO(W.Sweep):
  match fuel keys:
    case 0n _: IO.pure(W.Sweep, sweep)
    case _ Nil{}: IO.pure(W.Sweep, sweep)
    case 1n+more Con{+head, +tail}:
      +next = W.sweep_batch(knobs, family, List.take(&2, F.Pack, Con{head, tail}, width), sweep)
      do IO<W.Sweep>:
        +now : Nat <- IO.now()
        result : W.Sweep <- shard_tick(sweep_text(next), start, last, now,
          s => l => shard_loop(more, knobs, family, width, start, l, List.drop(&2, F.Pack, Con{head, tail}, width), s))
        return result

def shard_done(output: String, knobs: F.Knobs, +r: U32, +m: U32, +total: Nat, sweep: W.Sweep) -> IO(Unit):
  W.Sweep{won, +survived, +checked, +plays} = sweep
  +text = "r=" ++ U32.show(r) ++ " m=" ++ U32.show(m) ++ " in=" ++ Nat.show(total) ++ " " ++
    sweep_counts(survived, checked, plays)
  do IO<Unit>:
    save(output, "# family-shard " ++ knob_text(knobs) ++ " " ++ text, Entries{W.tagged(won, 2, [])})
    IO.print("SHARD_DONE " ++ text)

# One shard of a Jacobi prune round (see W.shard_of): every seed member of
# IN is in the family; members at positions R modulo M are checked; those
# that win are written to OUT as solved (tag 2) walk-checkpoint rows.
def shard(+cfg: Cfg, input: String, output: String, +r: U32, +m: U32) -> IO(Unit):
  Cfg{given, strict, +width, limit} = cfg
  do IO<Unit>:
    +entries : +List<F.Entry> <- load(input)
    +knobs : F.Knobs = W.bounded(W.All{}, given, entries)
    +family : F.BSet = W.seed_set(W.All{}, entries)
    +keys : +List<F.Pack> = W.shard_of(entries, W.All{}, 0, r, m)
    +total : Nat = List.length(&2, F.Pack, keys)
    IO.print_err("Bend family shard r=" ++ U32.show(r) ++ " m=" ++ U32.show(m) ++ " " ++ knob_text(knobs) ++
      " width=" ++ Nat.show(width) ++ " keys=" ++ Nat.show(total))
    +start : Nat <- IO.now()
    result : W.Sweep <- shard_loop(Nat.mul(Nat.mul(1000n, 1000n), 1000n), knobs, family, width, start, start, keys,
      W.Sweep{[], 0n, 0n, 0n})
    shard_done(output, knobs, r, m, total, result)

# A prune fixed point given as a walk checkpoint IN (every member checked
# against IN by the shard rounds): writes FAMILY as prune does, with the entry
# check of the empty board against IN.
def family_of(+cfg: Cfg, input: String, family: String) -> IO(Unit):
  Cfg{given, strict, width, limit} = cfg
  do IO<Unit>:
    +entries : +List<F.Entry> <- load(input)
    +knobs : F.Knobs = W.bounded(W.All{}, given, entries)
    +set : F.BSet = W.seed_set(W.All{}, entries)
    +keys : +List<F.Pack> = W.live_boards(set)
    +entry : String = entry_text(W.entry(knobs, set))
    write_family(True{}, family, knobs, keys, entry)
    IO.print("FAMILY live=" ++ Nat.show(List.length(&2, F.Pack, keys)) ++ " " ++ entry ++ " " ++ knob_text(knobs))

# ---------------------------------------------------------------- sample, bench

def tally_text(tally: W.Tally) -> String:
  W.Tally{+n1, +w1, +n2, +w2, +n3, +w3, strict, leaves, plays, nodes, +out} = tally
  +lost = (((n1 + (n2 + n3 : U32) : U32) - (w1 + (w2 + w3 : U32) : U32) : U32) - out : U32)
  "pending=" ++ U32.show(w1) ++ "/" ++ U32.show(n1) ++ " solved=" ++ U32.show(w2) ++ "/" ++ U32.show(n2) ++
    " unsolved=" ++ U32.show(w3) ++ "/" ++ U32.show(n3) ++ " won_known_leaves=" ++ U32.show(strict) ++
    " leaves=" ++ Nat.show(leaves) ++ " plays=" ++ Nat.show(plays) ++ " nodes=" ++ Nat.show(nodes) ++
    " out_of_budget=" ++ U32.show(out) ++ " finished_lost=" ++ U32.show(lost)

def zero_tally() -> W.Tally:
  W.Tally{0, 0, 0, 0, 0, 0, 0, 0n, 0n, 0n, 0}

def rate(+count: Nat, +ms: Nat) -> String:
  Nat.show(Nat.div(Nat.mul(count, 1000n), Nat.max(ms, 1n)))

def timed(+label: String, +start: Nat, tally: W.Tally) -> IO(Unit):
  W.Tally{+n1, w1, +n2, w2, +n3, w3, strict, leaves, +plays, nodes, out} = tally
  +roots = U32.to_nat((n1 + (n2 + n3 : U32) : U32))
  do IO<Unit>:
    IO.print(label ++ " " ++ tally_text(W.Tally{n1, w1, n2, w2, n3, w3, strict, leaves, plays, nodes, out}))
    +now : Nat <- IO.now()
    +ms : Nat = Nat.sub(now, start)
    IO.print(label ++ "_TIME roots=" ++ Nat.show(roots) ++ " ms=" ++ Nat.show(ms) ++ " plays_per_s=" ++ rate(plays, ms) ++
      " roots_per_s_x1000=" ++ rate(Nat.mul(roots, 1000n), ms))

# Test a fixed-seed sample of the seed's boards for a Known win into the
# whole seed set: the survival rate of a first prune round, by walk status.
def sample(+seed: W.Seed, +cfg: Cfg, input: String, +need: U32, +rng: U32) -> IO(Unit):
  Cfg{given, strict, +width, limit} = cfg
  do IO<Unit>:
    +entries : +List<F.Entry> <- load(input)
    +knobs : F.Knobs = W.bounded(seed, given, entries)
    +family : F.BSet = W.seed_set(seed, entries)
    +picked : +List<F.Entry> = W.sample_of(W.keep_seeded(entries, seed), rng, need)
    IO.print_err("Bend family sample seed=" ++ seed_name(seed) ++ " " ++ knob_text(knobs) ++ " width=" ++ Nat.show(width) ++
      " rng=" ++ U32.show(rng) ++ " picked=" ++ Nat.show(List.length(&2, F.Entry, picked)))
    +start : Nat <- IO.now()
    timed("SAMPLE", start, W.run_fixed(List.length(&2, F.Entry, picked), knobs, True{}, 0, family, width, picked, zero_tally()))

# Throughput: the walk's search (Known with the strict budget, then Fresh) on
# the first COUNT pending boards of a checkpoint, against its fixed set.
def bench(+cfg: Cfg, input: String, +count: Nat) -> IO(Unit):
  Cfg{+knobs, +strict, +width, limit} = cfg
  do IO<Unit>:
    +entries : +List<F.Entry> <- load(input)
    +family : F.BSet = W.restored_set(entries)
    +roots : +List<F.Entry> = W.first_pending(entries, count)
    IO.print_err("Bend family bench " ++ knob_text(knobs) ++ " strict=" ++ U32.show(strict) ++ " width=" ++ Nat.show(width) ++
      " roots=" ++ Nat.show(List.length(&2, F.Entry, roots)))
    +start : Nat <- IO.now()
    timed("BENCH", start, W.run_fixed(List.length(&2, F.Entry, roots), knobs, False{}, strict, family, width, roots, zero_tally()))

# ---------------------------------------------------------------- grow

type GrowCfg is Data:
  GrowCfg{grow: R.Grow, width: Nat, limit: Nat}

def per(+num: Nat, +den: Nat, +scale: Nat) -> Nat:
  Nat.div(Nat.mul(num, scale), Nat.max(den, 1n))

def hist_text(hist: R.Hist, +solved: Nat) -> String:
  R.Hist{h1, h4, h16, h64, h256, hmore, +total} = hist
  " uses_hist=1:" ++ Nat.show(h1) ++ ",2-4:" ++ Nat.show(h4) ++ ",5-16:" ++ Nat.show(h16) ++ ",17-64:" ++ Nat.show(h64) ++
    ",65-256:" ++ Nat.show(h256) ++ ",257+:" ++ Nat.show(hmore) ++ " uses_total=" ++ Nat.show(total) ++
    " uses_mean_x100=" ++ Nat.show(per(total, solved, 100n))

def span_text(window: R.Span) -> String:
  R.Span{roots, fresh, early, late, full} = window
  " new_per_root_x1000_first1000=" ++ Nat.show(early) ++ " new_per_root_x1000_last1000=" ++ Nat.show(late) ++
    " windows=" ++ Nat.show(full) ++ " open_window_new/roots=" ++ Nat.show(fresh) ++ "/" ++ Nat.show(roots)

def grower_text(g: R.Grower, +ms: Nat) -> String:
  R.Grower{set, book, queue, counts, hist, window} = g
  R.Counts{roots, strict, +loose, dead, requeues, +members, +queued, added, +resolves, +plays, first, last, shrunk} = counts
  +solved = Nat.sub(members, queued)
  "members=" ++ Nat.show(members) ++ " solved=" ++ Nat.show(solved) ++ " queued=" ++ Nat.show(queued) ++
    " dead=" ++ Nat.show(dead) ++ " roots=" ++ Nat.show(roots) ++ " strict_wins=" ++ Nat.show(strict) ++
    " loose_wins=" ++ Nat.show(loose) ++ " requeues=" ++ Nat.show(requeues) ++ " added=" ++ Nat.show(added) ++
    hist_text(hist, solved) ++ span_text(window) ++
    " minimise_first_new=" ++ Nat.show(first) ++ " minimise_final_new=" ++ Nat.show(last) ++
    " minimise_shrunk=" ++ Nat.show(shrunk) ++ " resolves=" ++ Nat.show(resolves) ++
    " resolves_per_loose_x100=" ++ Nat.show(per(resolves, loose, 100n)) ++ " plays=" ++ Nat.show(plays) ++
    " plays_per_s=" ++ Nat.show(per(plays, ms, 1000n)) ++ " ms=" ++ Nat.show(ms)

def order_name(lcf: Bool) -> String:
  match lcf:
    case True{}: "cost"
    case False{}: "fifo"

def grow_head(grow: R.Grow) -> String:
  R.Grow{knobs, cap, lcf} = grow
  knob_text(knobs) ++ " cap=" ++ Nat.show(cap) ++ " order=" ++ order_name(lcf)

def grow_continue(+cfg: GrowCfg, g: R.Grower, +start: Nat, +last: Nat, +now: Nat,
  again: R.Grower -> Nat -> IO(R.Grower & String)) -> IO(R.Grower & String):
  GrowCfg{grow, width, limit} = cfg
  +next = R.grow_step(grow, width, g)
  +due = Nat.is_le(10000n, Nat.sub(now, last))
  do IO<R.Grower & String>:
    progress(due, grower_text(next, Nat.sub(now, start)))
    again(next, Bool.pick(Nat, due, now, last))

def grow_choose(idle: Bool, late: Bool, g: R.Grower, go: R.Grower -> IO(R.Grower & String)) -> IO(R.Grower & String):
  match idle late:
    case True{} _: IO.pure(R.Grower & String, (g, "GROW_CLOSED"))
    case False{} True{}: IO.pure(R.Grower & String, (g, "GROW_PAUSED"))
    case False{} False{}: go(g)

def grow_loop(fuel: Nat, +cfg: GrowCfg, +g: R.Grower, +start: Nat, +last: Nat) -> IO(R.Grower & String):
  match fuel:
    case 0n: IO.pure(R.Grower & String, (g, "GROW_PAUSED"))
    case 1n+ +more:
      GrowCfg{grow, width, +limit} = cfg
      do IO<R.Grower & String>:
        +now : Nat <- IO.now()
        result : R.Grower & String <- grow_choose(R.grow_idle(g), Nat.is_le(limit, Nat.sub(now, start)), g,
          w => grow_continue(cfg, w, start, last, now, w2 => l => grow_loop(more, cfg, w2, start, l)))
        return result

def grow_set(g: R.Grower) -> F.BSet:
  R.Grower{set, book, queue, counts, hist, window} = g
  set

def grow_done(output: String, family: String, +cfg: GrowCfg, +start: Nat, result: R.Grower & String) -> IO(Unit):
  GrowCfg{+grow, width, limit} = cfg
  R.Grow{+knobs, cap, lcf} = grow
  (+g, +verdict) = result
  +set = grow_set(g)
  do IO<Unit>:
    +now : Nat <- IO.now()
    +text : String = grower_text(g, Nat.sub(now, start))
    save(output, "# family-grow " ++ grow_head(grow) ++ " " ++ verdict ++ " " ++ text, Entries{R.grow_rows(g)})
    write_family(String.eq(verdict, "GROW_CLOSED"), family, knobs, W.live_boards(set), entry_text(W.entry(knobs, set)))
    IO.print(verdict ++ " " ++ text)

def grow_from_if(fresh: Bool, input: String, +lcf: Bool) -> IO(R.Grower):
  match fresh:
    case True{}: IO.pure(R.Grower, R.grow_start(lcf))
    case False{}:
      do IO<R.Grower>:
        entries : +List<F.Entry> <- load(input)
        return R.grow_restore(entries, lcf)

def grow(+cfg: GrowCfg, +input: String, output: String, family: String) -> IO(Unit):
  GrowCfg{+grow, +width, +limit} = cfg
  R.Grow{knobs, cap, +lcf} = grow
  do IO<Unit>:
    +g : R.Grower <- grow_from_if(String.eq(input, "-"), input, lcf)
    IO.print_err("Bend family grow " ++ grow_head(grow) ++ " width=" ++ Nat.show(width) ++ " start " ++ grower_text(g, 0n))
    +start : Nat <- IO.now()
    result : R.Grower & String <- grow_loop(Nat.mul(Nat.mul(1000n, 1000n), 1000n), GrowCfg{grow, width, limit}, g, start, start)
    grow_done(output, family, GrowCfg{grow, width, limit}, start, result)


# ---------------------------------------------------------------- plan

type PlanTally is Data:
  PlanTally{h1: Nat, h2: Nat, h4: Nat, h8: Nat, h16: Nat, h32: Nat, h64: Nat, hmore: Nat, none: Nat,
    tops: Nat, holes: Nat, evals: Nat, plays: Nat, ds: +List<Nat>}

def zero_plan_tally() -> PlanTally:
  PlanTally{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, []}

def bit_of(value: Bool) -> Nat:
  match value:
    case True{}: 1n
    case False{}: 0n

def within(+d: Nat, lo: Nat, hi: Nat) -> Nat:
  bit_of(Bool.and(Nat.is_le(lo, d), Nat.is_le(d, hi)))

def hist_add(+d: Nat, t: PlanTally) -> PlanTally:
  PlanTally{h1, h2, h4, h8, h16, h32, h64, hmore, none, tops, holes, evals, plays, ds} = t
  PlanTally{Nat.add(h1, within(d, 1n, 1n)), Nat.add(h2, within(d, 2n, 2n)), Nat.add(h4, within(d, 3n, 4n)),
    Nat.add(h8, within(d, 5n, 8n)), Nat.add(h16, within(d, 9n, 16n)), Nat.add(h32, within(d, 17n, 32n)),
    Nat.add(h64, within(d, 33n, 64n)), Nat.add(hmore, bit_of(Nat.is_le(65n, d))), none, tops, holes, evals, plays,
    Con{d, ds}}

def tally_invalid(+evals: Nat, +plays: Nat, t: PlanTally) -> PlanTally:
  PlanTally{h1, h2, h4, h8, h16, h32, h64, hmore, none, tops, holes, ev, pl, ds} = t
  PlanTally{h1, h2, h4, h8, h16, h32, h64, hmore, 1n+none, tops, holes, Nat.add(ev, evals), Nat.add(pl, plays),
    Con{1000000n, ds}}

def tally_valid(+d: Nat, +top: Nat, +hole: Nat, +evals: Nat, +plays: Nat, t: PlanTally) -> PlanTally:
  PlanTally{h1, h2, h4, h8, h16, h32, h64, hmore, none, tops, holes, ev, pl, ds} = t
  hist_add(d, PlanTally{h1, h2, h4, h8, h16, h32, h64, hmore, none, Nat.add(tops, top), Nat.add(holes, hole),
    Nat.add(ev, evals), Nat.add(pl, plays), ds})

def tally_good(ok: Bool, +d: Nat, +top: Nat, +hole: Nat, +evals: Nat, +plays: Nat, t: PlanTally) -> PlanTally:
  match ok:
    case True{}: tally_valid(d, top, hole, evals, plays, t)
    case False{}: tally_invalid(evals, plays, t)

def tally_eval(e: FP.Eval, +evals: Nat, +plays: Nat, t: PlanTally) -> PlanTally:
  match e:
    case FP.Bad{p}: tally_invalid(evals, plays, t)
    case FP.Good{FP.Score{viol, fresh, +d, worst, sum}, top, hole, ends, p}:
      tally_good(Nat.is_eq(viol, 0n), d, top, hole, evals, plays, t)

def tally_founds(founds: +List<FP.Found>, t: PlanTally) -> PlanTally:
  match founds:
    case Nil{}: t
    case Con{FP.Found{root, plan, eval, evals, plays}, rest}: tally_founds(rest, tally_eval(eval, evals, plays, t))

def board_text(key: F.Pack) -> String:
  String.join(W.column_words(F.unpack(key)), " ")

def ends_text(keys: +List<F.Pack>) -> String:
  match keys:
    case Nil{}: ""
    case Con{key, rest}: "[" ++ board_text(key) ++ "]" ++ ends_text(rest)

def eval_text(e: FP.Eval, +show_ends: Bool) -> String:
  match e:
    case FP.Bad{p}: "D=none"
    case FP.Good{FP.Score{viol, fresh, +d, worst, +sum}, top, holes, ends, p}:
      "D=" ++ Nat.show(d) ++ " rejected_ends=" ++ Nat.show(viol) ++ " fresh=" ++ Nat.show(fresh) ++ " worst_top=" ++ Nat.show(top) ++
        " worst_holes=" ++ Nat.show(holes) ++ " worst_cost=" ++ Nat.show(worst) ++ " mean_cost_x10=" ++
        Nat.show(per(sum, d, 10n)) ++ Bool.pick(String, show_ends, " ends=" ++ ends_text(ends), "")

def found_line(+label: String, +show_ends: Bool, found: FP.Found) -> String:
  FP.Found{root, plan, eval, evals, plays} = found
  label ++ " board=[" ++ board_text(root) ++ "] " ++ eval_text(eval, show_ends) ++ " evals=" ++ Nat.show(evals) ++
    " plays=" ++ Nat.show(plays) ++ " plan=" ++ FP.plan_text(plan)

def print_founds(+label: String, +show_ends: Bool, founds: +List<FP.Found>) -> IO(Unit):
  match founds:
    case Nil{}: IO.pure(Unit, Unit{})
    case Con{found, rest}:
      do IO<Unit>:
        IO.print(found_line(label, show_ends, found))
        print_founds(label, show_ends, rest)

# The independent roots of a batch run as parallel calls.
def plan_all(+goal: FP.Goal, +knobs: FP.PlanKnobs, roots: +List<F.Pack>) -> +List<FP.Found>:
  match roots:
    case Nil{}: []
    case Con{key, rest}:
      x xs = FP.plan_root(goal, knobs, F.unpack(key)) plan_all(goal, knobs, rest)
      Con{x, xs}

def plan_batches(fuel: Nat, +goal: FP.Goal, +knobs: FP.PlanKnobs, +width: Nat, roots: +List<F.Pack>, t: PlanTally) -> IO(PlanTally):
  match fuel roots:
    case 0n _: IO.pure(PlanTally, t)
    case _ Nil{}: IO.pure(PlanTally, t)
    case 1n+more Con{+head, +tail}:
      +found = plan_all(goal, knobs, List.take(&2, F.Pack, Con{head, tail}, width))
      do IO<PlanTally>:
        print_founds("PLAN_ROOT", False{}, found)
        plan_batches(more, goal, knobs, width, List.drop(&2, F.Pack, Con{head, tail}, width), tally_founds(found, t))

def ins_on(first: Bool, +x: Nat, +y: Nat, rest: +List<Nat>, later: Unit -> +List<Nat>) -> +List<Nat>:
  match first:
    case True{}: Con{x, Con{y, rest}}
    case False{}: Con{y, later(Unit{})}

def ins(+x: Nat, xs: +List<Nat>) -> +List<Nat>:
  match xs:
    case Nil{}: [x]
    case Con{+y, +rest}: ins_on(Nat.is_le(x, y), x, y, rest, _ => ins(x, rest))

def sorted(xs: +List<Nat>, acc: +List<Nat>) -> +List<Nat>:
  match xs:
    case Nil{}: acc
    case Con{x, rest}: sorted(rest, ins(x, acc))

def head_or(xs: +List<Nat>) -> Nat:
  match xs:
    case Nil{}: 0n
    case Con{x, rest}: x

# Median of D over the sampled roots; a root without a valid plan counts as
# 1000000 (above every D).
def median_text(+ds: +List<Nat>) -> String:
  +n = List.length(&2, Nat, ds)
  +all = sorted(ds, [])
  " median_lo=" ++ Nat.show(head_or(List.drop(&2, Nat, all, Nat.div(Nat.sub(n, 1n), 2n)))) ++
    " median_hi=" ++ Nat.show(head_or(List.drop(&2, Nat, all, Nat.div(n, 2n))))

def plan_hist_text(t: PlanTally, +ms: Nat) -> String:
  PlanTally{h1, h2, h4, h8, h16, h32, h64, hmore, +none, +tops, +holes, +evals, +plays, +ds} = t
  +roots = List.length(&2, Nat, ds)
  +valid = Nat.sub(roots, none)
  "PLAN_HIST roots=" ++ Nat.show(roots) ++ " D_hist=1:" ++ Nat.show(h1) ++ ",2:" ++ Nat.show(h2) ++ ",3-4:" ++
    Nat.show(h4) ++ ",5-8:" ++ Nat.show(h8) ++ ",9-16:" ++ Nat.show(h16) ++ ",17-32:" ++ Nat.show(h32) ++
    ",33-64:" ++ Nat.show(h64) ++ ",65+:" ++ Nat.show(hmore) ++ ",none:" ++ Nat.show(none) ++ median_text(ds) ++
    " mean_worst_top_x100=" ++ Nat.show(per(tops, valid, 100n)) ++ " mean_worst_holes_x100=" ++
    Nat.show(per(holes, valid, 100n)) ++ " evals_per_root=" ++ Nat.show(per(evals, roots, 1n)) ++
    " plays_per_root=" ++ Nat.show(per(plays, roots, 1n)) ++ " ms=" ++ Nat.show(ms) ++
    " ms_per_root=" ++ Nat.show(per(ms, roots, 1n))

def plan_knob_text(knobs: FP.PlanKnobs) -> String:
  FP.PlanKnobs{mid, beam, budget, lane, kinds} = knobs
  "mid<=" ++ Nat.show(mid) ++ " beam=" ++ Nat.show(beam) ++ " budget=" ++ Nat.show(budget) ++ " lane=" ++ Nat.show(lane) ++
    kinds_text(kinds)

def plan_mid(knobs: FP.PlanKnobs) -> Nat:
  FP.PlanKnobs{mid, beam, budget, lane, kinds} = knobs
  mid

def opening_text(e: FP.Eval) -> String:
  match e:
    case FP.Bad{p}: "OPENING_CHECK D=none"
    case FP.Good{FP.Score{viol, fresh, d, worst, sum}, top, holes, ends, p}:
      "OPENING_CHECK D=" ++ Nat.show(d) ++ " ends=" ++ ends_text(ends)

# The empty board and the two end boards of the fixed-lane opening.
def named_roots() -> +List<F.Pack>:
  [F.pack(G.empty()), F.pack(G.Board{15, 6, 7, 2, 1, 1, 1, 1, 7, 1}), F.pack(G.Board{6, 15, 7, 2, 1, 1, 1, 1, 7, 1})]

def plan_sampled(skip: Bool, input: String, +need: U32, +rng: U32) -> IO(+List<F.Pack>):
  match skip:
    case True{}: IO.pure(+List<F.Pack>, [])
    case False{}:
      do IO<+List<F.Pack>>:
        entries : +List<F.Entry> <- load(input)
        return W.entry_keys(W.sample_of(W.keep_seeded(entries, W.Solved{}), rng, need))

def goal_text(goal: FP.Goal) -> String:
  match goal:
    case FP.Open{}: "ends=any"
    case FP.Into{F.Knobs{height, holes, mid, beam, budget, inner, widen, kinds}, family}:
      "ends_height<=" ++ Nat.show(height) ++ " ends_holes<=" ++ Nat.show(holes)

def plan(+goal: FP.Goal, +knobs: FP.PlanKnobs, +width: Nat, +input: String, +need: U32, +rng: U32) -> IO(Unit):
  do IO<Unit>:
    IO.print_err("Bend family plan " ++ plan_knob_text(knobs) ++ " " ++ goal_text(goal) ++ " width=" ++ Nat.show(width) ++
      " rng=" ++ U32.show(rng))
    IO.print(opening_text(FP.evaluate(FP.Open{}, FP.opening_plan(), plan_mid(knobs), 127, G.empty())))
    print_founds("PLAN_NAMED", True{}, plan_all(goal, knobs, named_roots()))
    +roots : +List<F.Pack> <- plan_sampled(String.eq(input, "-"), input, need, rng)
    IO.print_err("sampled " ++ Nat.show(List.length(&2, F.Pack, roots)))
    +start : Nat <- IO.now()
    t : PlanTally <- plan_batches(Nat.mul(1000n, 1000n), goal, knobs, width, roots, zero_plan_tally())
    +now : Nat <- IO.now()
    IO.print(plan_hist_text(t, Nat.sub(now, start)) ++ " " ++ plan_knob_text(knobs) ++ " " ++ goal_text(goal))

# ---------------------------------------------------------------- table

type TableTally is Data:
  TableTally{won: Nat, out: Nat, lost: Nat, lines: Nat, leaves: Nat}

type Rooted is Data:
  Rooted{key: F.Pack, found: FT.Found}

def tally_found(found: FT.Found, t: TableTally) -> TableTally:
  match found t:
    case FT.Solved{more, ends, nodes, plays} TableTally{won, out, lost, lines, leaves}:
      TableTally{1n+won, out, lost, Nat.add(lines, List.length(&2, FT.Line, more)), Nat.add(leaves, List.length(&2, F.Pack, ends))}
    case FT.Unsolved{nodes, plays, +over} TableTally{won, out, lost, lines, leaves}:
      TableTally{won, Nat.add(out, bit_of(over)), Nat.add(lost, bit_of(Bool.not(over))), lines, leaves}

def tally_rooted(list: +List<Rooted>, t: TableTally) -> TableTally:
  match list:
    case Nil{}: t
    case Con{Rooted{key, found}, rest}: tally_rooted(rest, tally_found(found, t))

def rooted_lines(list: +List<Rooted>) -> +List<String>:
  match list:
    case Nil{}: []
    case Con{Rooted{key, found}, rest}: List.append(&2, String, FT.result_text(F.unpack(key), found), rooted_lines(rest))

def rooted_verdicts(list: +List<Rooted>) -> +List<String>:
  match list:
    case Nil{}: []
    case Con{Rooted{key, found}, rest}: List.append(&2, String, List.take(&2, String, FT.result_text(F.unpack(key), found), 1n), rooted_verdicts(rest))

# With a plan row for the root, the search tries the plan's move first at
# every turn before the last piece (F.Guided, boards up to `mid`).
def guided(env: F.Env, +mid: Nat, code: F.Pack) -> F.Env:
  F.Env{knobs, mode, family} = env
  F.Env{knobs, F.Guided{mode, FG.hint_of(FP.decode_plan(code), mid)}, family}

def env_for(+env: F.Env, +mid: Nat, plans: +List<F.Pack>) -> F.Env:
  match plans:
    case Nil{}: env
    case Con{code, rest}: guided(env, mid, code)

def plans_rest(plans: +List<F.Pack>) -> +List<F.Pack>:
  match plans:
    case Nil{}: []
    case Con{code, rest}: rest

# The independent roots of a batch run as parallel calls.
def table_all(+env: F.Env, +mid: Nat, roots: +List<F.Pack>, +plans: +List<F.Pack>) -> +List<Rooted>:
  match roots:
    case Nil{}: []
    case Con{+key, rest}:
      x xs = FT.strategy(env_for(env, mid, plans), F.unpack(key)) table_all(env, mid, rest, plans_rest(plans))
      Con{Rooted{key, x}, xs}

def table_close(file: File, t: TableTally) -> IO(TableTally):
  do IO<TableTally>:
    Unit <- File.close(file)
    return t

def table_batches(fuel: Nat, +env: F.Env, +mid: Nat, +width: Nat, roots: +List<F.Pack>, +plans: +List<F.Pack>, file: File,
  t: TableTally) -> IO(TableTally):
  match fuel roots:
    case 0n _: table_close(file, t)
    case _ Nil{}: table_close(file, t)
    case 1n+more Con{+head, +tail}:
      +found = table_all(env, mid, List.take(&2, F.Pack, Con{head, tail}, width), List.take(&2, F.Pack, plans, width))
      do IO<TableTally>:
        file2 : File <- write_blocks(rooted_lines(found), file)
        IO.print(String.join(rooted_verdicts(found), ""))
        table_batches(more, env, mid, width, List.drop(&2, F.Pack, Con{head, tail}, width), List.drop(&2, F.Pack, plans, width),
          file2, tally_rooted(found, t))

def live_set(entries: +List<F.Entry>, set: F.BSet) -> F.BSet:
  match entries:
    case Nil{}: set
    case Con{F.Entry{+key, tag}, rest}: live_set(rest, F.insert(set, key, 2))

def landing_set(fresh: Bool, path: String) -> IO(F.BSet):
  match fresh:
    case True{}: IO.pure(F.BSet, F.Tip{})
    case False{}:
      do IO<F.BSet>:
        entries : +List<F.Entry> <- load(path)
        return live_set(entries, F.Tip{})

def table_text(t: TableTally) -> String:
  TableTally{won, out, lost, lines, leaves} = t
  "won=" ++ Nat.show(won) ++ " out_of_budget=" ++ Nat.show(out) ++ " finished_lost=" ++ Nat.show(lost) ++
    " lines=" ++ Nat.show(lines) ++ " leaves=" ++ Nat.show(leaves)

def plans_of(none: Bool, path: String) -> IO(+List<F.Entry>):
  match none:
    case True{}: IO.pure(+List<F.Entry>, [])
    case False{}: load(path)

def table(+knobs: F.Knobs, +width: Nat, roots_path: String, +landing: String, output: String, +plans_path: String,
  +mid: Nat) -> IO(Unit):
  +fresh = String.eq(landing, "-")
  do IO<Unit>:
    +roots : +List<F.Entry> <- load(roots_path)
    +plans : +List<F.Entry> <- plans_of(String.eq(plans_path, "-"), plans_path)
    +family : F.BSet <- landing_set(fresh, landing)
    +env : F.Env = F.Env{knobs, Bool.pick(F.Mode, fresh, F.Fresh{}, F.Known{}), family}
    IO.print_err("Bend family table " ++ knob_text(knobs) ++ " width=" ++ Nat.show(width) ++ " roots=" ++
      Nat.show(List.length(&2, F.Entry, roots)) ++ " landing=" ++ landing ++ " plans=" ++ plans_path ++ " plan_mid=" ++ Nat.show(mid))
    file : File <- IO.try(File, File.open(output, "w"))
    file1 : File <- write_blocks(["# family-table " ++ knob_text(knobs) ++ " landing=" ++ landing ++ "\n"], file)
    +start : Nat <- IO.now()
    t : TableTally <- table_batches(Nat.mul(1000n, 1000n), env, mid, width, W.entry_keys(roots), W.entry_keys(plans), file1,
      TableTally{0n, 0n, 0n, 0n, 0n})
    +now : Nat <- IO.now()
    IO.print("TABLE roots=" ++ Nat.show(List.length(&2, F.Entry, roots)) ++ " " ++ table_text(t) ++ " ms=" ++
      Nat.show(Nat.sub(now, start)) ++ " " ++ knob_text(knobs) ++ " landing=" ++ landing)

# ---------------------------------------------------------------- layer

type LayerCfg is Data:
  LayerCfg{lay: FL.Layer, width: Nat, limit: Nat}

def layer_choose(idle: Bool, late: Bool, b: FL.Builder, go: FL.Builder -> IO(FL.Builder)) -> IO(FL.Builder):
  match idle late:
    case True{} _: IO.pure(FL.Builder, b)
    case False{} True{}: IO.pure(FL.Builder, FL.build_stop(b))
    case False{} False{}: go(b)

def layer_continue(+cfg: LayerCfg, b: FL.Builder, +start: Nat, again: FL.Builder -> IO(FL.Builder)) -> IO(FL.Builder):
  LayerCfg{+lay, width, limit} = cfg
  +next = FL.build_step(lay, width, b)
  do IO<FL.Builder>:
    +now : Nat <- IO.now()
    IO.print_err("progress " ++ FL.builder_text(FL.sym_of(lay), next) ++ " ms=" ++ Nat.show(Nat.sub(now, start)))
    again(next)

def layer_loop(fuel: Nat, +cfg: LayerCfg, +b: FL.Builder, +start: Nat) -> IO(FL.Builder):
  match fuel:
    case 0n: IO.pure(FL.Builder, FL.build_stop(b))
    case 1n+ +more:
      LayerCfg{lay, width, +limit} = cfg
      do IO<FL.Builder>:
        +now : Nat <- IO.now()
        result : FL.Builder <- layer_choose(FL.build_idle(b), Nat.is_le(limit, Nat.sub(now, start)), b,
          x => layer_continue(cfg, x, start, x2 => layer_loop(more, cfg, x2, start)))
        return result

def merge_choose(idle: Bool, late: Bool, m: FL.Merger, go: FL.Merger -> IO(FL.Merger)) -> IO(FL.Merger):
  match idle late:
    case True{} _: IO.pure(FL.Merger, m)
    case False{} True{}: IO.pure(FL.Merger, FL.merge_stop(m))
    case False{} False{}: go(m)

def merge_continue(+cfg: LayerCfg, m: FL.Merger, +start: Nat, again: FL.Merger -> IO(FL.Merger)) -> IO(FL.Merger):
  LayerCfg{lay, width, limit} = cfg
  +next = FL.merge_step(lay, width, m)
  do IO<FL.Merger>:
    +now : Nat <- IO.now()
    IO.print_err("progress " ++ FL.merging_text(next) ++ " ms=" ++ Nat.show(Nat.sub(now, start)))
    again(next)

def merge_loop(fuel: Nat, +cfg: LayerCfg, +m: FL.Merger, +start: Nat) -> IO(FL.Merger):
  match fuel:
    case 0n: IO.pure(FL.Merger, FL.merge_stop(m))
    case 1n+ +more:
      LayerCfg{lay, width, +limit} = cfg
      do IO<FL.Merger>:
        +now : Nat <- IO.now()
        result : FL.Merger <- merge_choose(FL.merge_idle(m), Nat.is_le(limit, Nat.sub(now, start)), m,
          x => merge_continue(cfg, x, start, x2 => merge_loop(more, cfg, x2, start)))
        return result

def layer_sym(cfg: LayerCfg) -> Bool:
  LayerCfg{lay, width, limit} = cfg
  FL.sym_of(lay)

def layer_head(+cfg: LayerCfg) -> String:
  LayerCfg{FL.LLayer{knobs, cap, plan, tries}, width, limit} = cfg
  knob_text(knobs) ++ " cap=" ++ Nat.show(cap) ++ " plan: " ++ plan_knob_text(plan) ++ " tries=" ++ Nat.show(tries) ++
    " width=" ++ Nat.show(width)

# Both passes share the SECONDS wall: pass 1 stops early with the queued
# roots reported as skipped; pass 2 stops early keeping pass-1 strategies.
def layer_run(+cfg: LayerCfg, +roots_path: String, +earlier_path: String, +out_dir: String) -> IO(Unit):
  do IO<Unit>:
    roots : +List<F.Entry> <- load(roots_path)
    earlier : +List<F.Entry> <- load(earlier_path)
    IO.print_err("Bend family layer " ++ layer_head(cfg) ++ " roots=" ++ roots_path ++ " earlier=" ++ earlier_path)
    +start : Nat <- IO.now()
    +sym : Bool = layer_sym(cfg)
    +built : FL.Builder <- layer_loop(Nat.mul(1000n, 1000n), cfg, FL.start(sym, W.entry_keys(earlier), W.entry_keys(roots)), start)
    +merged : FL.Merger <- merge_loop(Nat.mul(1000n, 1000n), cfg, FL.merge_start(sym, built), start)
    +now : Nat <- IO.now()
    save(out_dir ++ "/layer.txt", "# family-layer " ++ layer_head(cfg) ++ " " ++ FL.merger_text(sym, merged), Keys{FL.layer_keys(merged)})
    file : File <- IO.try(File, File.open(out_dir ++ "/table.txt", "w"))
    file1 : File <- write_blocks(Con{"# family-layer " ++ layer_head(cfg) ++ "\n", FL.rows_text(sym, merged)}, file)
    Unit <- File.close(file1)
    IO.print("LAYER " ++ FL.merger_text(sym, merged) ++ " ms=" ++ Nat.show(Nat.sub(now, start)) ++ " " ++ layer_head(cfg))

# ---------------------------------------------------------------- grow-plan

type PlanGrowCfg is Data:
  PlanGrowCfg{pg: FP.PlanGrow, width: Nat, limit: Nat}

def plan_stats_text(stats: FP.PlanStats) -> String:
  FP.PlanStats{planned, fallback, fell_dead, mismatch, h1, h2, h4, h8, h16, h32, h64, hmore} = stats
  "planned=" ++ Nat.show(planned) ++ " fallback=" ++ Nat.show(fallback) ++ " fallback_dead=" ++ Nat.show(fell_dead) ++
    " replay_mismatch=" ++ Nat.show(mismatch) ++ " plan_D_hist=1:" ++ Nat.show(h1) ++ ",2:" ++ Nat.show(h2) ++ ",3-4:" ++
    Nat.show(h4) ++ ",5-8:" ++ Nat.show(h8) ++ ",9-16:" ++ Nat.show(h16) ++ ",17-32:" ++ Nat.show(h32) ++ ",33-64:" ++
    Nat.show(h64) ++ ",65+:" ++ Nat.show(hmore)

def pgrower_text(pgr: FP.PlanGrower, +ms: Nat) -> String:
  FP.PlanGrower{g, stats} = pgr
  grower_text(g, ms) ++ " " ++ plan_stats_text(stats)

def pg_head(pg: FP.PlanGrow) -> String:
  FP.PlanGrow{grow, knobs} = pg
  grow_head(grow) ++ " plan: " ++ plan_knob_text(knobs)

def pg_continue(+cfg: PlanGrowCfg, pgr: FP.PlanGrower, +start: Nat, +last: Nat, +now: Nat,
  again: FP.PlanGrower -> Nat -> IO(FP.PlanGrower & String)) -> IO(FP.PlanGrower & String):
  PlanGrowCfg{pg, width, limit} = cfg
  +next = FP.plan_grow_step(pg, width, pgr)
  +due = Nat.is_le(10000n, Nat.sub(now, last))
  do IO<FP.PlanGrower & String>:
    progress(due, pgrower_text(next, Nat.sub(now, start)))
    again(next, Bool.pick(Nat, due, now, last))

def pg_idle(pgr: FP.PlanGrower) -> Bool:
  FP.PlanGrower{g, stats} = pgr
  R.grow_idle(g)

def pg_choose(idle: Bool, late: Bool, pgr: FP.PlanGrower, go: FP.PlanGrower -> IO(FP.PlanGrower & String)) ->
  IO(FP.PlanGrower & String):
  match idle late:
    case True{} _: IO.pure(FP.PlanGrower & String, (pgr, "GROW_CLOSED"))
    case False{} True{}: IO.pure(FP.PlanGrower & String, (pgr, "GROW_PAUSED"))
    case False{} False{}: go(pgr)

def pg_loop(fuel: Nat, +cfg: PlanGrowCfg, +pgr: FP.PlanGrower, +start: Nat, +last: Nat) -> IO(FP.PlanGrower & String):
  match fuel:
    case 0n: IO.pure(FP.PlanGrower & String, (pgr, "GROW_PAUSED"))
    case 1n+ +more:
      PlanGrowCfg{pg, width, +limit} = cfg
      do IO<FP.PlanGrower & String>:
        +now : Nat <- IO.now()
        result : FP.PlanGrower & String <- pg_choose(pg_idle(pgr), Nat.is_le(limit, Nat.sub(now, start)), pgr,
          w => pg_continue(cfg, w, start, last, now, w2 => l => pg_loop(more, cfg, w2, start, l)))
        return result

def pg_grower(pgr: FP.PlanGrower) -> R.Grower:
  FP.PlanGrower{g, stats} = pgr
  g

def pg_knobs(pg: FP.PlanGrow) -> F.Knobs:
  FP.PlanGrow{R.Grow{knobs, cap, lcf}, plan} = pg
  knobs

def pg_done(output: String, family: String, +cfg: PlanGrowCfg, +start: Nat, result: FP.PlanGrower & String) -> IO(Unit):
  PlanGrowCfg{+pg, width, limit} = cfg
  (+pgr, +verdict) = result
  +g = pg_grower(pgr)
  +set = grow_set(g)
  +knobs = pg_knobs(pg)
  do IO<Unit>:
    +now : Nat <- IO.now()
    +text : String = pgrower_text(pgr, Nat.sub(now, start))
    save(output, "# family-grow-plan " ++ pg_head(pg) ++ " " ++ verdict ++ " " ++ text, Entries{R.grow_rows(g)})
    write_family(String.eq(verdict, "GROW_CLOSED"), family, knobs, W.live_boards(set), entry_text(W.entry(knobs, set)))
    IO.print(verdict ++ " " ++ text)

def pg_lcf(pg: FP.PlanGrow) -> Bool:
  FP.PlanGrow{R.Grow{knobs, cap, lcf}, plan} = pg
  lcf

def grow_plan(+cfg: PlanGrowCfg, +input: String, output: String, family: String) -> IO(Unit):
  PlanGrowCfg{+pg, +width, +limit} = cfg
  do IO<Unit>:
    +g : R.Grower <- grow_from_if(String.eq(input, "-"), input, pg_lcf(pg))
    +pgr : FP.PlanGrower = FP.PlanGrower{g, FP.zero_stats()}
    IO.print_err("Bend family grow-plan " ++ pg_head(pg) ++ " width=" ++ Nat.show(width) ++ " start " ++ pgrower_text(pgr, 0n))
    +start : Nat <- IO.now()
    result : FP.PlanGrower & String <- pg_loop(Nat.mul(Nat.mul(1000n, 1000n), 1000n), PlanGrowCfg{pg, width, limit}, pgr,
      start, start)
    pg_done(output, family, PlanGrowCfg{pg, width, limit}, start, result)

# ---------------------------------------------------------------- probe

type ProbeTally is Data:
  ProbeTally{roots: Nat, solved: Nat, h4: Nat, h8: Nat, h16: Nat, h32: Nat, h64: Nat, h256: Nat, hmore: Nat,
    g: Nat, d: Nat, first: Nat, ends: Nat, in_g: Nat, plays: Nat, counts: +List<Nat>}

def zero_probe_tally() -> ProbeTally:
  ProbeTally{0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n, []}

def probe_add(+ok: Nat, +n: Nat, +gd: Nat, +d: Nat, +first: Nat, +in_g: Nat, +plays: Nat, t: ProbeTally) -> ProbeTally:
  ProbeTally{roots, solved, h4, h8, h16, h32, h64, h256, hmore, sg, sd, sf, se, si, sp, counts} = t
  ProbeTally{1n+roots, Nat.add(solved, ok), Nat.add(h4, Nat.mul(ok, within(n, 1n, 4n))), Nat.add(h8, Nat.mul(ok, within(n, 5n, 8n))),
    Nat.add(h16, Nat.mul(ok, within(n, 9n, 16n))), Nat.add(h32, Nat.mul(ok, within(n, 17n, 32n))),
    Nat.add(h64, Nat.mul(ok, within(n, 33n, 64n))), Nat.add(h256, Nat.mul(ok, within(n, 65n, 256n))),
    Nat.add(hmore, Nat.mul(ok, bit_of(Nat.is_le(257n, n)))), Nat.add(sg, gd), Nat.add(sd, d), Nat.add(sf, Nat.mul(ok, first)),
    Nat.add(se, Nat.mul(ok, n)), Nat.add(si, Nat.mul(ok, in_g)), Nat.add(sp, plays),
    Con{Bool.pick(Nat, Nat.is_eq(ok, 1n), n, 1000000n), counts}}

def tally_probes(probes: +List<FG.Probe>, t: ProbeTally) -> ProbeTally:
  match probes:
    case Nil{}: t
    case Con{FG.Probe{key, g, d, solved, first, ends, in_g, resolves, plays}, rest}:
      tally_probes(rest, probe_add(bit_of(solved), ends, g, d, first, in_g, plays, t))

def probe_line(probe: FG.Probe) -> String:
  FG.Probe{key, g, d, solved, first, ends, in_g, resolves, plays} = probe
  "GUIDED_ROOT board=[" ++ board_text(key) ++ "] G=" ++ Nat.show(g) ++ " D=" ++ Nat.show(d) ++ " solved=" ++
    Bool.pick(String, solved, "yes", "no") ++ " first=" ++ Nat.show(first) ++ " ends=" ++ Nat.show(ends) ++ " in_G=" ++
    Nat.show(in_g) ++ " resolves=" ++ Nat.show(resolves) ++ " plays=" ++ Nat.show(plays)

def print_probes(probes: +List<FG.Probe>) -> IO(Unit):
  match probes:
    case Nil{}: IO.pure(Unit, Unit{})
    case Con{probe, rest}:
      do IO<Unit>:
        IO.print(probe_line(probe))
        print_probes(rest)

def probe_batches(fuel: Nat, +gd: FG.Guide, +width: Nat, roots: +List<F.Pack>, t: ProbeTally) -> IO(ProbeTally):
  match fuel roots:
    case 0n _: IO.pure(ProbeTally, t)
    case _ Nil{}: IO.pure(ProbeTally, t)
    case 1n+more Con{+head, +tail}:
      +probes = FG.probe_par(gd, List.take(&2, F.Pack, Con{head, tail}, width))
      do IO<ProbeTally>:
        print_probes(probes)
        probe_batches(more, gd, width, List.drop(&2, F.Pack, Con{head, tail}, width), tally_probes(probes, t))

# Means over all roots (G, D) and over solved roots (first, ends, in_G); the
# median counts an unsolved root as 1000000.
def probe_hist_text(t: ProbeTally, +ms: Nat) -> String:
  ProbeTally{+roots, +solved, h4, h8, h16, h32, h64, h256, hmore, g, d, first, ends, in_g, plays, +counts} = t
  "GUIDED_HIST roots=" ++ Nat.show(roots) ++ " solved=" ++ Nat.show(solved) ++ " unsolved=" ++ Nat.show(Nat.sub(roots, solved)) ++
    " ends_hist=1-4:" ++ Nat.show(h4) ++ ",5-8:" ++ Nat.show(h8) ++ ",9-16:" ++ Nat.show(h16) ++ ",17-32:" ++ Nat.show(h32) ++
    ",33-64:" ++ Nat.show(h64) ++ ",65-256:" ++ Nat.show(h256) ++ ",257+:" ++ Nat.show(hmore) ++ median_text(counts) ++
    " mean_G_x100=" ++ Nat.show(per(g, roots, 100n)) ++ " mean_D_x100=" ++ Nat.show(per(d, roots, 100n)) ++
    " mean_first_x100=" ++ Nat.show(per(first, solved, 100n)) ++ " mean_ends_x100=" ++ Nat.show(per(ends, solved, 100n)) ++
    " mean_in_G_x100=" ++ Nat.show(per(in_g, solved, 100n)) ++ " plays_per_root=" ++ Nat.show(per(plays, roots, 1n)) ++
    " ms=" ++ Nat.show(ms) ++ " ms_per_root=" ++ Nat.show(per(ms, roots, 1n))

def guide_text(gd: FG.Guide) -> String:
  FG.Guide{grow, plan, guided} = gd
  Bool.pick(String, guided, "guided", "plain") ++ " " ++ grow_head(grow) ++ " plan: " ++ plan_knob_text(plan)

def probe_run(+gd: FG.Guide, +width: Nat, +input: String, +need: U32, +rng: U32) -> IO(Unit):
  do IO<Unit>:
    IO.print_err("Bend family probe " ++ guide_text(gd) ++ " width=" ++ Nat.show(width) ++ " rng=" ++ U32.show(rng))
    +roots : +List<F.Pack> <- plan_sampled(String.eq(input, "-"), input, need, rng)
    IO.print_err("sampled " ++ Nat.show(List.length(&2, F.Pack, roots)))
    +start : Nat <- IO.now()
    t : ProbeTally <- probe_batches(Nat.mul(1000n, 1000n), gd, width, roots, zero_probe_tally())
    +now : Nat <- IO.now()
    IO.print(probe_hist_text(t, Nat.sub(now, start)) ++ " " ++ guide_text(gd))

# ---------------------------------------------------------------- grow-guided

type GuidedCfg is Data:
  GuidedCfg{gd: FG.Guide, width: Nat, limit: Nat}

def guided_stats_text(stats: FG.Stats) -> String:
  FG.Stats{guided, noplan, fell, dead, +wins, d, g, ends, in_g, h4, h8, h16, h32, h64, h256, hmore} = stats
  "guided=" ++ Nat.show(guided) ++ " noplan=" ++ Nat.show(noplan) ++ " guided_fell_back=" ++ Nat.show(fell) ++
    " step_dead=" ++ Nat.show(dead) ++
    " guided_wins=" ++ Nat.show(wins) ++ " ends_hist=1-4:" ++ Nat.show(h4) ++ ",5-8:" ++ Nat.show(h8) ++ ",9-16:" ++
    Nat.show(h16) ++ ",17-32:" ++ Nat.show(h32) ++ ",33-64:" ++ Nat.show(h64) ++ ",65-256:" ++ Nat.show(h256) ++
    ",257+:" ++ Nat.show(hmore) ++ " mean_D_x100=" ++ Nat.show(per(d, wins, 100n)) ++ " mean_G_x100=" ++
    Nat.show(per(g, wins, 100n)) ++ " mean_ends_x100=" ++ Nat.show(per(ends, wins, 100n)) ++ " mean_in_G_x100=" ++
    Nat.show(per(in_g, wins, 100n))

def ggrower_text(gg: FG.Grower, +ms: Nat) -> String:
  FG.Grower{g, stats} = gg
  grower_text(g, ms) ++ " " ++ guided_stats_text(stats)

def gg_continue(+cfg: GuidedCfg, gg: FG.Grower, +start: Nat, +last: Nat, +now: Nat,
  again: FG.Grower -> Nat -> IO(FG.Grower & String)) -> IO(FG.Grower & String):
  GuidedCfg{gd, width, limit} = cfg
  +next = FG.guided_step(gd, width, gg)
  +due = Nat.is_le(10000n, Nat.sub(now, last))
  do IO<FG.Grower & String>:
    progress(due, ggrower_text(next, Nat.sub(now, start)))
    again(next, Bool.pick(Nat, due, now, last))

def gg_idle(gg: FG.Grower) -> Bool:
  FG.Grower{g, stats} = gg
  R.grow_idle(g)

def gg_choose(idle: Bool, late: Bool, gg: FG.Grower, go: FG.Grower -> IO(FG.Grower & String)) -> IO(FG.Grower & String):
  match idle late:
    case True{} _: IO.pure(FG.Grower & String, (gg, "GROW_CLOSED"))
    case False{} True{}: IO.pure(FG.Grower & String, (gg, "GROW_PAUSED"))
    case False{} False{}: go(gg)

def gg_loop(fuel: Nat, +cfg: GuidedCfg, +gg: FG.Grower, +start: Nat, +last: Nat) -> IO(FG.Grower & String):
  match fuel:
    case 0n: IO.pure(FG.Grower & String, (gg, "GROW_PAUSED"))
    case 1n+ +more:
      GuidedCfg{gd, width, +limit} = cfg
      do IO<FG.Grower & String>:
        +now : Nat <- IO.now()
        result : FG.Grower & String <- gg_choose(gg_idle(gg), Nat.is_le(limit, Nat.sub(now, start)), gg,
          w => gg_continue(cfg, w, start, last, now, w2 => l => gg_loop(more, cfg, w2, start, l)))
        return result

def gg_grower(gg: FG.Grower) -> R.Grower:
  FG.Grower{g, stats} = gg
  g

def gg_done(output: String, family: String, +cfg: GuidedCfg, +start: Nat, result: FG.Grower & String) -> IO(Unit):
  GuidedCfg{+gd, width, limit} = cfg
  (+gg, +verdict) = result
  +g = gg_grower(gg)
  +set = grow_set(g)
  +knobs = FG.knobs_of(gd)
  do IO<Unit>:
    +now : Nat <- IO.now()
    +text : String = ggrower_text(gg, Nat.sub(now, start))
    save(output, "# family-grow-guided " ++ guide_text(gd) ++ " " ++ verdict ++ " " ++ text, Entries{R.grow_rows(g)})
    write_family(String.eq(verdict, "GROW_CLOSED"), family, knobs, W.live_boards(set), entry_text(W.entry(knobs, set)))
    IO.print(verdict ++ " " ++ text)

def grow_guided(+cfg: GuidedCfg, +input: String, output: String, family: String) -> IO(Unit):
  GuidedCfg{+gd, +width, +limit} = cfg
  do IO<Unit>:
    +g : R.Grower <- grow_from_if(String.eq(input, "-"), input, FG.lcf_of(gd))
    +gg : FG.Grower = FG.Grower{g, FG.zero_stats()}
    IO.print_err("Bend family grow-guided " ++ guide_text(gd) ++ " width=" ++ Nat.show(width) ++ " start " ++ ggrower_text(gg, 0n))
    +start : Nat <- IO.now()
    result : FG.Grower & String <- gg_loop(Nat.mul(Nat.mul(1000n, 1000n), 1000n), GuidedCfg{gd, width, limit}, gg, start, start)
    gg_done(output, family, GuidedCfg{gd, width, limit}, start, result)

# ---------------------------------------------------------------- arguments

# MID is "M" or "M/I": I limits the holes of every board entered before the
# last piece of a bag (F.Knobs inner; absent = no limit).
# ---------------------------------------------------------------- plan-tree

# plan-tree (Tetris/FamilyPlanTree.bend): for every root, every M of MS and
# every D of DS, decide SAFE(root, D) over the first M alternative plans per
# board (alternatives cached per board at the largest M). One process runs
# the passes in order, M outer, D inner, sharing the cached plans; verdicts
# are kept across D (iterative deepening) and forgotten when M changes.
type TreeCfg is Data:
  TreeCfg{knobs: PT.Knobs, ms: +List<Nat>, ds: +List<Nat>, par: Nat, rounds: Nat, more: U32, outdir: String}

type Pass is Data:
  Pass{memo: PT.Memo, verdicts: +List<PT.Verdict>, late: Bool}

def verdict_name(+code: U32) -> String:
  Bool.pick(String, U32.is_eq(code, 1), "safe", Bool.pick(String, U32.is_eq(code, 2), "unsafe", "cut"))

def verdict_lines(+m: Nat, +d: Nat, verdicts: +List<PT.Verdict>) -> IO(Unit):
  match verdicts:
    case Nil{}: IO.pure(Unit, Unit{})
    case Con{PT.Verdict{key, +code, spent}, rest}:
      do IO<Unit>:
        IO.print("PT_ROOT m=" ++ Nat.show(m) ++ " d=" ++ Nat.show(d) ++ " verdict=" ++ verdict_name(code) ++ " searches=" ++
          Nat.show(spent) ++ " board=[" ++ board_text(key) ++ "]")
        verdict_lines(m, d, rest)

def batch_done(b: PT.Batch, +m: Nat, +depth: Nat, verdicts: +List<PT.Verdict>, +late: Bool, rest: +List<F.Pack>,
  go: Pass -> +List<F.Pack> -> IO(Pass)) -> IO(Pass):
  PT.Batch{next, +found} = b
  do IO<Pass>:
    verdict_lines(m, depth, found)
    go(Pass{next, List.append(&2, PT.Verdict, found, verdicts), late}, rest)

def tree_step(late: Bool, +knobs: PT.Knobs, +depth: Nat, +par: Nat, +roots: +List<F.Pack>, pass: Pass,
  go: Pass -> +List<F.Pack> -> IO(Pass)) -> IO(Pass):
  match late:
    case True{}:
      Pass{memo, verdicts, old} = pass
      IO.pure(Pass, Pass{memo, verdicts, True{}})
    case False{}:
      Pass{memo, verdicts, old} = pass
      batch_done(PT.batch(knobs, memo, depth, List.take(&2, F.Pack, roots, par)), PT.width_of(knobs), depth, verdicts, old,
        List.drop(&2, F.Pack, roots, par), go)

def tree_batches(fuel: Nat, +knobs: PT.Knobs, +depth: Nat, +par: Nat, +deadline: Nat, roots: +List<F.Pack>, pass: Pass) -> IO(Pass):
  match fuel roots:
    case 0n _: IO.pure(Pass, pass)
    case _ Nil{}: IO.pure(Pass, pass)
    case 1n+more Con{head, tail}:
      do IO<Pass>:
        +now : Nat <- IO.now()
        tree_step(Nat.is_lt(deadline, now), knobs, depth, par, Con{head, tail}, pass,
          p => rest => tree_batches(more, knobs, depth, par, deadline, rest, p))

# Tree sizes of the SAFE roots: count, sum and largest of boards and edges.
type Sizes is Data:
  Sizes{count: Nat, boards: Nat, most: Nat, edges: Nat, widest: Nat}

def size_add(walked: PT.Walked, sizes: Sizes) -> Sizes:
  PT.Walked{all, +boards, inner, leaves, +edges, missing, nodes, stack} = walked
  Sizes{count, sum, most, esum, widest} = sizes
  Sizes{1n+count, Nat.add(sum, boards), Nat.max(most, boards), Nat.add(esum, edges), Nat.max(widest, edges)}

def sizes_of(+target: FP.Target, +memo: PT.Memo, keys: +List<F.Pack>, acc: Sizes) -> Sizes:
  match keys:
    case Nil{}: acc
    case Con{key, rest}: sizes_of(target, memo, rest, size_add(PT.tree_of(target, memo, [key]), acc))

type Counts is Data:
  Counts{safe: Nat, unsafe: Nat, cut: Nat, spent: Nat}

def counts_of(verdicts: +List<PT.Verdict>, acc: Counts) -> Counts:
  match verdicts:
    case Nil{}: acc
    case Con{PT.Verdict{key, +code, +spent}, rest}:
      Counts{s, u, c, p} = acc
      counts_of(rest, Counts{Nat.add(s, FP.one_if(U32.is_eq(code, 1))), Nat.add(u, FP.one_if(U32.is_eq(code, 2))),
        Nat.add(c, FP.one_if(U32.is_eq(code, 3))), Nat.add(p, spent)})

def sizes_text(sizes: Sizes) -> String:
  Sizes{+count, +boards, most, +edges, widest} = sizes
  " tree_boards_mean_x10=" ++ Nat.show(per(boards, count, 10n)) ++ " tree_boards_max=" ++ Nat.show(most) ++
    " tree_edges_mean=" ++ Nat.show(per(edges, count, 1n)) ++ " tree_edges_max=" ++ Nat.show(widest)

def counts_text(counts: Counts) -> String:
  Counts{safe, unsafe, cut, spent} = counts
  " safe=" ++ Nat.show(safe) ++ " unsafe_exhausted=" ++ Nat.show(unsafe) ++ " cut_by_budget=" ++ Nat.show(cut) ++
    " searches=" ++ Nat.show(spent)

def reach_text(reach: PT.Reach) -> String:
  PT.Reach{+boards, hits, +outside} = reach
  " searched_boards=" ++ Nat.show(boards) ++ " one_bag_into_target=" ++ Nat.show(hits) ++ " best_plan_ends_outside_mean_x100=" ++
    Nat.show(per(outside, boards, 100n))

def pass_text(+m: Nat, +d: Nat, +roots: Nat, +ms: Nat, +target: FP.Target, pass: Pass) -> String:
  Pass{+memo, +verdicts, late} = pass
  "PT_PASS m=" ++ Nat.show(m) ++ " d=" ++ Nat.show(d) ++ " roots=" ++ Nat.show(roots) ++
    counts_text(counts_of(verdicts, Counts{0n, 0n, 0n, 0n})) ++ " not_run=" ++
    Nat.show(Nat.sub(roots, List.length(&2, PT.Verdict, verdicts))) ++
    " memo_boards=" ++ Nat.show(PT.size(memo)) ++ reach_text(PT.reach(memo, PT.Reach{0n, 0n, 0n})) ++ " ms=" ++ Nat.show(ms) ++
    sizes_text(sizes_of(target, memo, PT.safe_keys(verdicts), Sizes{0n, 0n, 0n, 0n, 0n}))

def d_loop(fuel: Nat, +knobs: PT.Knobs, ds: +List<Nat>, +par: Nat, +deadline: Nat, +roots: +List<F.Pack>, pass: Pass) -> IO(Pass):
  match fuel ds:
    case 0n _: IO.pure(Pass, pass)
    case _ Nil{}: IO.pure(Pass, pass)
    case 1n+more Con{+d, rest}:
      Pass{memo, verdicts, late} = pass
      do IO<Pass>:
        +t0 : Nat <- IO.now()
        +p : Pass <- tree_batches(Nat.mul(1000n, 1000n), knobs, d, par, deadline, roots, Pass{memo, [], late})
        +t1 : Nat <- IO.now()
        IO.print(pass_text(PT.width_of(knobs), d, List.length(&2, F.Pack, roots), Nat.sub(t1, t0), PT.target_of(knobs), p))
        d_loop(more, knobs, rest, par, deadline, roots, p)

def tried_of(verdicts: +List<PT.Verdict>, set: F.BSet) -> F.BSet:
  match verdicts:
    case Nil{}: set
    case Con{PT.Verdict{key, code, spent}, rest}: tried_of(rest, F.insert(set, key, code))

def node_ends(keys: +List<F.Pack>) -> String:
  match keys:
    case Nil{}: ""
    case Con{key, rest}: "[" ++ board_text(key) ++ "]" ++ node_ends(rest)

def rank_text(rank: FP.Rank) -> String:
  FP.Rank{out, d, worst, cells, sum} = rank
  " outside=" ++ Nat.show(out) ++ " D=" ++ Nat.show(d)

def alt_line(+key: F.Pack, alt: FP.Alt) -> String:
  FP.Alt{plan, rank, sig, ends, plays} = alt
  "N [" ++ board_text(key) ++ "] edges=" ++ U32.show(plays) ++ rank_text(rank) ++ " plan=" ++ FP.plan_text(plan) ++
    " ends=" ++ node_ends(ends) ++ "\n"

def node_lines(nodes: +List<PT.Node>) -> +List<String>:
  match nodes:
    case Nil{}: []
    case Con{PT.Node{key, alt}, rest}: Con{alt_line(key, alt), node_lines(rest)}

def root_lines(verdicts: +List<PT.Verdict>) -> +List<String>:
  match verdicts:
    case Nil{}: []
    case Con{PT.Verdict{key, +code, spent}, rest}:
      Con{"R " ++ verdict_name(code) ++ " [" ++ board_text(key) ++ "]\n", root_lines(rest)}

def write_lines(path: String, lines: +List<String>) -> IO(Unit):
  do IO<Unit>:
    file : File <- IO.try(File, File.open(path, "w"))
    done : File <- write_blocks(lines, file)
    File.close(done)

type Union is Data:
  Union{walked: PT.Walked, split: PT.Split, core: Nat}

# The union of the trees of the SAFE tried roots, its leaves split by their
# own verdict as roots, and the closed core of the SAFE roots.
def union_of(+target: FP.Target, +memo: PT.Memo, +tried: F.BSet) -> Union:
  +safe = PT.tried_safe(F.entries(tried))
  +walked = PT.tree_of(target, memo, safe)
  Union{walked, PT.split(PT.walked_leaves(walked), tried, PT.Split{0n, 0n, 0n, []}),
    List.length(&2, PT.Rooted, PT.core(1000n, PT.rooted_of(target, memo, safe)))}

def walked_text(walked: PT.Walked) -> String:
  PT.Walked{all, boards, inner, leaves, edges, missing, nodes, stack} = walked
  " union_boards=" ++ Nat.show(boards) ++ " union_inner=" ++ Nat.show(inner) ++ " union_leaves=" ++ Nat.show(leaves) ++
    " union_edges=" ++ Nat.show(edges) ++ " missing_plans=" ++ Nat.show(missing)

def split_text(split: PT.Split) -> String:
  PT.Split{safe, unsafe, open, +untried} = split
  " leaves_safe_roots=" ++ Nat.show(safe) ++ " leaves_unsafe_roots=" ++ Nat.show(unsafe) ++ " leaves_cut_roots=" ++
    Nat.show(open) ++ " leaves_untried=" ++ Nat.show(List.length(&2, F.Pack, untried))

def union_text(+label: String, union: Union) -> String:
  Union{walked, split, core} = union
  label ++ walked_text(walked) ++ split_text(split) ++ " closed_core_roots=" ++ Nat.show(core)

def split_untried(split: PT.Split) -> +List<F.Pack>:
  PT.Split{safe, unsafe, open, untried} = split
  untried

def union_untried(union: Union) -> +List<F.Pack>:
  Union{walked, split, core} = union
  split_untried(split)

def walked_nodes(walked: PT.Walked) -> +List<PT.Node>:
  PT.Walked{all, boards, inner, leaves, edges, missing, nodes, stack} = walked
  nodes

def union_nodes(union: Union) -> +List<PT.Node>:
  Union{walked, split, core} = union
  walked_nodes(walked)

def m_report(+cfg: TreeCfg, +m: Nat, pass: Pass) -> IO(Unit):
  TreeCfg{knobs, ms, ds, par, rounds, more, +outdir} = cfg
  Pass{+memo, +verdicts, late} = pass
  +union = union_of(PT.target_of(knobs), memo, tried_of(verdicts, F.Tip{}))
  do IO<Unit>:
    IO.print(union_text("PT_UNION m=" ++ Nat.show(m), union))
    write_lines(outdir ++ "/trees-m" ++ Nat.show(m) ++ ".txt",
      List.append(&2, String, root_lines(verdicts), node_lines(union_nodes(union))))

def cfg_knobs(cfg: TreeCfg) -> PT.Knobs:
  TreeCfg{knobs, ms, ds, par, rounds, more, outdir} = cfg
  knobs

def cfg_ds(cfg: TreeCfg) -> +List<Nat>:
  TreeCfg{knobs, ms, ds, par, rounds, more, outdir} = cfg
  ds

def cfg_par(cfg: TreeCfg) -> Nat:
  TreeCfg{knobs, ms, ds, par, rounds, more, outdir} = cfg
  par

def m_loop(fuel: Nat, +cfg: TreeCfg, ms: +List<Nat>, +deadline: Nat, +roots: +List<F.Pack>, pass: Pass) -> IO(Pass):
  match fuel ms:
    case 0n _: IO.pure(Pass, pass)
    case _ Nil{}: IO.pure(Pass, pass)
    case 1n+more Con{+m, rest}:
      Pass{memo, verdicts, late} = pass
      do IO<Pass>:
        +p : Pass <- d_loop(1000n, PT.with_width(cfg_knobs(cfg), m), cfg_ds(cfg), cfg_par(cfg), deadline, roots,
          Pass{PT.forget(memo), [], late})
        m_report(cfg, m, p)
        m_loop(more, cfg, rest, deadline, roots, p)

def pass_tried(pass: Pass, tried: F.BSet) -> F.BSet:
  Pass{memo, verdicts, late} = pass
  tried_of(verdicts, tried)

def round_step(stop: Bool, +knobs: PT.Knobs, +depth: Nat, +par: Nat, +deadline: Nat, next: +List<F.Pack>, pass: Pass,
  go: Pass -> IO(Unit)) -> IO(Unit):
  match stop:
    case True{}: IO.pure(Unit, Unit{})
    case False{}:
      do IO<Unit>:
        p : Pass <- tree_batches(Nat.mul(1000n, 1000n), knobs, depth, par, deadline, next, pass)
        go(p)

def pass_late(pass: Pass) -> Bool:
  Pass{memo, verdicts, late} = pass
  late

def pass_reset(pass: Pass) -> Pass:
  Pass{memo, verdicts, late} = pass
  Pass{memo, [], late}

def bool_text(value: Bool) -> String:
  match value:
    case True{}: "yes"
    case False{}: "no"

# closure.txt after each closure round: an R row per tried root with its
# verdict, a C row per root of the closed core, and the N rows (plan nodes)
# of the union of the SAFE roots' trees.
def tried_lines(entries: +List<F.Entry>) -> +List<String>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{key, +tag}, rest}: Con{"R " ++ verdict_name(tag) ++ " [" ++ board_text(key) ++ "]\n", tried_lines(rest)}

def core_lines(core: +List<PT.Rooted>) -> +List<String>:
  match core:
    case Nil{}: []
    case Con{PT.Rooted{key, leaves}, rest}: Con{"C [" ++ board_text(key) ++ "]\n", core_lines(rest)}

def closure_lines(+target: FP.Target, +memo: PT.Memo, +tried: F.BSet, union: Union) -> +List<String>:
  List.append(&2, String, tried_lines(F.entries(tried)),
    List.append(&2, String, core_lines(PT.core(1000n, PT.rooted_of(target, memo, PT.tried_safe(F.entries(tried))))),
      node_lines(union_nodes(union))))

# Closure rounds at the last M and D: the untried leaves of the SAFE roots'
# trees become roots, at most N per round, while time and ROUNDS last.
def round_loop(fuel: Nat, +cfg: TreeCfg, +knobs: PT.Knobs, +depth: Nat, +deadline: Nat, +round: Nat, tried: F.BSet,
  pass: Pass) -> IO(Unit):
  match fuel:
    case 0n: IO.pure(Unit, Unit{})
    case 1n+more:
      TreeCfg{k, ms, ds, +par, +rounds, +n, +outdir} = cfg
      Pass{+memo, +verdicts, +late} = pass
      +now_tried = tried_of(verdicts, tried)
      +union = union_of(PT.target_of(knobs), memo, now_tried)
      +next = List.take(&2, F.Pack, union_untried(union), U32.to_nat(n))
      do IO<Unit>:
        IO.print(union_text("PT_CLOSURE round=" ++ Nat.show(round) ++ " tried=" ++
          Nat.show(List.length(&2, F.Entry, F.entries(now_tried))) ++ " time_out=" ++ bool_text(late), union))
        write_lines(outdir ++ "/closure.txt", closure_lines(PT.target_of(knobs), memo, now_tried, union))
        round_step(Bool.or(Bool.or(late, List.is_empty(&2, F.Pack, next)), Nat.is_le(rounds, round)), knobs, depth, par, deadline,
          next, Pass{memo, [], late}, p => round_loop(more, cfg, knobs, depth, deadline, 1n+round, now_tried, p))

def last_or(list: +List<Nat>, +fallback: Nat) -> Nat:
  match list:
    case Nil{}: fallback
    case Con{x, rest}: last_or(rest, x)

def most_of(list: +List<Nat>, +acc: Nat) -> Nat:
  match list:
    case Nil{}: acc
    case Con{+x, rest}: most_of(rest, Nat.max(x, acc))

def keep_entry(keep: Bool, entry: F.Entry, rest: +List<F.Entry>) -> +List<F.Entry>:
  match keep:
    case True{}: Con{entry, rest}
    case False{}: rest

def keep_target(entries: +List<F.Entry>, +target: FP.Target) -> +List<F.Entry>:
  match entries:
    case Nil{}: []
    case Con{F.Entry{+key, tag}, rest}: keep_entry(FP.target_has(target, key), F.Entry{key, tag}, keep_target(rest, target))

def not_empty(keys: +List<F.Pack>) -> +List<F.Pack>:
  match keys:
    case Nil{}: []
    case Con{+key, rest}: PT.keep_pack(Bool.not(F.key_same(key, F.pack(G.empty()))), key, not_empty(rest))

# The empty board, then N boards of IN (walk rows) in the target class,
# picked by selection sampling with seed RNG.
def tree_roots(skip: Bool, input: String, +target: FP.Target, +need: U32, +rng: U32) -> IO(+List<F.Pack>):
  match skip:
    case True{}: IO.pure(+List<F.Pack>, [F.pack(G.empty())])
    case False{}:
      do IO<+List<F.Pack>>:
        entries : +List<F.Entry> <- load(input)
        return Con{F.pack(G.empty()), not_empty(W.entry_keys(W.sample_of(keep_target(entries, target), rng, need)))}

def target_text(target: FP.Target) -> String:
  FP.Target{height, holes, bump} = target
  "target_height<=" ++ Nat.show(height) ++ " target_holes<=" ++ Nat.show(holes) ++ " target_bump<=" ++ Nat.show(bump)

def tree_knob_text(knobs: PT.Knobs) -> String:
  PT.Knobs{target, plan, cap, width, budget} = knobs
  target_text(target) ++ " " ++ plan_knob_text(plan) ++ " cap=" ++ Nat.show(cap) ++ " searches_per_root=" ++ Nat.show(budget)

def nat_list_text(list: +List<Nat>) -> String:
  match list:
    case Nil{}: ""
    case Con{x, Nil{}}: Nat.show(x)
    case Con{x, rest}: Nat.show(x) ++ "," ++ nat_list_text(rest)

def plan_tree(+cfg: TreeCfg, +input: String, +need: U32, +rng: U32, +seconds: Nat) -> IO(Unit):
  TreeCfg{+knobs, +ms, +ds, +par, +rounds, +n, outdir} = cfg
  do IO<Unit>:
    +roots : +List<F.Pack> <- tree_roots(String.eq(input, "-"), input, PT.target_of(knobs), need, rng)
    IO.print("PT_START " ++ tree_knob_text(knobs) ++ " ms=" ++ nat_list_text(ms) ++ " ds=" ++ nat_list_text(ds) ++
      " width=" ++ Nat.show(par) ++ " roots=" ++ Nat.show(List.length(&2, F.Pack, roots)) ++ " rng=" ++ U32.show(rng) ++
      " rounds=" ++ Nat.show(rounds) ++ " per_round=" ++ U32.show(n) ++ " seconds=" ++ Nat.show(seconds))
    +start : Nat <- IO.now()
    +deadline : Nat = Nat.add(start, Nat.mul(seconds, 1000n))
    p : Pass <- m_loop(1000n, cfg, ms, deadline, roots, Pass{PT.Tip{}, [], False{}})
    round_loop(Nat.add(rounds, 2n), cfg, PT.with_width(knobs, last_or(ms, 0n)), last_or(ds, 0n), deadline, 0n, F.Tip{}, p)
    +end : Nat <- IO.now()
    IO.print("PT_END ms=" ++ Nat.show(Nat.sub(end, start)))

def nats_from(value: Maybe<&2, Nat>, rest: Maybe<&2, +List<Nat>>) -> Maybe<&2, +List<Nat>>:
  match value rest:
    case Some{x} Some{xs}: Some{Con{x, xs}}
    case _ _: None{}

def nats(fields: +List<String>) -> Maybe<&2, +List<Nat>>:
  match fields:
    case Nil{}: Some{[]}
    case Con{field, rest}: nats_from(Nat.read(field), nats(rest))

def tree_target(h: Maybe<&2, Nat>, k: Maybe<&2, Nat>, b: Maybe<&2, Nat>) -> Maybe<&2, FP.Target>:
  match h k b:
    case Some{x} Some{y} Some{z}: Some{FP.Target{x, y, z}}
    case _ _ _: None{}

def tree_cfg(target: Maybe<&2, FP.Target>, plan: Maybe<&2, FP.PlanKnobs>, ms: Maybe<&2, +List<Nat>>,
  ds: Maybe<&2, +List<Nat>>, budget: Maybe<&2, Nat>, par: Maybe<&2, Nat>, rounds: Maybe<&2, Nat>, more: Maybe<&2, U32>,
  outdir: String) -> Maybe<&2, TreeCfg>:
  match target plan ms ds budget par rounds more:
    case Some{t} Some{p} Some{+m} Some{d} Some{b} Some{w} Some{r} Some{n}:
      Some{TreeCfg{PT.Knobs{t, p, most_of(m, 0n), 0n, b}, m, d, w, r, n, outdir}}
    case _ _ _ _ _ _ _ _: None{}

def tree_args(cfg: Maybe<&2, TreeCfg>, input: String, need: Maybe<&2, U32>, rng: Maybe<&2, U32>, seconds: Maybe<&2, Nat>) ->
  IO(Unit):
  match cfg need rng seconds:
    case Some{+c} Some{+n} Some{+r} Some{+s}: plan_tree(c, input, n, r, s)
    case _ _ _ _: IO.die(Unit, 2, "invalid plan-tree arguments (MID at most 15; MS and DS comma lists)")

type MidArg is Data:
  MidArg{mid: Nat, inner: F.Limit}

def mid_one(mid: Maybe<&2, Nat>) -> Maybe<&2, MidArg>:
  match mid:
    case Some{m}: Some{MidArg{m, F.Unlimited{}}}
    case None{}: None{}

def mid_two(mid: Maybe<&2, Nat>, inner: Maybe<&2, Nat>) -> Maybe<&2, MidArg>:
  match mid inner:
    case Some{m} Some{i}: Some{MidArg{m, F.AtMost{i}}}
    case _ _: None{}

def mid_fields(fields: List<&2, String>) -> Maybe<&2, MidArg>:
  match fields:
    case [m]: mid_one(Nat.read(m))
    case [m, i]: mid_two(Nat.read(m), Nat.read(i))
    case _: None{}

def mid_read(text: String) -> Maybe<&2, MidArg>:
  mid_fields(String.split(text, '/'))

# BEAM is "B" (one search at beam B) or "wB": iterative widening at beam
# 1, 2, 4, ... up to B, 0 meaning all placements (F.solve).
type BeamArg is Data:
  BeamArg{beam: Nat, widen: Bool}

def beam_value(beam: Maybe<&2, Nat>, widen: Bool) -> Maybe<&2, BeamArg>:
  match beam:
    case Some{b}: Some{BeamArg{b, widen}}
    case None{}: None{}

def beam_of(widen: Bool, text: String) -> Maybe<&2, BeamArg>:
  match widen:
    case True{}: beam_value(Nat.read(String.drop(text, 1n)), True{})
    case False{}: beam_value(Nat.read(text), False{})

def beam_read(+text: String) -> Maybe<&2, BeamArg>:
  beam_of(String.starts_with(text, "w"), text)

def knobs_of(kinds: U32, h: Maybe<&2, Nat>, k: Maybe<&2, Nat>, mid: Maybe<&2, MidArg>, beam: Maybe<&2, BeamArg>,
  budget: Maybe<&2, U32>) -> Maybe<&2, F.Knobs>:
  match h k mid beam budget:
    case Some{a} Some{b} Some{MidArg{+c, i}} Some{BeamArg{d, w}} Some{e}:
      Bool.pick(Maybe<&2, F.Knobs>, Nat.is_le(c, 15n), Some{F.Knobs{a, b, c, d, e, i, w, kinds}}, None{})
    case _ _ _ _ _: None{}

def cfg_of(knobs: Maybe<&2, F.Knobs>, strict: Maybe<&2, U32>, width: Maybe<&2, Nat>, seconds: Maybe<&2, Nat>) -> Maybe<&2, Cfg>:
  match knobs strict width seconds:
    case Some{k} Some{s} Some{w} Some{t}: Some{Cfg{k, s, w, Nat.mul(t, 1000n)}}
    case _ _ _ _: None{}

def walk_args(cfg: Maybe<&2, Cfg>, input: String, output: String) -> IO(Unit):
  match cfg:
    case Some{+c}: walk(c, input, output)
    case None{}: IO.die(Unit, 2, "invalid walk knobs (MID must be at most 15)")

def seed_of(+name: String) -> Maybe<&2, W.Seed>:
  Bool.pick(Maybe<&2, W.Seed>, String.eq(name, "solved"), Some{W.Solved{}},
    Bool.pick(Maybe<&2, W.Seed>, String.eq(name, "all"), Some{W.All{}},
      Bool.pick(Maybe<&2, W.Seed>, String.eq(name, "resume"), Some{W.Resume{}}, None{})))

def prune_args(seed: Maybe<&2, W.Seed>, cfg: Maybe<&2, Cfg>, input: String, output: String, family: String) -> IO(Unit):
  match seed cfg:
    case Some{+s} Some{+c}: prune(s, c, input, output, family)
    case _ _: IO.die(Unit, 2, "invalid prune arguments (SEED solved|all|resume, MID at most 15)")

def sample_args(seed: Maybe<&2, W.Seed>, cfg: Maybe<&2, Cfg>, input: String, need: Maybe<&2, U32>,
  rng: Maybe<&2, U32>) -> IO(Unit):
  match seed cfg need rng:
    case Some{+s} Some{+c} Some{+n} Some{+r}: sample(s, c, input, n, r)
    case _ _ _ _: IO.die(Unit, 2, "invalid sample arguments (SEED solved|all, MID at most 15)")

def shard_args(cfg: Maybe<&2, Cfg>, input: String, output: String, r: Maybe<&2, U32>, m: Maybe<&2, U32>) -> IO(Unit):
  match cfg r m:
    case Some{+c} Some{+a} Some{+b}:
      Bool.pick(IO(Unit), U32.is_lt(a, b), shard(c, input, output, a, b),
        IO.die(Unit, 2, "invalid shard arguments (R < M required)"))
    case _ _ _: IO.die(Unit, 2, "invalid shard arguments (MID at most 15)")

def family_args(cfg: Maybe<&2, Cfg>, input: String, family: String) -> IO(Unit):
  match cfg:
    case Some{+c}: family_of(c, input, family)
    case None{}: IO.die(Unit, 2, "invalid family arguments (MID at most 15)")

def bench_args(cfg: Maybe<&2, Cfg>, input: String, count: Maybe<&2, Nat>) -> IO(Unit):
  match cfg count:
    case Some{+c} Some{+n}: bench(c, input, n)
    case _ _: IO.die(Unit, 2, "invalid bench arguments (MID at most 15)")

def order_of(+name: String) -> Maybe<&2, Bool>:
  Bool.pick(Maybe<&2, Bool>, String.eq(name, "fifo"), Some{False{}},
    Bool.pick(Maybe<&2, Bool>, String.eq(name, "cost"), Some{True{}}, None{}))

def grow_cfg(knobs: Maybe<&2, F.Knobs>, cap: Maybe<&2, Nat>, order: Maybe<&2, Bool>, width: Maybe<&2, Nat>,
  seconds: Maybe<&2, Nat>) -> Maybe<&2, GrowCfg>:
  match knobs cap order width seconds:
    case Some{k} Some{c} Some{o} Some{w} Some{t}: Some{GrowCfg{R.Grow{k, c, o}, w, Nat.mul(t, 1000n)}}
    case _ _ _ _ _: None{}

def grow_args(cfg: Maybe<&2, GrowCfg>, input: String, output: String, family: String) -> IO(Unit):
  match cfg:
    case Some{+c}: grow(c, input, output, family)
    case None{}: IO.die(Unit, 2, "invalid grow arguments (ORDER fifo|cost, MID at most 15)")

def plan_knobs(kinds: U32, mid: Maybe<&2, Nat>, beam: Maybe<&2, Nat>, budget: Maybe<&2, Nat>, lane: Maybe<&2, Nat>) ->
  Maybe<&2, FP.PlanKnobs>:
  match mid beam budget lane:
    case Some{+m} Some{b} Some{u} Some{l}:
      Bool.pick(Maybe<&2, FP.PlanKnobs>, Nat.is_le(m, 15n), Some{FP.PlanKnobs{m, b, u, l, kinds}}, None{})
    case _ _ _ _: None{}

# Without H K every end board is accepted; with them an end board must have
# height <= H and holes <= K.
def plan_goal(kinds: U32, h: Maybe<&2, Nat>, k: Maybe<&2, Nat>) -> Maybe<&2, FP.Goal>:
  match h k:
    case Some{a} Some{b}: Some{FP.Into{F.Knobs{a, b, 15n, 0n, 0, F.Unlimited{}, False{}, kinds}, F.Tip{}}}
    case _ _: None{}

def plan_args(goal: Maybe<&2, FP.Goal>, knobs: Maybe<&2, FP.PlanKnobs>, width: Maybe<&2, Nat>, input: String,
  need: Maybe<&2, U32>, rng: Maybe<&2, U32>) -> IO(Unit):
  match goal knobs width need rng:
    case Some{+g} Some{+k} Some{+w} Some{+n} Some{+r}: plan(g, k, w, input, n, r)
    case _ _ _ _ _: IO.die(Unit, 2, "invalid plan arguments (MID at most 15)")

def grow_plan_cfg(grow: Maybe<&2, GrowCfg>, knobs: Maybe<&2, FP.PlanKnobs>) -> Maybe<&2, PlanGrowCfg>:
  match grow knobs:
    case Some{GrowCfg{g, w, t}} Some{k}: Some{PlanGrowCfg{FP.PlanGrow{g, k}, w, t}}
    case _ _: None{}

def grow_plan_args(cfg: Maybe<&2, PlanGrowCfg>, input: String, output: String, family: String) -> IO(Unit):
  match cfg:
    case Some{+c}: grow_plan(c, input, output, family)
    case None{}: IO.die(Unit, 2, "invalid grow-plan arguments (ORDER fifo|cost, MID at most 15)")

def style_of(+name: String) -> Maybe<&2, Bool>:
  Bool.pick(Maybe<&2, Bool>, String.eq(name, "guided"), Some{True{}},
    Bool.pick(Maybe<&2, Bool>, String.eq(name, "plain"), Some{False{}}, None{}))

def probe_args(grow: Maybe<&2, GrowCfg>, knobs: Maybe<&2, FP.PlanKnobs>, style: Maybe<&2, Bool>, input: String,
  need: Maybe<&2, U32>, rng: Maybe<&2, U32>) -> IO(Unit):
  match grow knobs style need rng:
    case Some{GrowCfg{g, +w, t}} Some{k} Some{s} Some{+n} Some{+r}: probe_run(FG.Guide{g, k, s}, w, input, n, r)
    case _ _ _ _ _: IO.die(Unit, 2, "invalid probe arguments (STYLE guided|plain, MID and PMID at most 15)")

def guided_cfg(grow: Maybe<&2, GrowCfg>, knobs: Maybe<&2, FP.PlanKnobs>) -> Maybe<&2, GuidedCfg>:
  match grow knobs:
    case Some{GrowCfg{g, w, t}} Some{k}: Some{GuidedCfg{FG.Guide{g, k, True{}}, w, t}}
    case _ _: None{}

def grow_guided_args(cfg: Maybe<&2, GuidedCfg>, input: String, output: String, family: String) -> IO(Unit):
  match cfg:
    case Some{+c}: grow_guided(c, input, output, family)
    case None{}: IO.die(Unit, 2, "invalid grow-guided arguments (ORDER fifo|cost, MID and PMID at most 15)")

def table_args(knobs: Maybe<&2, F.Knobs>, width: Maybe<&2, Nat>, roots: String, landing: String, output: String,
  plans: String, mid: Maybe<&2, Nat>) -> IO(Unit):
  match knobs width mid:
    case Some{+k} Some{+w} Some{+m}:
      Bool.pick(IO(Unit), Nat.is_le(m, 15n), table(k, w, roots, landing, output, plans, m),
        IO.die(Unit, 2, "invalid table arguments (PMID at most 15)"))
    case _ _ _: IO.die(Unit, 2, "invalid table arguments (MID at most 15)")

def layer_args(knobs: Maybe<&2, F.Knobs>, cap: Maybe<&2, Nat>, plan: Maybe<&2, FP.PlanKnobs>, tries: Maybe<&2, Nat>,
  width: Maybe<&2, Nat>, seconds: Maybe<&2, Nat>, roots: String, earlier: String, out: String) -> IO(Unit):
  match knobs cap plan tries width seconds:
    case Some{k} Some{c} Some{p} Some{t} Some{w} Some{s}:
      layer_run(LayerCfg{FL.LLayer{k, c, p, t}, w, Nat.mul(s, 1000n)}, roots, earlier, out)
    case _ _ _ _ _ _: IO.die(Unit, 2, "invalid layer arguments (MID and PMID at most 15)")

def dispatch(+kinds: U32, args: +List<String>) -> IO(Unit):
  match args:
    case [exe, "walk", h, k, mid, beam, budget, strict, width, input, output, seconds]:
      walk_args(cfg_of(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        U32.read(strict), Nat.read(width), Nat.read(seconds)), input, output)
    case [exe, "prune", seed, h, k, mid, beam, budget, width, input, output, family, seconds]:
      prune_args(seed_of(seed), cfg_of(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Some{0}, Nat.read(width), Nat.read(seconds)), input, output, family)
    case [exe, "sample", seed, h, k, mid, beam, budget, width, input, need, rng]:
      sample_args(seed_of(seed), cfg_of(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Some{0}, Nat.read(width), Some{0n}), input, U32.read(need), U32.read(rng))
    case [exe, "shard", h, k, mid, beam, budget, width, input, output, r, m]:
      shard_args(cfg_of(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Some{0}, Nat.read(width), Some{0n}), input, output, U32.read(r), U32.read(m))
    case [exe, "family", h, k, mid, beam, budget, input, family]:
      family_args(cfg_of(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Some{0}, Some{1n}, Some{0n}), input, family)
    case [exe, "bench", h, k, mid, beam, budget, strict, width, input, count]:
      bench_args(cfg_of(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        U32.read(strict), Nat.read(width), Some{0n}), input, Nat.read(count))
    case [exe, "grow", h, k, mid, beam, budget, cap, order, width, input, output, family, seconds]:
      grow_args(grow_cfg(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Nat.read(cap), order_of(order), Nat.read(width), Nat.read(seconds)), input, output, family)
    case [exe, "plan", mid, beam, budget, lane, width, input, need, rng]:
      plan_args(Some{FP.Open{}}, plan_knobs(kinds, Nat.read(mid), Nat.read(beam), Nat.read(budget), Nat.read(lane)), Nat.read(width),
        input, U32.read(need), U32.read(rng))
    case [exe, "plan", mid, beam, budget, lane, width, input, need, rng, h, k]:
      plan_args(plan_goal(kinds, Nat.read(h), Nat.read(k)), plan_knobs(kinds, Nat.read(mid), Nat.read(beam), Nat.read(budget), Nat.read(lane)), Nat.read(width), input,
        U32.read(need), U32.read(rng))
    case [exe, "grow-plan", h, k, +mid, beam, budget, cap, order, width, input, output, family, seconds, pbeam, pbudget, lane]:
      grow_plan_args(grow_plan_cfg(grow_cfg(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Nat.read(cap), order_of(order), Nat.read(width), Nat.read(seconds)),
        plan_knobs(kinds, Nat.read(mid), Nat.read(pbeam), Nat.read(pbudget), Nat.read(lane))), input, output, family)
    case [exe, "probe", h, k, mid, beam, budget, cap, pmid, pbeam, pbudget, lane, width, input, need, rng, style]:
      probe_args(grow_cfg(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Nat.read(cap), Some{False{}}, Nat.read(width), Some{0n}),
        plan_knobs(kinds, Nat.read(pmid), Nat.read(pbeam), Nat.read(pbudget), Nat.read(lane)), style_of(style), input,
        U32.read(need), U32.read(rng))
    case [exe, "grow-guided", h, k, mid, beam, budget, cap, order, width, input, output, family, seconds, pmid, pbeam, pbudget, lane]:
      grow_guided_args(guided_cfg(grow_cfg(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)),
        Nat.read(cap), order_of(order), Nat.read(width), Nat.read(seconds)),
        plan_knobs(kinds, Nat.read(pmid), Nat.read(pbeam), Nat.read(pbudget), Nat.read(lane))), input, output, family)
    case [exe, "table", h, k, mid, beam, budget, width, roots, landing, output]:
      table_args(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)), Nat.read(width),
        roots, landing, output, "-", Some{15n})
    case [exe, "table", h, k, mid, beam, budget, width, roots, landing, output, plans, pmid]:
      table_args(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)), Nat.read(width),
        roots, landing, output, plans, Nat.read(pmid))
    case [exe, "layer", h, k, mid, beam, budget, cap, pmid, pbeam, pbudget, lane, tries, width, roots, earlier, out, seconds]:
      layer_args(knobs_of(kinds, Nat.read(h), Nat.read(k), mid_read(mid), beam_read(beam), U32.read(budget)), Nat.read(cap),
        plan_knobs(kinds, Nat.read(pmid), Nat.read(pbeam), Nat.read(pbudget), Nat.read(lane)), Nat.read(tries), Nat.read(width),
        Nat.read(seconds), roots, earlier, out)
    case [exe, "plan-tree", th, tk, tb, mid, pbeam, pbudget, lane, ms, ds, budget, width, input, need, rng, rounds, more, seconds, outdir]:
      tree_args(tree_cfg(tree_target(Nat.read(th), Nat.read(tk), Nat.read(tb)),
        plan_knobs(kinds, Nat.read(mid), Nat.read(pbeam), Nat.read(pbudget), Nat.read(lane)), nats(String.split(ms, ',')),
        nats(String.split(ds, ',')), Nat.read(budget), Nat.read(width), Nat.read(rounds), U32.read(more), outdir), input,
        U32.read(need), U32.read(rng), Nat.read(seconds))
    case _:
      IO.die(Unit, 2, "usage: family-search walk H K MID BEAM BUDGET STRICT WIDTH IN OUT SECONDS | prune SEED H K MID BEAM BUDGET WIDTH IN OUT FAMILY SECONDS | sample SEED H K MID BEAM BUDGET WIDTH IN N RNG | shard H K MID BEAM BUDGET WIDTH IN OUT R M | family H K MID BEAM BUDGET IN FAMILY | bench H K MID BEAM BUDGET STRICT WIDTH IN COUNT | grow H K MID BEAM BUDGET CAP ORDER WIDTH IN OUT FAMILY SECONDS | plan MID BEAM BUDGET LANE WIDTH IN N RNG [H K] | grow-plan H K MID BEAM BUDGET CAP ORDER WIDTH IN OUT FAMILY SECONDS PBEAM PBUDGET LANE | probe H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE WIDTH IN N RNG guided|plain | grow-guided H K MID BEAM BUDGET CAP ORDER WIDTH IN OUT FAMILY SECONDS PMID PBEAM PBUDGET LANE | table H K MID BEAM BUDGET WIDTH ROOTS LANDING OUT [PLANS PMID] | layer H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE TRIES WIDTH ROOTS EARLIER OUTDIR SECONDS | plan-tree TH TK TB MID PBEAM PBUDGET LANE MS DS BUDGET WIDTH IN N RNG ROUNDS RN SECONDS OUTDIR")

def copy(args: List<String>) -> +List<String>:
  match args:
    case Nil{}: []
    case Con{head, tail}: Con{head, copy(tail)}

# FAMILY_KINDS: the piece set of every bag as a 7-bit G.piece_mask set
# (O 1, I 2, S 4, Z 8, T 16, L 32, J 64), default 127, the standard 7-bag.
# Below 127 every mode searches the sub-bag game of that set (F.draw_sub).
def kinds_valid(+kinds: U32) -> Bool:
  Bool.and(U32.is_lt(0, kinds), U32.is_le(kinds, 127))

def kinds_read(value: Result<&1, &1, U32 & String, String>) -> Maybe<&2, U32>:
  match value:
    case Fail{e}: Some{127}
    case Done{text}: U32.read(text)

def with_kinds(kinds: Maybe<&2, U32>, args: +List<String>) -> IO(Unit):
  match kinds:
    case Some{+k}: Bool.pick(IO(Unit), kinds_valid(k), dispatch(k, args), IO.die(Unit, 2, "FAMILY_KINDS must be 1 to 127"))
    case None{}: IO.die(Unit, 2, "FAMILY_KINDS must be a number from 1 to 127")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    env : Result<&1, &1, U32 & String, String> <- IO.get_env("FAMILY_KINDS")
    with_kinds(kinds_read(env), copy(args))
