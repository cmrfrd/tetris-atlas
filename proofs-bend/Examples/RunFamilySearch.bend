# Native entry for the closed-family producer (walk and prune).
#
#   walk   H K MID BEAM BUDGET STRICT WIDTH IN OUT SECONDS
#   prune  SEED H K MID BEAM BUDGET WIDTH IN OUT FAMILY SECONDS
#   sample SEED H K MID BEAM BUDGET WIDTH IN N RNG
#   bench  H K MID BEAM BUDGET STRICT WIDTH IN COUNT
#
# H, K: acceptance height and holes for new boundary boards (walk).
# MID: highest board entered inside a bag (<= 15). BEAM: placements tried
# per piece before the last one (0 = all). BUDGET: memo misses per root
# search. STRICT: budget of the Known-only first search (0 skips it).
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
# walk status. bench: the walk's two searches on the first COUNT pending
# boards of IN against its fixed set; prints plays/s and roots/s.
#
# All of these are search knobs. Every printed verdict is a producer claim
# that Examples/RunFamilyReplay.bend must confirm from the game alone.

import Base
import ../Tetris/Game.bend as G
import ../Tetris/FamilySearch.bend as F
import ../Tetris/FamilyWalk.bend as W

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

def knob_text(knobs: F.Knobs) -> String:
  F.Knobs{height, holes, mid, beam, budget} = knobs
  "height<=" ++ Nat.show(height) ++ " holes<=" ++ Nat.show(holes) ++ " mid<=" ++ Nat.show(mid) ++
    " beam=" ++ Nat.show(beam) ++ " budget=" ++ U32.show(budget)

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
    case F.Unknown{nodes, plays, lost}: "entry=UNKNOWN"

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

# ---------------------------------------------------------------- sample, bench

def tally_text(tally: W.Tally) -> String:
  W.Tally{n1, w1, n2, w2, n3, w3, strict, leaves, plays, nodes} = tally
  "pending=" ++ U32.show(w1) ++ "/" ++ U32.show(n1) ++ " solved=" ++ U32.show(w2) ++ "/" ++ U32.show(n2) ++
    " unsolved=" ++ U32.show(w3) ++ "/" ++ U32.show(n3) ++ " won_known_leaves=" ++ U32.show(strict) ++
    " leaves=" ++ Nat.show(leaves) ++ " plays=" ++ Nat.show(plays) ++ " nodes=" ++ Nat.show(nodes)

def zero_tally() -> W.Tally:
  W.Tally{0, 0, 0, 0, 0, 0, 0, 0n, 0n, 0n}

def rate(+count: Nat, +ms: Nat) -> String:
  Nat.show(Nat.div(Nat.mul(count, 1000n), Nat.max(ms, 1n)))

def timed(+label: String, +start: Nat, tally: W.Tally) -> IO(Unit):
  W.Tally{+n1, w1, +n2, w2, +n3, w3, strict, leaves, +plays, nodes} = tally
  +roots = U32.to_nat((n1 + (n2 + n3 : U32) : U32))
  do IO<Unit>:
    IO.print(label ++ " " ++ tally_text(W.Tally{n1, w1, n2, w2, n3, w3, strict, leaves, plays, nodes}))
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

# ---------------------------------------------------------------- arguments

def knobs_of(h: Maybe<&2, Nat>, k: Maybe<&2, Nat>, mid: Maybe<&2, Nat>, beam: Maybe<&2, Nat>,
  budget: Maybe<&2, U32>) -> Maybe<&2, F.Knobs>:
  match h k mid beam budget:
    case Some{a} Some{b} Some{+c} Some{d} Some{e}:
      Bool.pick(Maybe<&2, F.Knobs>, Nat.is_le(c, 15n), Some{F.Knobs{a, b, c, d, e}}, None{})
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

def bench_args(cfg: Maybe<&2, Cfg>, input: String, count: Maybe<&2, Nat>) -> IO(Unit):
  match cfg count:
    case Some{+c} Some{+n}: bench(c, input, n)
    case _ _: IO.die(Unit, 2, "invalid bench arguments (MID at most 15)")

def dispatch(args: +List<String>) -> IO(Unit):
  match args:
    case [exe, "walk", h, k, mid, beam, budget, strict, width, input, output, seconds]:
      walk_args(cfg_of(knobs_of(Nat.read(h), Nat.read(k), Nat.read(mid), Nat.read(beam), U32.read(budget)),
        U32.read(strict), Nat.read(width), Nat.read(seconds)), input, output)
    case [exe, "prune", seed, h, k, mid, beam, budget, width, input, output, family, seconds]:
      prune_args(seed_of(seed), cfg_of(knobs_of(Nat.read(h), Nat.read(k), Nat.read(mid), Nat.read(beam), U32.read(budget)),
        Some{0}, Nat.read(width), Nat.read(seconds)), input, output, family)
    case [exe, "sample", seed, h, k, mid, beam, budget, width, input, need, rng]:
      sample_args(seed_of(seed), cfg_of(knobs_of(Nat.read(h), Nat.read(k), Nat.read(mid), Nat.read(beam), U32.read(budget)),
        Some{0}, Nat.read(width), Some{0n}), input, U32.read(need), U32.read(rng))
    case [exe, "bench", h, k, mid, beam, budget, strict, width, input, count]:
      bench_args(cfg_of(knobs_of(Nat.read(h), Nat.read(k), Nat.read(mid), Nat.read(beam), U32.read(budget)),
        U32.read(strict), Nat.read(width), Some{0n}), input, Nat.read(count))
    case _:
      IO.die(Unit, 2, "usage: family-search walk H K MID BEAM BUDGET STRICT WIDTH IN OUT SECONDS | prune SEED H K MID BEAM BUDGET WIDTH IN OUT FAMILY SECONDS | sample SEED H K MID BEAM BUDGET WIDTH IN N RNG | bench H K MID BEAM BUDGET STRICT WIDTH IN COUNT")

def copy(args: List<String>) -> +List<String>:
  match args:
    case Nil{}: []
    case Con{head, tail}: Con{head, copy(tail)}

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(copy(args))
