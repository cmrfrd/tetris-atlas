# Diagnostic-only native driver. The performance runner builds a different entry.
import Base
import ./Tetris/Game.bend as G
import ./Tetris/ReturnSearch.bend as S
import ./Tetris/ReturnDiagnostics.bend as D
import ./Tetris/ReturnSchedule.bend as Q
import ./Tetris/Return.bend as R
import ./RunReturnSearch.bend as Fast

type Clock is Data:
  Clock{root: Nat, beam: Nat, began: Nat, tick: Nat, histogram_due: Bool}

type Slot is Type:
  Slot{lane: D.Lane, ended: Nat, sampled: Bool}
  Ranked{jobs: List<Slot>, active: Nat}
  Joined{answer: S.Answer, ended: Nat}

def Round() -> Type:
  List<Slot>

type Readout is Type:
  Readout{slot: Slot, answer: Maybe<&2, S.Answer>, ended: Nat}

def label(reason: Nat) -> String:
  match reason:
    case 0n: "visited"
    case 1n: "expanded"
    case 2n: "low_return"
    case 3n: "fuel"
    case 4n: "horizon"
    case 5n: "no_placement"
    case 6n: "beam_failed"
    case 7n: "draw_failed"
    case 8n: "scanned_turns"
    case 9n: "completed_placements"
    case 10n: "rank_skipped"
    case _: "row_deficit"

def histogram_line(+index: Nat, count: Nat) -> String:
  match count:
    case 0n: ""
    case 1n+more: " " ++ Nat.show(Nat.div(index, 128n)) ++ "/" ++
      Nat.show(Nat.mod(Nat.div(index, 16n), 8n)) ++ "/" ++ label(Nat.mod(index, 16n)) ++ "=" ++ Nat.show(1n+more)

def bins_next(index: Nat, text: String, read: Array<Nat> & Nat,
  onward: Array<Nat> -> String -> Array<Nat> & String) -> Array<Nat> & String:
  (table, count) = read
  onward(table)(text ++ histogram_line(index, count))

def bins_go(bins: Nat, +index: Nat, table: Array<Nat>, text: String) -> Array<Nat> & String:
  match bins:
    case 0n: (table, text)
    case 1n+more: bins_next(index, text, Array.get(Nat, table, U32.from_nat(index)),
      updated => line => bins_go(more, 1n+index, updated, line))

def status(answer: Maybe<&2, S.Answer>) -> String:
  match answer:
    case None{}: "open"
    case Some{S.Edge{edge}}: "solved"
    case Some{S.Tree{tree}}: "solved"
    case Some{S.Missing{}}: "unknown"

def end_at(answer: Maybe<&2, S.Answer>, +tick: Nat) -> Nat:
  match answer:
    case None{}: 0n
    case Some{value}: tick

def optional_nat(value: Maybe<&2, Nat>) -> String:
  match value:
    case None{}: "none"
    case Some{n}: Nat.show(n)

def compare_sample(+beam: Nat, +sample: D.Sample) -> String:
  D.Sample{+fuel, +turn, +piece, +left} = sample
  " replay_fuel=" ++ Nat.show(fuel) ++ " narrow_width=" ++ Nat.show(beam) ++ " wide_width=8" ++
    " narrow_rank=" ++ optional_nat(D.probe_rank(beam, S.search_placements_at(left, beam, turn, piece), fuel, left, 1n)) ++
    " wide_rank=" ++ optional_nat(D.wider(sample))

def sample_width(wider: Bool, beam: Nat, root: Nat, tick: Nat, lane: String, sample: D.Sample) -> IO(Bool):
  match wider:
    case False{}: IO.pure(Bool, True{})
    case True{}:
      do IO<Bool>:
        IO.print_err("diag_beam root=" ++ Nat.show(root) ++ " lane=" ++ lane ++ " tick_ms=" ++
          Nat.show(tick) ++ compare_sample(beam, sample))
        return True{}

def emit_sample(sampled: Bool, +beam: Nat, root: Nat, tick: Nat, lane: String,
  sample: Maybe<&2, D.Sample>) -> IO(Bool):
  match sampled beam sample:
    case False{} 1n+room Some{value}:
      sample_width(Nat.is_lt(1n+room, 8n), 1n+room, root, tick, lane, value)
    case _ _ _: IO.pure(Bool, sampled)

def emit_histogram(name: String, root: Nat, tick: Nat, result: Array<Nat> & String) -> IO(Array<Nat>):
  (table, text) = result
  do IO<Array<Nat>>:
    IO.print_err("diag_hist root=" ++ Nat.show(root) ++ " lane=" ++ name ++ " tick_ms=" ++ Nat.show(tick) ++ text)
    return table

def report_histogram(emit: Bool, name: String, root: Nat, tick: Nat, table: Array<Nat>) -> IO(Array<Nat>):
  match emit:
    case False{}: IO.pure(Array<Nat>, table)
    case True{}: emit_histogram(name, root, tick, bins_go(Nat.mul(1n+S.bag_cap(), 128n), 0n, table, ""))

def details(+name: String, clock: Clock, +machine: D.Machine, +answer: Maybe<&2, S.Answer>,
  +ended: Nat, sampled: Bool, metrics: D.Metrics) -> IO(Readout):
  Clock{+root, beam, began, +tick, due} = clock
  D.Metrics{+counts, +funnel, histogram, +sample} = metrics
  D.Counts{visited, +expanded, tried, deepest, boundaries, returns, completed} = counts
  D.Funnel{generated, in_band, distinct, retained} = funnel
  +elapsed = Nat.sub(tick, began)
  do IO<Readout>:
    IO.print_err("diag_lane root=" ++ Nat.show(root) ++ " lane=" ++ name ++ " status=" ++ status(answer) ++
      " tick_ms=" ++ Nat.show(tick) ++ " end_ms=" ++ Nat.show(ended) ++ " elapsed_ms=" ++ Nat.show(elapsed) ++
      " fuel_left=" ++ optional_nat(D.fuel_left(machine)) ++
      " visited=" ++ Nat.show(visited) ++ " expanded=" ++ Nat.show(expanded) ++
      " nodes_per_sec_mean=" ++ Nat.show(Nat.div(Nat.mul(1000n, expanded), Nat.max(1n, elapsed))) ++
      " generated=" ++ Nat.show(generated) ++ " in_band=" ++ Nat.show(in_band) ++
      " distinct=" ++ Nat.show(distinct) ++ " retained=" ++ Nat.show(retained) ++ " tried=" ++ Nat.show(tried) ++
      " deepest_bag=" ++ Nat.show(deepest) ++ " boundaries=" ++ Nat.show(boundaries) ++
      " low_returns=" ++ Nat.show(returns) ++ " completed_placements=" ++ Nat.show(completed))
    table : Array<Nat> <- report_histogram(Bool.or(due, Nat.is_lt(0n, ended)), name, root, tick, histogram)
    seen : Bool <- emit_sample(sampled, beam, root, tick, name, sample)
    return Readout{Slot{D.Lane{machine, D.Metrics{counts, funnel, table, sample}}, ended, seen}, answer, ended}

def inspect(emit: Bool, name: String, clock: Clock, machine: D.Machine,
  answer: Maybe<&2, S.Answer>, +ended: Nat, sampled: Bool, metrics: D.Metrics) -> IO(Readout):
  match emit:
    case True{}: details(name, clock, machine, answer, ended, sampled, metrics)
    case False{}: IO.pure(Readout, Readout{Slot{D.Lane{machine, metrics}, ended, sampled}, answer, ended})

def read_single(periodic: Bool, name: String, +clock: Clock, lane: D.Lane, ended: Nat, sampled: Bool) -> IO(Readout):
  match clock lane ended:
    case Clock{root, beam, began, +tick, due} D.Lane{+machine, metrics} 0n:
      +answer = D.result(machine)
      +done = end_at(answer, tick)
      inspect(Bool.or(periodic, Nat.is_lt(0n, done)), name, clock, machine, answer, done, sampled, metrics)
    case _ D.Lane{+machine, metrics} 1n+ +end:
      IO.pure(Readout, Readout{Slot{D.Lane{machine, metrics}, 1n+end, sampled}, D.result(machine), 1n+end})

type JobReports is Type:
  JobReports{jobs: Round(), answers: +List<Maybe<&2, S.Answer>>}

def report_job(readout: Readout, more: JobReports) -> JobReports:
  Readout{slot, answer, ended} = readout
  JobReports{rest, answers} = more
  JobReports{Con{slot, rest}, Con{answer, answers}}

def read_jobs(jobs: Round(), +periodic: Bool, +name: String, +clock: Clock, +rank: Nat) -> IO(JobReports):
  match jobs:
    case Nil{}: IO.pure(JobReports, JobReports{[], []})
    case Con{Slot{lane, ended, sampled}, rest}:
      do IO<JobReports>:
        current : Readout <- read_single(periodic, name ++ "." ++ Nat.show(rank), clock, lane, ended, sampled)
        more : JobReports <- read_jobs(rest, periodic, name, clock, 1n+rank)
        return report_job(current, more)
    case Con{slot, rest}: IO.die(JobReports, 2, "expected an opening job")

def count_witnesses(reports: +List<Maybe<&2, S.Answer>>) -> Nat:
  match reports:
    case Nil{}: 0n
    case Con{Some{S.Edge{edge}}, rest}: 1n+count_witnesses(rest)
    case Con{head, rest}: count_witnesses(rest)

def joined(answer: Maybe<&2, S.Answer>, jobs: Round(), open: Nat, +tick: Nat) -> Readout:
  match answer:
    case None{}: Readout{Ranked{jobs, open}, None{}, 0n}
    case Some{+result}: Readout{Joined{result, tick}, Some{result}, tick}

def opening_report(emit: Bool, root: Nat, +tick: Nat, name: String, +open: Nat, +solved: Nat, +total: Nat,
  +answer: Maybe<&2, S.Answer>, readout: Readout) -> IO(Readout):
  match emit:
    case False{}: IO.pure(Readout, readout)
    case True{}:
      +finished = Nat.is_lt(0n, end_at(answer, tick))
      do IO<Readout>:
        IO.print_err("diag_openings root=" ++ Nat.show(root) ++ " lane=" ++ name ++ " tick_ms=" ++ Nat.show(tick) ++
          " total=" ++ Nat.show(total) ++ " open=" ++ Nat.show(Bool.pick(Nat, finished, 0n, open)) ++
          " discarded=" ++ Nat.show(Bool.pick(Nat, finished, open, 0n)) ++ " witnesses=" ++ Nat.show(solved) ++
          " exhausted=" ++ Nat.show(Nat.sub(total, Nat.add(open, solved))) ++ " status=" ++ status(answer))
        return readout

def combine_jobs(periodic: Bool, name: String, clock: Clock, reported: JobReports) -> IO(Readout):
  Clock{root, beam, began, +tick, due} = clock
  JobReports{jobs, +answers} = reported
  +open = Q.open_tasks(answers)
  +result = Q.ordered(answers)
  opening_report(Bool.or(periodic, Nat.is_lt(0n, end_at(result, tick))), root, tick, name,
    open, count_witnesses(answers), List.length(&2, Maybe<&2, S.Answer>, answers), result,
    joined(result, jobs, open, tick))

def read_lane(+periodic: Bool, +name: String, +clock: Clock, slot: Slot) -> IO(Readout):
  match slot:
    case Slot{lane, ended, sampled}: read_single(periodic, name, clock, lane, ended, sampled)
    case Joined{+answer, +ended}: IO.pure(Readout, Readout{Joined{answer, ended}, Some{answer}, ended})
    case Ranked{jobs, active}:
      do IO<Readout>:
        reported : JobReports <- read_jobs(jobs, periodic, name, clock, 1n)
        combine_jobs(periodic, name, clock, reported)

def advance_jobs(jobs: Round(), +beam: Nat, +lead: Nat, +follow: Nat, +first: Bool) -> Round():
  match jobs:
    case Nil{}: []
    case Con{Slot{lane, 0n, sampled}, rest}:
      Con{Slot{D.advance(Bool.pick(Nat, first, lead, follow), beam, lane), 0n, sampled},
        advance_jobs(rest, beam, lead, follow, False{})}
    case Con{slot, rest}: Con{slot, advance_jobs(rest, beam, lead, follow, first)}

def slice(beam: Nat, slot: Slot) -> Slot:
  match slot:
    case Slot{lane, 0n, sampled}: Slot{D.advance(32768n, beam, lane), 0n, sampled}
    case Slot{lane, 1n+end, sampled}: Slot{lane, 1n+end, sampled}
    case Ranked{jobs, +active}: Ranked{advance_jobs(jobs, beam, Q.primary(active), Q.secondary(active), True{}), active}
    case Joined{answer, ended}: Joined{answer, ended}

def slice_one(beam: Nat, slot: Slot) -> Round():
  [slice(beam, slot)]

def push_cut(head: Slot, pair: Round() & Round()) -> Round() & Round():
  (prefix, suffix) = pair
  (Con{head, prefix}, suffix)

def cut(count: Nat, round: Round()) -> Round() & Round():
  match count round:
    case 0n _: ([], round)
    case 1n+more Nil{}: ([], [])
    case 1n+more Con{slot, rest}: push_cut(slot, cut(more, rest))

def slice_pair(+beam: Nat, round: Round()) -> Round():
  match round:
    case [a,b]:
      left right = slice_one(beam, a) slice_one(beam, b)
      List.append(&1, Slot, left, right)
    case [only]: slice_one(beam, only)
    case _: round

def slice_group(+beam: Nat, pair: Round() & Round()) -> Round():
  (left, right) = pair
  a b = slice_pair(beam, left) slice_pair(beam, right)
  List.append(&1, Slot, a, b)

def slice_half(beam: Nat, round: Round()) -> Round():
  slice_group(beam, cut(2n, round))

def slice_halves(+beam: Nat, pair: Round() & Round()) -> Round():
  (left, right) = pair
  a b = slice_half(beam, left) slice_half(beam, right)
  List.append(&1, Slot, a, b)

def parallel_slice(beam: Nat, round: Round()) -> Round():
  slice_halves(beam, cut(4n, round))

type Snapshot is Type:
  Snapshot{round: Round(), answer: Maybe<&2, S.Answer>, open: Nat, solved: Nat, first: Nat, last: Nat}

def all_answers(answers: +List<Maybe<&2, S.Answer>>) -> Maybe<&2, S.Answer>:
  match answers:
    case [Some{g},Some{f},Some{e},Some{d},Some{c},Some{b},Some{a}]:
      Some{S.assemble(a,b,c,d,e,f,g)}
    case _: None{}

def earlier(+first: Nat, +last: Nat) -> Nat:
  match first last:
    case 0n _: last
    case _ 0n: first
    case _ _: Nat.min(first, last)

def update_readout(readout: Readout, prior: Round(), answers: +List<Maybe<&2, S.Answer>>,
  first: Nat, last: Nat, onward: Round() -> +List<Maybe<&2, S.Answer>> -> Nat -> Nat -> IO(Snapshot)) -> IO(Snapshot):
  Readout{slot, answer, +end} = readout
  onward(Con{slot, prior})(Con{answer, answers})(earlier(first, end))(Nat.max(last, end))

def read_round(names: +List<String>, +emit: Bool, +clock: Clock, round: Round(),
  prior: Round(), +answers: +List<Maybe<&2, S.Answer>>, first: Nat, last: Nat) -> IO(Snapshot):
  match names round:
    case Con{name, rest} Con{slot, lanes}:
      do IO<Snapshot>:
        readout : Readout <- read_lane(emit, name, clock, slot)
        next : Snapshot <- update_readout(readout, prior, answers, first, last,
          slots => reports => early => late => read_round(rest, emit, clock, lanes, slots, reports, early, late))
        return next
    case _ _:
      IO.pure(Snapshot, Snapshot{List.reverse(&1, Slot, prior),
        all_answers(answers), Q.open_tasks(answers), count_witnesses(answers), first, last})

def report_root(emit: Bool, root: Nat, +tick: Nat, last_report: Nat, open: Nat,
  solved_count: Nat, +first: Nat, +last: Nat) -> IO(Nat):
  match emit:
    case False{}: IO.pure(Nat, last_report)
    case True{}:
      do IO<Nat>:
        IO.print_err("diag_draws root=" ++ Nat.show(root) ++ " tick_ms=" ++ Nat.show(tick) ++
          " open=" ++ Nat.show(open) ++ " solved=" ++ Nat.show(solved_count) ++
          " first_end_ms=" ++ Nat.show(first) ++ " last_end_ms=" ++ Nat.show(last) ++
          " completion_spread_ms=" ++ Nat.show(Nat.sub(last, first)))
        return tick

def continue_round(+root: Nat, +tick: Nat, last_report: Nat, +emit: Bool,
  snap: Snapshot, again: Nat -> Round() -> IO(S.Answer)) -> IO(S.Answer):
  Snapshot{round, answer, open, solved_count, first, last} = snap
  match answer:
    case Some{result}:
      do IO<S.Answer>:
        stamp : Nat <- report_root(True{}, root, tick, last_report, open, solved_count, first, last)
        return result
    case None{}:
      do IO<S.Answer>:
        stamp : Nat <- report_root(emit, root, tick, last_report, open, solved_count, first, last)
        next : S.Answer <- again(stamp)(round)
        return next

def rounds(limit: Nat, +root: Nat, +beam: Nat, +began: Nat, +last_report: Nat,
  +last_histogram: Nat, round: Round()) -> IO(S.Answer):
  match limit:
    case 0n: IO.pure(S.Answer, S.Missing{})
    case 1n+more:
      do IO<S.Answer>:
        next : Round() = parallel_slice(beam, round)
        +tick : Nat <- IO.now()
        +due : Bool = Nat.is_le(30000n, Nat.sub(tick, last_histogram))
        +emit : Bool = Bool.or(due, Nat.is_le(2000n, Nat.sub(tick, last_report)))
        +histogram_stamp : Nat = Bool.pick(Nat, due, tick, last_histogram)
        snap : Snapshot <- read_round(["O","I","S","Z","T","L","J"], emit,
          Clock{root, beam, began, tick, due}, next, [], [], 0n, 0n)
        result : S.Answer <- continue_round(root, tick, last_report, emit, snap,
          stamp => upcoming => rounds(more, root, beam, began, stamp, histogram_stamp, upcoming))
        return result

def start(+fuel: Nat, +board: G.Board, piece: G.Piece) -> Slot:
  Slot{D.opening(piece, fuel, G.State{board, 0}), 0n, False{}}

def job_slots(+position: D.Position, jobs: +List<Q.Job>) -> Round():
  match jobs:
    case Nil{}: []
    case Con{job, rest}: Con{Slot{D.fresh(Q.seed(position, job)), 0n, True{}}, job_slots(position, rest)}

def from_plan(plan: Q.Plan) -> Slot:
  match plan:
    case Q.Immediate{answer}: Slot{D.fresh(D.Finished{answer}), 0n, True{}}
    case Q.Ranked{position, +jobs}: Ranked{job_slots(position, jobs), List.length(&2, Q.Job, jobs)}

def opening_slot(fair: Bool, fuel: Nat, beam: Nat, board: G.Board, piece: G.Piece) -> Slot:
  match fair:
    case False{}: start(fuel, board, piece)
    case True{}: from_plan(Q.plan(fuel, beam, piece, G.State{board, 0}))

def root_search(+fair: Bool, +fuel: Nat, +beam: Nat, root: Nat, +board: G.Board) -> IO(S.Answer):
  do IO<S.Answer>:
    +began : Nat <- IO.now()
    result : S.Answer <- rounds(4294967295n, root, beam, began, began, began,
      [opening_slot(fair, fuel, beam, board, G.O{}), opening_slot(fair, fuel, beam, board, G.I{}),
        opening_slot(fair, fuel, beam, board, G.S{}), opening_slot(fair, fuel, beam, board, G.Z{}),
        opening_slot(fair, fuel, beam, board, G.T{}), opening_slot(fair, fuel, beam, board, G.L{}),
        opening_slot(fair, fuel, beam, board, G.J{})])
    return result

def roots(limit: Nat, +fair: Bool, +beam: Nat, +fuel: Nat, +solved_count: Nat, action: Fast.AfterRoot) -> IO(S.Closure):
  match limit action:
    case _ Fast.Stop{result}: IO.pure(S.Closure, result)
    case _ Fast.ContinueRoots{S.Discovery{known, Nil{}}, done}: IO.pure(S.Closure, S.Candidate{done})
    case 0n _: IO.pure(S.Closure, S.Unknown{})
    case 1n+more Fast.ContinueRoots{S.Discovery{+known, Con{+board, +pending}}, done}:
      do IO<S.Closure>:
        IO.print_err("diag_root root=" ++ Nat.show(1n+solved_count) ++ " solved_roots=" ++ Nat.show(solved_count) ++
          " discovered_roots=" ++ Nat.show(List.length(&2, G.Board, known)) ++
          " pending_roots=" ++ Nat.show(1n+List.length(&2, G.Board, pending)) ++ " draws_open=7")
        answer : S.Answer <- root_search(fair, fuel, beam, 1n+solved_count, board)
        result : S.Closure <- roots(more, fair, beam, fuel, 1n+solved_count,
          Fast.keep_root(board, answer, S.Discovery{known,pending}, done))
        return result

def run(+fair: Bool, config: Fast.Config) -> IO(Unit):
  Fast.Config{+fuel, +beam} = config
  do IO<Unit>:
    IO.print_err("diag_begin fuel=" ++ Nat.show(fuel) ++ " beam=" ++ Nat.show(beam) ++
      " bag_cap=" ++ Nat.show(S.bag_cap()) ++ " placement_cap=" ++ Nat.show(S.placement_cap()) ++
      " slice_steps=32768 opening_schedule=" ++ Bool.pick(String, fair, "fair", "ordered"))
    result : S.Closure <- roots(1365n, fair, beam, fuel, 0n,
      Fast.ContinueRoots{S.Discovery{[G.empty()], [G.empty()]}, []})
    IO.print(Fast.result_text(result))

def profile_continue(outcome: Readout, emit: Bool, tick: Nat, stamp: Nat,
  again: Nat -> Slot -> IO(Unit)) -> IO(Unit):
  Readout{slot, answer, ended} = outcome
  match answer:
    case Some{value}: IO.print("diag_lane_result status=" ++ status(Some{value}))
    case None{}: again(Bool.pick(Nat, emit, tick, stamp))(slot)

def profile_step(+beam: Nat, +name: String, +began: Nat, +stamp: Nat, slot: Slot,
  again: Nat -> Slot -> IO(Unit)) -> IO(Unit):
  do IO<Unit>:
    next : Slot = slice(beam, slot)
    +tick : Nat <- IO.now()
    +emit : Bool = Nat.is_le(2000n, Nat.sub(tick, stamp))
    outcome : Readout <- read_lane(emit, name, Clock{1n, beam, began, tick, False{}}, next)
    profile_continue(outcome, emit, tick, stamp, again)

def profile_loop(reports: Nat, +beam: Nat, +name: String, +began: Nat, stamp: Nat, slot: Slot) -> IO(Unit):
  match reports:
    case 0n: IO.print("diag_lane_limit")
    case 1n+more: profile_step(beam, name, began, stamp, slot,
      next => lane => profile_loop(more, beam, name, began, next, lane))

def profile(fuel: Nat, beam: Nat, piece: G.Piece, name: String) -> IO(Unit):
  do IO<Unit>:
    +began : Nat <- IO.now()
    profile_loop(4294967295n, beam, name, began, began, start(fuel, G.empty(), piece))

def choose_lane(config: Fast.Config, lane: Maybe<&2, Nat>) -> IO(Unit):
  match config lane:
    case Fast.Config{fuel, beam} Some{1n}: profile(fuel, beam, G.O{}, "O")
    case Fast.Config{fuel, beam} Some{2n}: profile(fuel, beam, G.I{}, "I")
    case Fast.Config{fuel, beam} Some{3n}: profile(fuel, beam, G.S{}, "S")
    case Fast.Config{fuel, beam} Some{4n}: profile(fuel, beam, G.Z{}, "Z")
    case Fast.Config{fuel, beam} Some{5n}: profile(fuel, beam, G.T{}, "T")
    case Fast.Config{fuel, beam} Some{6n}: profile(fuel, beam, G.L{}, "L")
    case Fast.Config{fuel, beam} Some{7n}: profile(fuel, beam, G.J{}, "J")
    case _ _: IO.die(Unit, 2, "lane must be 1..7 (O I S Z T L J)")

def extra_mode(fair: Bool, config: Fast.Config, token: String) -> IO(Unit):
  match fair:
    case True{}: run(True{}, config)
    case False{}: choose_lane(config, Nat.read(token))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{program, Con{fuel, Con{beam, Con{+extra, Nil{}}}}}:
      do IO<Unit>:
        config : Fast.Config <- Fast.parsed(Nat.read(fuel), Nat.read(beam))
        extra_mode(String.eq(extra, "fair"), config, extra)
    case _:
      do IO<Unit>:
        config : Fast.Config <- Fast.arguments(args)
        run(False{}, config)

def main() -> IO(Unit):
  do IO<Unit>:
    argv : List<String> <- IO.args()
    dispatch(argv)
