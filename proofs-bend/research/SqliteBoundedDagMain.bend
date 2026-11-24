# Native IO only: positive-length bounded SQL returns. Exact runners stay unchanged.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ./NativeSearch.bend as S
import ./NativeIO.bend as N
import ./NativeDag.bend as D
import ./NativeDagMain.bend as M
import ./SqliteFilteredTarget.bend as T
import ./SqliteBoundedDag.bend as E

def footer(old: String, counts: T.Counts) -> String:
  match old:
    case SCon{head, tail}:
      T.Counts{n, d, f, q} = counts
      "{\"membershipLookups\":" ++ U32.show(n) ++ ",\"domainRejected\":" ++ U32.show(d) ++
        ",\"filterRejected\":" ++ U32.show(f) ++ ",\"sqliteQueries\":" ++ U32.show(q) ++ "," ++ tail
    case SNil{}: "{}"

def finish.closed(pair: T.Target & T.Counts, status: S.Verdict, root: Nat, left: Nat, meta: D.DagMeta) -> IO(Unit):
  (target, counts) = pair
  do IO<Unit>:
    u : Unit <- IO.try(Unit, T.close(target))
    IO.print(footer(M.footer(status, root, left, meta), counts))

def finish(target: T.Target, status: S.Verdict, root: Nat, left: Nat, meta: D.DagMeta) -> IO(Unit):
  finish.closed(T.snapshot(target), status, root, left, meta)

def queried(pair: T.Target & Result<&1, &1, U32 & String, Bool>, state: G.State, depth: Nat,
  stack: +List<D.DagFrame>, meta: D.DagMeta, cells: Array<D.DagCell>, power: Nat,
  left: Nat, resume: Nat -> D.DagMachine -> T.Target -> IO(Unit)) -> IO(Unit):
  match pair:
    case (target, Done{won}):
      resume(left, E.answer(won, state, depth, stack, meta, cells, power), target)
    case (target, Fail{(code, message)}):
      do IO<Unit>:
        cleanup : Result<&1, &1, U32 & String, Unit> <- T.close(target)
        IO.die(Unit, code, message)

def printed(allowed: Bool, target: T.Target, +state: G.State, +depth: Nat,
  +choices: +List<D.DagChoice>, stack: +List<D.DagFrame>, +meta: D.DagMeta,
  cells: Array<D.DagCell>, power: Nat, left: Nat,
  resume: Nat -> D.DagMachine -> T.Target -> IO(Unit)) -> IO(Unit):
  match allowed:
    case False{}: finish(target, S.SearchUnknown{}, 0n, 1n+left, meta)
    case True{}:
      +core = {D.DagCore{D.DagEmit{state, depth, choices}, stack, meta} : D.DagCore}
      do IO<Unit>:
        IO.print(M.row(state, depth, choices, 1n+D.serial(meta)))
        resume(left, D.tick(D.DagMachine{core, cells, power}, R.Boundary{8n}), target)

def stopped(stop: D.DagStop, target: T.Target,
  resume: Nat -> D.DagMachine -> T.Target -> IO(Unit)) -> IO(Unit):
  match stop:
    case D.DagStop{D.DagMachine{D.DagCore{D.DagHalted{status, root}, stack, meta}, cells, power}, left}:
      finish(target, status, root, left, meta)
    case D.DagStop{D.DagMachine{D.DagCore{task, stack, meta}, cells, power}, 0n}:
      finish(target, S.SearchUnknown{}, 0n, 0n, meta)
    case D.DagStop{D.DagMachine{D.DagCore{D.DagVisit{+state, depth}, stack, meta}, cells, power}, 1n+p}:
      do IO<Unit>:
        result : T.Target & Result<&1, &1, U32 & String, Bool> <- T.contains(target, state)
        queried(result, state, depth, stack, meta, cells, power, p, resume)
    case D.DagStop{D.DagMachine{D.DagCore{D.DagEmit{state, depth, choices}, stack, +meta}, cells, power}, 1n+p}:
      printed(Nat.is_lt(D.serial(meta), 65536n), target, state, depth, choices, stack, meta, cells, power, p, resume)
    case D.DagStop{D.DagMachine{D.DagCore{task, stack, meta}, cells, power}, left}:
      finish(target, S.SearchBad{}, 0n, left, meta)

def emit(guard: Nat, left: Nat, machine: D.DagMachine, target: T.Target) -> IO(Unit):
  match guard:
    case 0n:
      stopped(E.run(0n, machine), target, remaining => next => handle => IO.die(Unit, 3, "SQL DAG guard exhausted"))
    case 1n+p:
      stopped(E.run(left, machine), target, remaining => next => handle => emit(p, remaining, next, handle))

def header(old: String) -> String:
  match old:
    case SCon{head, tail}: "{\"termination\":\"bounded\"," ++ tail
    case SNil{}: "{}"

def execute(ok: Bool, path: String, filter_path: String, +state: G.State, +depth: Nat, +budget: Nat, +power: Nat) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit, 2, "expected positive depth, height 8, cache power 0..16")
    case True{}:
      do IO<Unit>:
        target : T.Target <- IO.try(T.Target, T.open(path, filter_path))
        IO.print(header(M.header(state, depth, 8n, budget, power, False{})))
        emit(budget, budget, D.start(state, depth, power), target)

def configured(path: String, filter_path: String, power: Maybe<&2, Nat>, params: Maybe<&2, N.Params>) -> IO(Unit):
  match power params:
    case Some{+power} Some{N.Params{printing, state, +depth, +height, +budget}}:
      execute(Nat.is_lt(0n, depth) && Nat.is_eq(height, 8n) && Nat.is_le(power, 16n), path, filter_path, state, depth, budget, power)
    case _ _:
      IO.die(Unit, 2, "expected DB FILTER|- POWER emit DEPTH 8 WORK BAG C0 C1 C2 C3 C4 C5 C6 C7 C8 C9")

def arguments(args: List<String>) -> IO(Unit):
  match args:
    case Con{program, Con{path, Con{filter_path, Con{power, Con{"emit", tail}}}}}:
      configured(path, filter_path, Nat.read(power), N.parsed("emit", N.numbers(tail)))
    case _:
      IO.die(Unit, 2, "expected DB FILTER|- POWER emit DEPTH 8 WORK BAG C0 C1 C2 C3 C4 C5 C6 C7 C8 C9")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    arguments(args)
