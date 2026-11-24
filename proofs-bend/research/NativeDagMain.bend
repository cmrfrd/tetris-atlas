# Stream postorder proof rows; the verifier checks every reference independently.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ./NativeSearch.bend as S
import ./NativeIO.bend as N
import ./NativeDag.bend as D

def moves(choices: +List<D.DagChoice>) -> +List<Nat>:
  match choices:
    case Nil{}: []
    case Con{D.DagChoice{move,child},tail}: Con{move,moves(tail)}

def refs_tail(choices: +List<D.DagChoice>) -> String:
  match choices:
    case Nil{}: "]"
    case Con{D.DagChoice{move,child},tail}: "," ++ Nat.show(child) ++ refs_tail(tail)

def refs(choices: +List<D.DagChoice>) -> String:
  match choices:
    case Nil{}: "[]"
    case Con{D.DagChoice{move,child},tail}: "[" ++ Nat.show(child) ++ refs_tail(tail)

def row(state: G.State, depth: Nat, +choices: +List<D.DagChoice>, id: Nat) -> String:
  "[" ++ Nat.show(id) ++ "," ++ Nat.show(depth) ++ "," ++ N.state_text(state) ++ "," ++ N.moves(moves(choices)) ++ "," ++ refs(choices) ++ "]"

def footer(status: S.Verdict, root: Nat, left: Nat, meta: D.DagMeta) -> String:
  D.DagMeta{work,transitions,serial,hits} = meta
  "{\"status\":\"" ++ N.status(status) ++ "\",\"root\":" ++ Nat.show(root) ++ ",\"left\":" ++ Nat.show(left) ++
    ",\"work\":" ++ Nat.show(work) ++ ",\"transitions\":" ++ Nat.show(transitions) ++ ",\"rows\":" ++ Nat.show(serial) ++ ",\"hits\":" ++ Nat.show(hits) ++ "}"

def print_if(emit: Bool, text: String) -> IO(Unit):
  match emit:
    case False{}: IO.pure(Unit,Unit{})
    case True{}: IO.print(text)

def after_stop(stopped: D.DagStop, +goal: R.ReturnTarget, emit: Bool,
  resume: Nat -> D.DagMachine -> IO(Unit)) -> IO(Unit):
  match stopped:
    case D.DagStop{D.DagMachine{D.DagCore{D.DagHalted{status,root},stack,meta},cells,power},left}:
      IO.print(footer(status,root,left,meta))
    case D.DagStop{D.DagMachine{D.DagCore{D.DagEmit{state,depth,choices},stack,meta},cells,power},0n}:
      IO.print(footer(S.SearchUnknown{},0n,0n,meta))
    case D.DagStop{D.DagMachine{D.DagCore{D.DagEmit{+state,+depth,+choices},+stack,+meta},cells,+power},1n+p}:
      do IO<Unit>:
        print_if(emit,row(state,depth,choices,1n+D.serial(meta)))
        resume(p,D.tick(D.DagMachine{D.DagCore{D.DagEmit{state,depth,choices},stack,meta},cells,power},goal))
    case D.DagStop{D.DagMachine{D.DagCore{task,stack,meta},cells,power},left}:
      IO.print(footer(S.SearchUnknown{},0n,left,meta))

def emit(guard: Nat, left: Nat, machine: D.DagMachine, +goal: R.ReturnTarget, +printing: Bool) -> IO(Unit):
  match guard:
    case 0n: after_stop(D.run(0n,machine,goal),goal,printing, remaining => next => IO.die(Unit,3,"DAG guard exhausted"))
    case 1n+p: after_stop(D.run(left,machine,goal),goal,printing, remaining => next => emit(p,remaining,next,goal,printing))

def selected(height: Nat, solid: Bool) -> R.ReturnTarget:
  match solid:
    case False{}: R.Boundary{height}
    case True{}: R.SolidBoundary{height}

def target_name(solid: Bool) -> String:
  match solid:
    case False{}: "boundary"
    case True{}: "solid"

def header(state: G.State, depth: Nat, height: Nat, budget: Nat, power: Nat, solid: Bool) -> String:
  "{\"format\":\"tetris-return-dag-v1\",\"start\":" ++ N.state_text(state) ++ ",\"depth\":" ++ Nat.show(depth) ++
    ",\"height\":" ++ Nat.show(height) ++ ",\"maxWork\":" ++ Nat.show(budget) ++ ",\"cachePower\":" ++ Nat.show(power) ++ ",\"target\":\"" ++ target_name(solid) ++ "\"}"

def execute(+printing: Bool, +state: G.State, +depth: Nat, +height: Nat, +budget: Nat, +power: Nat, +solid: Bool, valid: Bool) -> IO(Unit):
  match valid:
    case False{}: IO.die(Unit,2,"cache power must be 0..16 (zero disables memo)")
    case True{}:
      do IO<Unit>:
        print_if(printing,header(state,depth,height,budget,power,solid))
        emit(budget,budget,D.start(state,depth,power),selected(height,solid),printing)

def configured(power: Maybe<&2,Nat>, params: Maybe<&2,N.Params>, solid: Bool) -> IO(Unit):
  match power params:
    case Some{+power} Some{N.Params{printing,state,depth,height,budget}}:
      execute(printing,state,depth,height,budget,power,solid,Nat.is_le(power,16n))
    case _ _: IO.die(Unit,2,"expected POWER solve|emit|solve-solid|emit-solid DEPTH HEIGHT WORK BAG C0 C1 C2 C3 C4 C5 C6 C7 C8 C9")

def normalized(mode: String) -> String:
  match mode:
    case "emit-solid": "emit"
    case "solve-solid": "solve"
    case other: other

def solid_mode(mode: String) -> Bool:
  match mode:
    case "emit-solid": True{}
    case "solve-solid": True{}
    case _: False{}

def arguments(args: List<String>) -> IO(Unit):
  match args:
    case Con{program,Con{power,Con{+mode,tail}}}: configured(Nat.read(power),N.parsed(normalized(mode),N.numbers(tail)),solid_mode(mode))
    case _: IO.die(Unit,2,"missing native DAG arguments")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    arguments(args)
