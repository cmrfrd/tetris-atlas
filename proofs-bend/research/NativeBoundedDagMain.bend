# Separate binary: exact NativeDagMain and its default remain unchanged.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ./NativeIO.bend as N
import ./NativeDag.bend as D
import ./NativeDagMain.bend as M
import ./NativeBoundedDag.bend as B

def emit(guard: Nat, left: Nat, machine: D.DagMachine, +goal: R.ReturnTarget, +printing: Bool) -> IO(Unit):
  match guard:
    case 0n: M.after_stop(B.run(0n,machine,goal),goal,printing, remaining => next => IO.die(Unit,3,"DAG guard exhausted"))
    case 1n+p: M.after_stop(B.run(left,machine,goal),goal,printing, remaining => next => emit(p,remaining,next,goal,printing))

def header(state: G.State, depth: Nat, height: Nat, budget: Nat, power: Nat, solid: Bool) -> String:
  "{\"format\":\"tetris-return-dag-v1\",\"termination\":\"bounded\",\"start\":" ++ N.state_text(state) ++ ",\"depth\":" ++ Nat.show(depth) ++
    ",\"height\":" ++ Nat.show(height) ++ ",\"maxWork\":" ++ Nat.show(budget) ++ ",\"cachePower\":" ++ Nat.show(power) ++ ",\"target\":\"" ++ M.target_name(solid) ++ "\"}"

def execute(+printing: Bool, +state: G.State, +depth: Nat, +height: Nat, +budget: Nat, +power: Nat, +solid: Bool, valid: Bool) -> IO(Unit):
  match valid:
    case False{}: IO.die(Unit,2,"bounded depth must be positive and cache power must be 0..16")
    case True{}:
      do IO<Unit>:
        M.print_if(printing,header(state,depth,height,budget,power,solid))
        emit(budget,budget,D.start(state,depth,power),M.selected(height,solid),printing)

def configured(power: Maybe<&2,Nat>, params: Maybe<&2,N.Params>, solid: Bool) -> IO(Unit):
  match power params:
    case Some{+power} Some{N.Params{printing,state,+depth,height,budget}}:
      execute(printing,state,depth,height,budget,power,solid,Bool.and(Nat.is_lt(0n,depth),Nat.is_le(power,16n)))
    case _ _: IO.die(Unit,2,"expected POWER solve|emit|solve-solid|emit-solid DEPTH HEIGHT WORK BAG C0 C1 C2 C3 C4 C5 C6 C7 C8 C9")

def arguments(args: List<String>) -> IO(Unit):
  match args:
    case Con{program,Con{power,Con{+mode,tail}}}: configured(Nat.read(power),N.parsed(M.normalized(mode),N.numbers(tail)),M.solid_mode(mode))
    case _: IO.die(Unit,2,"missing native bounded DAG arguments")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    arguments(args)
