import Base
import ../Tetris/Game.bend as G
import ./NativeSearch.bend as S
import ./NativeIO.bend as N
import ./NativeEmit.bend as E

def chosen(emit: Bool, state: G.State, depth: Nat, height: Nat, budget: Nat) -> IO(Unit):
  match emit:
    case False{}: IO.print(N.summary(S.solve(budget, state, depth, height)))
    case True{}: E.run(state, depth, height, budget)

def execute(params: Maybe<&2, N.Params>) -> IO(Unit):
  match params:
    case None{}: IO.die(Unit, 2, "expected solve|emit DEPTH HEIGHT WORK BAG C0 C1 C2 C3 C4 C5 C6 C7 C8 C9; admitted state required")
    case Some{N.Params{emit, state, depth, height, budget}}:
      chosen(emit, state, depth, height, budget)

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    execute(N.arguments(args))
