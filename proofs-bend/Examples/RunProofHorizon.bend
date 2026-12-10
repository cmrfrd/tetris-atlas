import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Safety.bend as S
import ../Training/BoardEnvelope.bend as E
import ../Training/Metrics.bend as M
import ../Tetris/State.bend as R

def admitted(height: Nat, +state: G.State) -> Bool:
  Bool.and(P.node_valid(state), E.accepts(E.Bounded{height, 2n}, M.surface(R.state_board(state))))

def check(height: Maybe<&2,Nat>, horizon: Maybe<&2,Nat>) -> IO(Unit):
  match height horizon:
    case Some{rows} Some{depth}:
      IO.print(Bool.pick(String, S.survives(~Nat, ~(rows => state => admitted(rows, state)), depth, rows, G.init()), "survives", "defeated"))
    case _ _: IO.die(Unit, 2, "usage: proof-horizon HEIGHT HORIZON")

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{rows, Con{depth, Nil{}}}}: check(Nat.read(rows), Nat.read(depth))
    case _: IO.die(Unit, 2, "usage: proof-horizon HEIGHT HORIZON")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(args)
