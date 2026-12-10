import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Safety.bend as S
import ../Tetris/SafetySuffix.bend as F
import ../Tetris/Predecessor.bend as C
import ./SafetyProbe.bend as Arena
import ../Training/BoardEnvelope.bend as E

def rejected(allowed: Bool) -> Nat:
  match allowed:
    case True{}: 0n
    case False{}: 1n

def survives(mode: Bool, suffix: +List<G.Piece>, state: G.State) -> Bool:
  match mode:
    case True{}: S.survives(~E.Limits, ~(limits => state => Arena.admitted(limits, state)),
      F.length(suffix), Arena.opening_limits(), state)
    case False{}: F.possible(~E.Limits, ~(limits => state => Arena.admitted(limits, state)),
      suffix, Arena.opening_limits(), state)

def add(mode: Bool, suffix: +List<G.Piece>, outcome: G.Outcome, totals: Nat & Nat) -> Nat & Nat:
  match outcome:
    case G.Played{state, lines}:
      (tested, failures) = totals
      (1n+tested, Nat.add(failures, rejected(survives(mode, suffix, state))))
    case _: totals

def scan(moves: +List<P.AtlasMove>, +mode: Bool, +suffix: +List<G.Piece>, +turn: G.Turn) -> Nat & Nat:
  match moves:
    case Nil{}: (0n, 0n)
    case Con{move, rest}:
      add(mode, suffix, P.play_move(turn, move), scan(rest, mode, suffix, turn))

def report(totals: Nat & Nat) -> IO(Unit):
  (tested, failures) = totals
  IO.print(String.join([Nat.show(tested), Nat.show(failures)], ","))

def opening(draw: Maybe<&2, G.Turn>, exact: Bool) -> IO(Unit):
  match draw:
    case None{}: IO.die(Unit, 2, "missing S opening draw")
    case Some{turn}:
      report(scan(C.actions(G.S{}), exact,
        [G.O{}, G.I{}, G.T{}, G.L{}, G.J{}, G.Z{}, G.O{}, G.I{}, G.S{}, G.Z{}], turn))

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"fixed", Nil{}}}: opening(G.draw(G.init(), G.S{}), False{})
    case Con{exe, Con{"adaptive", Nil{}}}: opening(G.draw(G.init(), G.S{}), True{})
    case _: IO.die(Unit, 2, "usage: suffix-probe fixed|adaptive")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(args)
