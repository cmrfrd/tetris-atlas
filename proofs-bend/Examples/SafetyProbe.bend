import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Safety.bend as S
import ../Tetris/SafetyOrbit.bend as Orbit
import ../Tetris/Reflection.bend as R
import ../Proofs/SafetySymmetry.bend as Symmetry
import ../Proofs/SafetySymmetryLaws.bend as SymmetryLaws
import ../Proofs/TrainingEnvelope.bend as EnvelopeProof
import ../Proofs/TrainingEnvelopeLaws.bend as EnvelopeLaws
import ../Proofs/Process.bend as Logic
import ../Tetris/Predecessor.bend as C
import ../Training/BoardEnvelope.bend as E
import ../Training/Metrics.bend as Metrics

def admitted(limits: E.Limits, +state: G.State) -> Bool:
  G.State{board, bag} = state
  Bool.and(P.node_valid(state), E.accepts(limits, Metrics.surface(board)))

def admit_symmetric(+limits: E.Limits, +state: G.State) ->
  {admitted(limits, state) == admitted(limits, R.state(state)) : Bool}:
  match state:
    case G.State{+board, +bag}:
      +source = E.accepts(limits, Metrics.surface(board))
      +mirrored = E.accepts(limits, Metrics.surface(R.board(board)))
      Logic.combine(Bool.and, P.node_valid(G.State{board, bag}), source,
        P.node_valid(R.state(G.State{board, bag})), mirrored, Symmetry.canonical_symmetric(Unit{}, G.State{board, bag}),
        Equal.sym(Bool, mirrored, source, EnvelopeLaws.training_reflection_preserves_envelope(limits, board)))

def orbit_horizon(+limits: E.Limits, +depth: Nat, +state: G.State) ->
  {S.survives(~E.Limits, ~(cap => state => admitted(cap, state)), depth, limits, state) ==
    S.survives(~E.Limits, ~(cap => state => admitted(cap, state)), depth, limits, R.state(state)) : Bool}:
  SymmetryLaws.safety_reflection_equivalent(~E.Limits, ~(cap => state => admitted(cap, state)),
    ~admit_symmetric, limits, state, depth)

def opening_limits() -> E.Limits:
  E.Bounded{4n, 2n}

def piece_name(piece: G.Piece) -> String:
  match piece:
    case G.O{}: "O"
    case G.I{}: "I"
    case G.S{}: "S"
    case G.Z{}: "Z"
    case G.T{}: "T"
    case G.L{}: "L"
    case G.J{}: "J"

def future(result: S.Selection) -> String:
  match result:
    case S.NoMove{queries}: "-"
    case S.Best{move, future, hit, queries}: String.join([Nat.show(future), Bool.show(hit)], ",")

def receipt(piece: G.Piece, +result: S.Selection) -> String:
  String.join([piece_name(piece), future(result), Nat.show(S.result_queries(result))], ",")

def solve(mode: String, +ceiling: Nat, guess: Nat, +turn: G.Turn, moves: +List<P.AtlasMove>) -> S.Selection:
  match mode:
    case "bounded": S.bounded(~E.Limits, ~(cap => state => admitted(cap, state)), ceiling, guess, opening_limits(), turn, moves)
    case "orbit": S.exhaustive(~E.Limits, ~(cap => state => admitted(cap, state)), ceiling, opening_limits(), turn, Orbit.representatives(moves, turn, []))
    case _: S.exhaustive(~E.Limits, ~(cap => state => admitted(cap, state)), ceiling, opening_limits(), turn, moves)

def opening(mode: String, +ceiling: Nat, guess: Nat, draw: Maybe<&2, G.Turn>) -> String:
  match draw:
    case None{}: "unexpected rejected opening draw"
    case Some{G.Turn{+board, +bag, +piece}}:
      receipt(piece, solve(mode, ceiling, guess, G.Turn{board, bag, piece}, C.actions(piece)))

def survey(+mode: String, +ceiling: Nat, +guess: Nat, pieces: +List<G.Piece>) -> IO(Unit):
  match pieces:
    case Nil{}: IO.pure(Unit, Unit{})
    case Con{+piece, rest}:
      do IO<Unit>:
        Unit <- IO.print(opening(mode, ceiling, guess, G.draw(G.init(), piece)))
        survey(mode, ceiling, guess, rest)

def valid_mode(mode: String) -> Bool:
  match mode:
    case "bounded": True{}
    case "exhaustive": True{}
    case "orbit": True{}
    case _: False{}

def run_mode(mode: String, depth: Nat, guess: Nat, valid: Bool) -> IO(Unit):
  match valid:
    case True{}: survey(mode, depth, guess, G.pieces())
    case False{}: IO.print("expected bounded, exhaustive, or orbit")

def run_depth(+mode: String, depth: Maybe<&2, Nat>, guess: Maybe<&2, Nat>) -> IO(Unit):
  match depth guess:
    case Some{depth} Some{hint}: run_mode(mode, depth, hint, valid_mode(mode))
    case _ _: IO.print("expected natural-number horizons")

def verify_result(turn: G.Turn, result: S.Selection) -> IO(Unit):
  match result:
    case S.NoMove{queries}: IO.print("no move admits the initial afterstate")
    case S.Best{move, future, True{}, queries}: IO.print("only a lower bound at the ceiling")
    case S.Best{move, +future, False{}, queries}:
      IO.print(String.join([Nat.show(future), Bool.show(S.verify_turn(~E.Limits,
        ~(cap => state => admitted(cap, state)), future, opening_limits(), turn, move))], ","))

def verify_draw(draw: Maybe<&2, G.Turn>, +guess: Nat) -> IO(Unit):
  match draw:
    case None{}: IO.print("unexpected rejected opening draw")
    case Some{+turn}:
      verify_result(turn, S.bounded(~E.Limits, ~(cap => state => admitted(cap, state)),
        1n+guess, guess, opening_limits(), turn, C.actions(S.current(turn))))

def verify_piece(piece: G.Piece, guess: Nat) -> IO(Unit):
  verify_draw(G.draw(G.init(), piece), guess)

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"verify-s", Nil{}}}: verify_piece(G.S{}, 9n)
    case Con{exe, Con{mode, Con{depth, Con{guess, Nil{}}}}}: run_depth(mode, Nat.read(depth), Nat.read(guess))
    case Con{exe, Con{mode, Con{+depth, Nil{}}}}: run_depth(mode, Nat.read(depth), Nat.read(depth))
    case _: IO.print("usage: safety-probe bounded|exhaustive|orbit FUTURE_HORIZON [HINT], or safety-probe verify-s")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(args)
