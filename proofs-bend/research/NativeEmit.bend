# Runtime certificate producer. One decision row at a time; no retained tree.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Return.bend as R
import ./NativeSearch.bend as S
import ./NativeIO.bend as N

type Pending is Data:
  Pending{state: G.State, depth: Nat}

type Child is Data:
  NoChild{}
  EmitChild{frame: Pending}
  BrokenChild{}

type Children is Data:
  ReadyChildren{frames: +List<Pending>}
  InvalidChildren{}

type Stats is Data:
  Stats{left: Nat, work: Nat, transitions: Nat, rows: Nat, leaves: Nat}

type Emission is Data:
  Emission{verdict: S.Verdict, stats: Stats}

def append(frames: +List<Pending>, tail: +List<Pending>) -> +List<Pending>:
  match frames:
    case Nil{}: tail
    case Con{head, rest}: Con{head, append(rest, tail)}

def outcome(depth: Nat, played: G.Outcome) -> Child:
  match played:
    case G.Invalid{}: BrokenChild{}
    case G.TopOut{}: BrokenChild{}
    case G.Played{state, lines}: EmitChild{Pending{state, depth}}

def selected(move: Nat, turn: G.Turn, depth: Nat, valid: Bool) -> Child:
  match valid:
    case False{}: BrokenChild{}
    case True{}: outcome(depth, S.play(turn, move))

def absent(ok: Bool) -> Child:
  match ok:
    case False{}: BrokenChild{}
    case True{}: NoChild{}

def child(+move: Nat, drawn: Maybe<&2, G.Turn>, depth: Nat) -> Child:
  match drawn:
    case None{}: absent(Nat.is_eq(move, 40n))
    case Some{turn}: selected(move, turn, depth, Nat.is_lt(move, 40n))

def combine(head: Child, tail: Children) -> Children:
  match head tail:
    case NoChild{} ReadyChildren{frames}: ReadyChildren{frames}
    case EmitChild{frame} ReadyChildren{frames}: ReadyChildren{Con{frame, frames}}
    case _ _: InvalidChildren{}

def empty_children(index: Nat) -> Children:
  match index:
    case 7n: ReadyChildren{[]}
    case _: InvalidChildren{}

def children(moves: +List<Nat>, +index: Nat, +state: G.State, +depth: Nat) -> Children:
  match moves:
    case Nil{}: empty_children(index)
    case Con{move, tail}:
      combine(child(move, G.draw(state, S.piece(index)), depth), children(tail, 1n+index, state, depth))

def lost(stats: Stats) -> Emission:
  match stats:
    case Stats{left, work, transitions, 0n, leaves}: Emission{S.SearchLost{}, Stats{left, work, transitions, 0n, leaves}}
    case _: Emission{S.SearchBad{}, stats}

def after_children(next: Children, text: String, tail: +List<Pending>, stats: Stats,
  resume: +List<Pending> -> Stats -> IO(Emission)) -> IO(Emission):
  match next:
    case InvalidChildren{}: IO.pure(Emission, Emission{S.SearchBad{}, stats})
    case ReadyChildren{frames}:
      do IO<Emission>:
        IO.print(text)
        resume(append(frames, tail), stats)

def after_solve(+state: G.State, depth: Nat, tail: +List<Pending>, prior: Stats, result: S.Solution,
  resume: +List<Pending> -> Stats -> IO(Emission)) -> IO(Emission):
  match prior result:
    case Stats{old_left, old_work, old_transitions, rows, leaves} S.Solution{S.SearchWon{}, +moves, left, work, transitions}:
      after_children(children(moves, 0n, state, Nat.sub(depth, 1n)), N.moves(moves), tail,
        Stats{left, Nat.add(old_work, work), Nat.add(old_transitions, transitions), 1n+rows, leaves}, resume)
    case Stats{old_left, old_work, old_transitions, rows, leaves} S.Solution{S.SearchLost{}, moves, left, work, transitions}:
      IO.pure(Emission, lost(Stats{left, Nat.add(old_work, work), Nat.add(old_transitions, transitions), rows, leaves}))
    case Stats{old_left, old_work, old_transitions, rows, leaves} S.Solution{status, moves, left, work, transitions}:
      IO.pure(Emission, Emission{status, Stats{left, Nat.add(old_work, work), Nat.add(old_transitions, transitions), rows, leaves}})

def after_leaf(tail: +List<Pending>, stats: Stats, good: Bool,
  resume: +List<Pending> -> Stats -> IO(Emission)) -> IO(Emission):
  match stats good:
    case Stats{left, work, transitions, rows, leaves} True{}:
      resume(tail, Stats{Nat.sub(left, 1n), 1n+work, transitions, rows, 1n+leaves})
    case _ False{}: IO.pure(Emission, Emission{S.SearchBad{}, stats})

def emit(fuel: Nat, pending: +List<Pending>, +height: Nat, stats: Stats) -> IO(Emission):
  match fuel pending stats:
    case _ Nil{} _: IO.pure(Emission, Emission{S.SearchWon{}, stats})
    case 0n _ _: IO.pure(Emission, Emission{S.SearchUnknown{}, stats})
    case 1n+p _ Stats{0n, work, transitions, rows, leaves}:
      IO.pure(Emission, Emission{S.SearchUnknown{}, Stats{0n, work, transitions, rows, leaves}})
    case 1n+p Con{Pending{+state, 0n}, tail} _:
      after_leaf(tail, stats, Bool.and(P.node_valid(state), R.boundary(height, state)), next => saved => emit(p, next, height, saved))
    case 1n+p Con{Pending{+state, +depth}, tail} Stats{+left, +work, +transitions, +rows, +leaves}:
      after_solve(state, depth, tail, Stats{left, work, transitions, rows, leaves}, S.solve(left, state, depth, height),
        next => saved => emit(p, next, height, saved))

def header(state: G.State, depth: Nat, height: Nat, budget: Nat) -> String:
  "{\"format\":\"tetris-native-return-v1\",\"start\":" ++ N.state_text(state) ++ ",\"depth\":" ++ Nat.show(depth) ++
    ",\"height\":" ++ Nat.show(height) ++ ",\"maxWork\":" ++ Nat.show(budget) ++ "}"

def footer(result: Emission) -> String:
  Emission{status, Stats{left, work, transitions, rows, leaves}} = result
  "{\"status\":\"" ++ N.status(status) ++ "\",\"left\":" ++ Nat.show(left) ++ ",\"work\":" ++ Nat.show(work) ++
    ",\"transitions\":" ++ Nat.show(transitions) ++ ",\"rows\":" ++ Nat.show(rows) ++ ",\"leaves\":" ++ Nat.show(leaves) ++ "}"

def run(+state: G.State, +depth: Nat, +height: Nat, +budget: Nat) -> IO(Unit):
  do IO<Unit>:
    IO.print(header(state, depth, height, budget))
    result : Emission <- emit(budget, [Pending{state, depth}], height, Stats{budget, 0n, 0n, 0n, 0n})
    IO.print(footer(result))
