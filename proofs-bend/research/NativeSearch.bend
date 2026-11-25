# Untrusted finite search producer, in safe pure Bend. Successful decisions must
# still pass the independent return verifier; no search-correctness law is claimed.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/Predecessor.bend as Actions
import ../Tetris/Policy.bend as Policy

type Verdict is Data:
  SearchWon{}
  SearchLost{}
  SearchUnknown{}
  SearchBad{}

type Candidate is Data:
  Candidate{move: Nat, state: G.State, score: Nat}

type Frame is Data:
  AllNext{state: G.State, depth: Nat, piece: Nat, moves: +List<Nat>}
  AnyNext{candidates: +List<Candidate>, depth: Nat, move: Nat}

type Task is Data:
  Visit{state: G.State, depth: Nat}
  Draw{state: G.State, depth: Nat, piece: Nat, moves: +List<Nat>}
  Prepare{turn: G.Turn, depth: Nat, moves: +List<Policy.AtlasMove>, candidates: +List<Candidate>}
  Try{candidates: +List<Candidate>, depth: Nat}
  Deliver{won: Bool, moves: +List<Nat>}
  Chosen{move: Nat}
  Halted{verdict: Verdict, moves: +List<Nat>}

type Machine is Data:
  Machine{task: Task, stack: +List<Frame>, work: Nat, transitions: Nat}

type Solution is Data:
  Solution{verdict: Verdict, moves: +List<Nat>, left: Nat, work: Nat, transitions: Nat}

def piece(index: Nat) -> G.Piece:
  match index:
    case 0n: G.O{}
    case 1n: G.I{}
    case 2n: G.S{}
    case 3n: G.Z{}
    case 4n: G.T{}
    case 5n: G.L{}
    case _: G.J{}

def rotation(index: Nat) -> G.Rotation:
  match index:
    case 0n: G.R0{}
    case 1n: G.R90{}
    case 2n: G.R180{}
    case _: G.R270{}

def play(turn: G.Turn, +move: Nat) -> G.Outcome:
  G.play(turn, rotation(Nat.div(move, 10n)), Nat.mod(move, 10n))

def actions(turn: G.Turn) -> +List<Policy.AtlasMove>:
  G.Turn{board, bag, piece} = turn
  Actions.actions(piece)

def rotation_code(rotation: G.Rotation) -> Nat:
  match rotation:
    case G.R0{}: 0n
    case G.R90{}: 10n
    case G.R180{}: 20n
    case G.R270{}: 30n

def code(move: Policy.AtlasMove) -> Nat:
  Policy.AtlasMove{rotation, column} = move
  Nat.add(rotation_code(rotation), column)

def columns_score(words: +List<U32>, +previous: Nat, sum: Nat, holes: Nat, rough: Nat, maximum: Nat) -> Nat:
  match words:
    case Nil{}: Nat.add(Nat.add(Nat.mul(sum, 10n), Nat.mul(holes, 120n)), Nat.add(Nat.mul(rough, 3n), Nat.mul(maximum, 7n)))
    case Con{+head, tail}:
      +height = G.height(head)
      columns_score(tail, height, Nat.add(sum, height), Nat.add(holes, Nat.sub(height, U32.popcount(head))),
        Nat.add(rough, Nat.add(Nat.sub(height, previous), Nat.sub(previous, height))), Nat.max(maximum, height))

def score(state: G.State) -> Nat:
  G.State{G.Board{a, b, c, d, e, f, g, h, i, j}, remaining} = state
  columns_score([a, b, c, d, e, f, g, h, i, j], 0n, 0n, 0n, 0n, 0n)

def same(left: G.State, right: G.State) -> Bool:
  G.State{G.Board{a, b, c, d, e, f, g, h, i, j}, bag} = left
  G.State{G.Board{p, q, r, s, t, u, v, w, x, y}, other} = right
  U32.is_zero(U32.or(U32.xor(bag, other), U32.or(U32.xor(a, p), U32.or(U32.xor(b, q), U32.or(U32.xor(c, r),
    U32.or(U32.xor(d, s), U32.or(U32.xor(e, t), U32.or(U32.xor(f, u), U32.or(U32.xor(g, v),
      U32.or(U32.xor(h, w), U32.or(U32.xor(i, x), U32.xor(j, y))))))))))))

def candidate_state(candidate: Candidate) -> G.State:
  Candidate{move, state, score} = candidate
  state

def candidate_score(candidate: Candidate) -> Nat:
  Candidate{move, state, score} = candidate
  score

def insert_if(candidate: Candidate, head: Candidate, tail: +List<Candidate>, same: Bool, before: Bool,
  rest: Unit -> +List<Candidate>) -> +List<Candidate>:
  match same before:
    case True{} _: Con{head, tail}
    case False{} True{}: Con{candidate, Con{head, tail}}
    case False{} False{}: Con{head, rest(Unit{})}

def insert(+candidate: Candidate, candidates: +List<Candidate>) -> +List<Candidate>:
  match candidates:
    case Nil{}: [candidate]
    case Con{+head, +tail}:
      insert_if(candidate, head, tail, same(candidate_state(candidate), candidate_state(head)),
        Nat.is_lt(candidate_score(candidate), candidate_score(head)), unit => insert(candidate, tail))

def add_outcome(+move: Nat, candidates: +List<Candidate>, outcome: G.Outcome) -> +List<Candidate>:
  match outcome:
    case G.Invalid{}: candidates
    case G.TopOut{}: candidates
    case G.Played{+state, lines}: insert(Candidate{move, state, score(state)}, candidates)

def reverse_into(moves: +List<Nat>, acc: +List<Nat>) -> +List<Nat>:
  match moves:
    case Nil{}: acc
    case Con{head, tail}: reverse_into(tail, Con{head, acc})

def verdict(won: Bool) -> Verdict:
  match won:
    case True{}: SearchWon{}
    case False{}: SearchLost{}

def visit_target(state: G.State, +depth: Nat, +height: Nat) -> Task:
  match depth:
    case 0n: Deliver{R.boundary(height, state), []}
    case 1n+p: Draw{state, depth, 0n, []}

def draw_task(+state: G.State, +depth: Nat, +index: Nat, +moves: +List<Nat>, drawn: Maybe<&2, G.Turn>, stack: +List<Frame>) -> Task & +List<Frame>:
  match drawn:
    case None{}: (Draw{state, depth, 1n+index, Con{40n, moves}}, stack)
    case Some{+turn}: (Prepare{turn, Nat.sub(depth, 1n), actions(turn), []}, Con{AllNext{state, depth, 1n+index, moves}, stack})

def draw_pair(+state: G.State, depth: Nat, +index: Nat, moves: +List<Nat>, stack: +List<Frame>) -> Task & +List<Frame>:
  match index:
    case 7n: (Deliver{True{}, reverse_into(moves, [])}, stack)
    case _: draw_task(state, depth, index, moves, G.draw(state, piece(index)), stack)

def machine(task: Task, stack: +List<Frame>, work: Nat, transitions: Nat) -> Machine:
  Machine{task, stack, 1n+work, transitions}

def resume(won: Bool, moves: +List<Nat>, stack: +List<Frame>, work: Nat, transitions: Nat) -> Machine:
  match won stack:
    case _ Nil{}: machine(Halted{verdict(won), moves}, [], work, transitions)
    case True{} Con{AnyNext{candidates, depth, move}, tail}: machine(Chosen{move}, tail, work, transitions)
    case False{} Con{AnyNext{candidates, depth, move}, tail}: machine(Try{candidates, depth}, tail, work, transitions)
    case False{} Con{AllNext{state, depth, piece, saved}, tail}: machine(Deliver{False{}, []}, tail, work, transitions)
    case True{} Con{AllNext{state, depth, piece, saved}, tail}: machine(Halted{SearchBad{}, []}, tail, work, transitions)

def chosen(move: Nat, stack: +List<Frame>, work: Nat, transitions: Nat) -> Machine:
  match stack:
    case Nil{}: machine(Halted{SearchBad{}, []}, [], work, transitions)
    case Con{AnyNext{candidates, depth, saved}, tail}: machine(Halted{SearchBad{}, []}, tail, work, transitions)
    case Con{AllNext{state, depth, piece, moves}, tail}: machine(Draw{state, depth, piece, Con{move, moves}}, tail, work, transitions)

def draw_machine(pair: Task & +List<Frame>, work: Nat, transitions: Nat) -> Machine:
  (task, stack) = pair
  machine(task, stack, work, transitions)

def tick(task: Task, stack: +List<Frame>, work: Nat, transitions: Nat, +height: Nat) -> Machine:
  match task:
    case Visit{state, depth}: machine(visit_target(state, depth, height), stack, work, transitions)
    case Draw{state, depth, index, moves}: draw_machine(draw_pair(state, depth, index, moves, stack), work, transitions)
    case Prepare{turn, depth, Nil{}, candidates}: machine(Try{candidates, depth}, stack, work, transitions)
    case Prepare{+turn, depth, Con{+move, tail}, candidates}:
      machine(Prepare{turn, depth, tail, add_outcome(code(move), candidates, Policy.play_move(turn, move))}, stack, work, 1n+transitions)
    case Try{Nil{}, depth}: machine(Deliver{False{}, []}, stack, work, transitions)
    case Try{Con{Candidate{move, state, score}, tail}, +depth}:
      machine(Visit{state, depth}, Con{AnyNext{tail, depth, move}, stack}, work, transitions)
    case Deliver{won, moves}: resume(won, moves, stack, work, transitions)
    case Chosen{move}: chosen(move, stack, work, transitions)
    case Halted{status, moves}: machine(Halted{status, moves}, stack, work, transitions)

def run(fuel: Nat, value: Machine, +height: Nat) -> Solution:
  match fuel value:
    case _ Machine{Halted{status, moves}, stack, work, transitions}: Solution{status, moves, fuel, work, transitions}
    case 0n Machine{task, stack, work, transitions}: Solution{SearchUnknown{}, [], 0n, work, transitions}
    case 1n+p Machine{task, stack, work, transitions}: run(p, tick(task, stack, work, transitions, height), height)

def solve(fuel: Nat, state: G.State, depth: Nat, height: Nat) -> Solution:
  run(fuel, Machine{Visit{state, depth}, [], 0n, 0n}, height)
