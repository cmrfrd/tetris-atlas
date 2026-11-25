# Untrusted bounded producer. Positive graph references are checked independently.
# A machine/cache belongs to one fixed target for its entire query lifetime.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/Potential.bend as P
import ./NativeSearch.bend as S
import ../Tetris/Policy.bend as Policy

type DagChoice is Data:
  DagChoice{move: Nat, child: Nat}
type DagFrame is Data:
  DagEnter{state: G.State, depth: Nat}
  DagAll{state: G.State, depth: Nat, piece: Nat, choices: +List<DagChoice>}
  DagAny{candidates: +List<S.Candidate>, depth: Nat, move: Nat}
type DagTask is Data:
  DagVisit{state: G.State, depth: Nat}
  DagDraw{state: G.State, depth: Nat, piece: Nat, choices: +List<DagChoice>}
  DagPrepare{turn: G.Turn, depth: Nat, moves: +List<Policy.AtlasMove>, candidates: +List<S.Candidate>}
  DagTry{candidates: +List<S.Candidate>, depth: Nat}
  DagDeliver{won: Bool, child: Nat}
  DagChosen{move: Nat, child: Nat}
  DagEmit{state: G.State, depth: Nat, choices: +List<DagChoice>}
  DagHalted{verdict: S.Verdict, root: Nat}
type DagMeta is Data:
  DagMeta{work: Nat, transitions: Nat, serial: Nat, hits: Nat}
type DagCore is Data:
  DagCore{task: DagTask, stack: +List<DagFrame>, meta: DagMeta}
type DagCell is Data:
  DagEmpty{}
  DagCached{state: G.State, depth: Nat, won: Bool, child: Nat}
type DagMachine is Type:
  DagMachine{core: DagCore, cells: Array<DagCell>, power: Nat}
type DagStop is Type:
  DagStop{machine: DagMachine, left: Nat}

def serial(meta: DagMeta) -> Nat:
  DagMeta{work, transitions, serial, hits} = meta
  serial

def meta_step(meta: DagMeta, dt: Nat, ds: Nat, dh: Nat) -> DagMeta:
  DagMeta{work, transitions, serial, hits} = meta
  DagMeta{1n+work, Nat.add(transitions, dt), Nat.add(serial, ds), Nat.add(hits, dh)}

def machine(task: DagTask, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, power: Nat, dt: Nat, ds: Nat, dh: Nat) -> DagMachine:
  DagMachine{DagCore{task, stack, meta_step(meta, dt, ds, dh)}, cells, power}

def mix(seed: U32, word: U32) -> U32:
  U32.mul(U32.xor(seed, word), 16777619)

def hash(state: G.State, depth: Nat) -> U32:
  G.State{G.Board{a,b,c,d,e,f,g,h,i,j}, bag} = state
  mix(mix(mix(mix(mix(mix(mix(mix(mix(mix(mix(U32.from_nat(depth), bag), a), b), c), d), e), f), g), h), i), j)

def put(cells: Array<DagCell>, +state: G.State, +depth: Nat, won: Bool, child: Nat, power: Nat) -> Array<DagCell>:
  match power:
    case 0n: cells
    case 1n+p: Array.set(DagCell, cells, hash(state, depth), DagCached{state, depth, won, child})

def leaf(+state: G.State, +depth: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, +power: Nat, +won: Bool) -> DagMachine:
  machine(DagDeliver{won, 0n}, stack, meta, put(cells, state, depth, won, 0n, power), power, 0n, 0n, 0n)

# Only excludes solid returns within the remaining placement depth. The strict
# physical-count predicate is proved in PotentialPruning; exhaustion stays UNKNOWN.
def cut(goal: R.ReturnTarget, state: G.State, depth: Nat) -> Bool:
  match goal:
    case R.SolidBoundary{height}: P.prunable(R.state_board(state),depth)
    case _: False{}

def expand(+state: G.State, +depth: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, +power: Nat, pruned: Bool) -> DagMachine:
  match pruned:
    case True{}: leaf(state, depth, stack, meta, cells, power, False{})
    case False{}: machine(DagDraw{state, depth, 0n, []}, Con{DagEnter{state, depth}, stack}, meta, cells, power, 0n, 0n, 0n)

def miss(+state: G.State, +depth: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, +power: Nat, goal: R.ReturnTarget) -> DagMachine:
  match depth:
    case 0n: leaf(state, depth, stack, meta, cells, power, R.target(goal, state))
    case 1n+p: expand(state,depth,stack,meta,cells,power,cut(goal,state,depth))

def hit(+state: G.State, +depth: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, power: Nat, goal: R.ReturnTarget,
  won: Bool, child: Nat, same: Bool) -> DagMachine:
  match same:
    case True{}: machine(DagDeliver{won, child}, stack, meta, cells, power, 0n, 0n, 1n)
    case False{}: miss(state, depth, stack, meta, cells, power, goal)

def probe(cell: DagCell, +state: G.State, +depth: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, power: Nat, goal: R.ReturnTarget) -> DagMachine:
  match cell:
    case DagEmpty{}: miss(state, depth, stack, meta, cells, power, goal)
    case DagCached{other, rank, won, child}:
      hit(state, depth, stack, meta, cells, power, goal, won, child, Bool.and(S.same(state, other), Nat.is_eq(depth, rank)))

def read(pair: Array<DagCell> & DagCell, state: G.State, depth: Nat, stack: +List<DagFrame>, meta: DagMeta, power: Nat, goal: R.ReturnTarget) -> DagMachine:
  (cells, cell) = pair
  probe(cell, state, depth, stack, meta, cells, power, goal)

def visit(+state: G.State, +depth: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, +power: Nat, goal: R.ReturnTarget) -> DagMachine:
  match power:
    case 0n: miss(state, depth, stack, meta, cells, power, goal)
    case 1n+p: read(Array.get(DagCell, cells, hash(state, depth)), state, depth, stack, meta, power, goal)

def reverse(choices: +List<DagChoice>, acc: +List<DagChoice>) -> +List<DagChoice>:
  match choices:
    case Nil{}: acc
    case Con{head, tail}: reverse(tail, Con{head, acc})

def drawn(+state: G.State, +depth: Nat, +index: Nat, choices: +List<DagChoice>, turn: Maybe<&2, G.Turn>, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, power: Nat) -> DagMachine:
  match turn:
    case None{}: machine(DagDraw{state, depth, 1n+index, Con{DagChoice{40n, 0n}, choices}}, stack, meta, cells, power, 0n, 0n, 0n)
    case Some{+turn}: machine(DagPrepare{turn, Nat.sub(depth,1n), S.actions(turn), []}, Con{DagAll{state, depth, 1n+index, choices}, stack}, meta, cells, power, 0n, 0n, 0n)

def draw(+state: G.State, +depth: Nat, +index: Nat, choices: +List<DagChoice>, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, power: Nat) -> DagMachine:
  match index:
    case 7n: machine(DagEmit{state, depth, reverse(choices, [])}, stack, meta, cells, power, 0n, 0n, 0n)
    case _: drawn(state, depth, index, choices, G.draw(state, S.piece(index)), stack, meta, cells, power)

def finish_emit(+state: G.State, +depth: Nat, stack: +List<DagFrame>, +meta: DagMeta, cells: Array<DagCell>, +power: Nat) -> DagMachine:
  match stack:
    case Con{DagEnter{entered, rank}, tail}:
      machine(DagDeliver{True{}, 1n+serial(meta)}, tail, meta, put(cells, state, depth, True{}, 1n+serial(meta), power), power, 0n, 1n, 0n)
    case _: machine(DagHalted{S.SearchBad{}, 0n}, stack, meta, cells, power, 0n, 0n, 0n)

def deliver(won: Bool, child: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, +power: Nat) -> DagMachine:
  match won stack:
    case _ Nil{}: machine(DagHalted{S.verdict(won), child}, [], meta, cells, power, 0n, 0n, 0n)
    case True{} Con{DagAny{candidates, depth, move}, tail}: machine(DagChosen{move, child}, tail, meta, cells, power, 0n, 0n, 0n)
    case False{} Con{DagAny{candidates, depth, move}, tail}: machine(DagTry{candidates, depth}, tail, meta, cells, power, 0n, 0n, 0n)
    case False{} Con{DagAll{state, depth, index, choices}, tail}: machine(DagDeliver{False{}, 0n}, tail, meta, cells, power, 0n, 0n, 0n)
    case False{} Con{DagEnter{+state, +depth}, tail}: machine(DagDeliver{False{}, 0n}, tail, meta, put(cells, state, depth, False{}, 0n, power), power, 0n, 0n, 0n)
    case _ _: machine(DagHalted{S.SearchBad{}, 0n}, stack, meta, cells, power, 0n, 0n, 0n)

def chosen(move: Nat, child: Nat, stack: +List<DagFrame>, meta: DagMeta, cells: Array<DagCell>, power: Nat) -> DagMachine:
  match stack:
    case Con{DagAll{state, depth, index, choices}, tail}: machine(DagDraw{state, depth, index, Con{DagChoice{move, child}, choices}}, tail, meta, cells, power, 0n, 0n, 0n)
    case _: machine(DagHalted{S.SearchBad{},0n}, stack, meta, cells, power, 0n, 0n, 0n)

def tick(value: DagMachine, goal: R.ReturnTarget) -> DagMachine:
  match value:
    case DagMachine{DagCore{DagVisit{state, depth}, stack, meta}, cells, power}: visit(state, depth, stack, meta, cells, power, goal)
    case DagMachine{DagCore{DagDraw{state, depth, index, choices}, stack, meta}, cells, power}: draw(state, depth, index, choices, stack, meta, cells, power)
    case DagMachine{DagCore{DagPrepare{turn, depth, Nil{}, candidates}, stack, meta}, cells, power}: machine(DagTry{candidates, depth}, stack, meta, cells, power, 0n, 0n, 0n)
    case DagMachine{DagCore{DagPrepare{+turn, depth, Con{+move, tail}, candidates}, stack, meta}, cells, power}:
      machine(DagPrepare{turn, depth, tail, S.add_outcome(S.code(move),candidates,Policy.play_move(turn,move))}, stack, meta, cells, power, 1n, 0n, 0n)
    case DagMachine{DagCore{DagTry{Nil{},depth},stack,meta},cells,power}: machine(DagDeliver{False{},0n},stack,meta,cells,power,0n,0n,0n)
    case DagMachine{DagCore{DagTry{Con{S.Candidate{move,state,score},tail},+depth},stack,meta},cells,power}:
      machine(DagVisit{state,depth},Con{DagAny{tail,depth,move},stack},meta,cells,power,0n,0n,0n)
    case DagMachine{DagCore{DagDeliver{won,child},stack,meta},cells,power}: deliver(won,child,stack,meta,cells,power)
    case DagMachine{DagCore{DagChosen{move,child},stack,meta},cells,power}: chosen(move,child,stack,meta,cells,power)
    case DagMachine{DagCore{DagEmit{state,depth,choices},stack,meta},cells,power}: finish_emit(state,depth,stack,meta,cells,power)
    case _: value

def run(fuel: Nat, value: DagMachine, +goal: R.ReturnTarget) -> DagStop:
  match fuel value:
    case _ DagMachine{DagCore{DagEmit{state,depth,choices},stack,meta},cells,power}: DagStop{DagMachine{DagCore{DagEmit{state,depth,choices},stack,meta},cells,power},fuel}
    case _ DagMachine{DagCore{DagHalted{status,root},stack,meta},cells,power}: DagStop{DagMachine{DagCore{DagHalted{status,root},stack,meta},cells,power},fuel}
    case 0n _: DagStop{value,0n}
    case 1n+p _: run(p,tick(value,goal),goal)

def start(state: G.State, depth: Nat, +power: Nat) -> DagMachine:
  DagMachine{DagCore{DagVisit{state,depth},[],DagMeta{0n,0n,0n,0n}},[DagEmpty{} : DagCell^power],power}
