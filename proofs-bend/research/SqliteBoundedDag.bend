# Untrusted bounded-duration overlay. Only non-root visits may finish early.
# Early leaves are not memoized as zero-step programs. A query fixes its target.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ./NativeDag.bend as D

def needed(stack: +List<D.DagFrame>, depth: Nat, state: G.State) -> Bool:
  match stack:
    case Nil{}: False{}
    case Con{head, tail}:
      G.State{board, bag} = state
      Nat.is_eq(depth, 0n) || U32.is_zero(bag)

def tick(value: D.DagMachine) -> D.DagMachine:
  match value:
    case D.DagMachine{D.DagCore{D.DagVisit{state, 0n}, Nil{}, meta}, cells, power}:
      D.machine(D.DagDeliver{False{}, 0n}, [], meta, cells, power, 0n, 0n, 0n)
    case _: D.tick(value, R.Boundary{8n})

def paused(yes: Bool, fuel: Nat, value: D.DagMachine, next: D.DagMachine -> D.DagStop) -> D.DagStop:
  match yes:
    case True{}: D.DagStop{value, fuel}
    case False{}: next(tick(value))

def run(fuel: Nat, value: D.DagMachine) -> D.DagStop:
  match fuel value:
    case _ D.DagMachine{D.DagCore{D.DagEmit{state, depth, choices}, stack, meta}, cells, power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagEmit{state, depth, choices}, stack, meta}, cells, power}, fuel}
    case _ D.DagMachine{D.DagCore{D.DagHalted{status, root}, stack, meta}, cells, power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagHalted{status, root}, stack, meta}, cells, power}, fuel}
    case 0n _: D.DagStop{value, 0n}
    case 1n+ +p D.DagMachine{D.DagCore{D.DagVisit{+state, +depth}, +stack, meta}, cells, power}:
      paused(needed(stack, depth, state), 1n+p,
        D.DagMachine{D.DagCore{D.DagVisit{state, depth}, stack, meta}, cells, power},
        next => run(p, next))
    case 1n+p _: run(p, tick(value))

def answer(won: Bool, state: G.State, depth: Nat, stack: +List<D.DagFrame>, meta: D.DagMeta,
  cells: Array<D.DagCell>, power: Nat) -> D.DagMachine:
  match won depth:
    case True{} _:
      D.machine(D.DagDeliver{True{}, 0n}, stack, meta, cells, power, 0n, 0n, 0n)
    case False{} 0n:
      D.leaf(state, 0n, stack, meta, cells, power, False{})
    case False{} 1n+p:
      D.visit(state, 1n+p, stack, meta, cells, power, R.Boundary{8n})
