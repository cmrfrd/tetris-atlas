# Untrusted bounded-duration producer. Cache lifetime fixes target and duration.
# Target leaves below the root are never inserted as zero-step winning programs.
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ./NativeDag.bend as D

def internal(+state: G.State, +depth: Nat, stack: +List<D.DagFrame>, meta: D.DagMeta,
  cells: Array<D.DagCell>, +power: Nat, +goal: R.ReturnTarget, reached: Bool) -> D.DagMachine:
  match reached:
    case True{}: D.machine(D.DagDeliver{True{},0n},stack,meta,cells,power,0n,0n,0n)
    case False{}: D.visit(state,depth,stack,meta,cells,power,goal)

def visit(+state: G.State, +depth: Nat, stack: +List<D.DagFrame>, meta: D.DagMeta,
  cells: Array<D.DagCell>, +power: Nat, +goal: R.ReturnTarget) -> D.DagMachine:
  match depth stack:
    case 0n Nil{}: D.machine(D.DagDeliver{False{},0n},[],meta,cells,power,0n,0n,0n)
    case 1n+p Nil{}: D.visit(state,1n+p,[],meta,cells,power,goal)
    case _ Con{head,tail}:
      internal(state,depth,Con{head,tail},meta,cells,power,goal,R.check(R.Finish{},goal,state))

def tick(value: D.DagMachine, goal: R.ReturnTarget) -> D.DagMachine:
  match value:
    case D.DagMachine{D.DagCore{D.DagVisit{state,depth},stack,meta},cells,power}:
      visit(state,depth,stack,meta,cells,power,goal)
    case _: D.tick(value,goal)

def run(fuel: Nat, value: D.DagMachine, +goal: R.ReturnTarget) -> D.DagStop:
  match fuel value:
    case _ D.DagMachine{D.DagCore{D.DagEmit{state,depth,choices},stack,meta},cells,power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagEmit{state,depth,choices},stack,meta},cells,power},fuel}
    case _ D.DagMachine{D.DagCore{D.DagHalted{status,root},stack,meta},cells,power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagHalted{status,root},stack,meta},cells,power},fuel}
    case 0n _: D.DagStop{value,0n}
    case 1n+p _: run(p,tick(value,goal),goal)
