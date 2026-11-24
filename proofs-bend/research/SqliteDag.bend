# Experimental untrusted producer overlay. Existing exact/bounded runners stay fixed.
# Stop before terminal evaluation so the IO host can supply exact SQL membership.
import Base
import ../Tetris/Return.bend as R
import ./NativeDag.bend as D

def run(fuel: Nat, value: D.DagMachine) -> D.DagStop:
  match fuel value:
    case _ D.DagMachine{D.DagCore{D.DagVisit{state, 0n}, stack, meta}, cells, power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagVisit{state, 0n}, stack, meta}, cells, power}, fuel}
    case _ D.DagMachine{D.DagCore{D.DagEmit{state, depth, choices}, stack, meta}, cells, power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagEmit{state, depth, choices}, stack, meta}, cells, power}, fuel}
    case _ D.DagMachine{D.DagCore{D.DagHalted{status, root}, stack, meta}, cells, power}:
      D.DagStop{D.DagMachine{D.DagCore{D.DagHalted{status, root}, stack, meta}, cells, power}, fuel}
    case 0n _: D.DagStop{value, 0n}
    case 1n+p _: run(p, D.tick(value, R.Boundary{8n}))
