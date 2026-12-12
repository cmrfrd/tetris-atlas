# 03. Clearing rows
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/History.bend as H
import ../Tetris/Policy.bend as P
import ../Tetris/Safety.bend as S
import ../Proofs/ViabilityClearing.bend as Clear
import ../Proofs/ViabilityRoof.bend as V
import ./ViabilityFixtures.bend as F

# The only difference is a single occupied cell in row six, in column
# seven on A and column three on B (columns numbered from zero).
def board(second: Bool) -> G.Board:
  match second:
    case False{}: G.Board{30,3,62,78,115,120,79,97,120,80}
    case True{}:  G.Board{30,3,62,110,115,120,79,65,120,80}

def endpoint(second: Bool) -> G.State:
  G.State{board(second),17}

def suffix(second: Bool) -> +List<H.PlayRecord>:
  match second:
    case False{}:
      [H.PlayRecord{G.I{},G.R0{},3n,G.State{G.Board{30,3,62,78,115,120,79,1,56,16},49},0n},
       H.PlayRecord{G.L{},G.R180{},7n,endpoint(False{}),0n}]
    case True{}:
      [H.PlayRecord{G.I{},G.R0{},6n,G.State{G.Board{30,3,62,14,51,56,79,65,120,80},49},0n},
       H.PlayRecord{G.L{},G.R180{},3n,endpoint(True{}),0n}]

def trace(second: Bool) -> +List<H.PlayRecord>:
  List.append(&2,H.PlayRecord,List.take(&2,H.PlayRecord,F.trace(False{}),5n),
    List.append(&2,H.PlayRecord,
      [H.PlayRecord{G.T{},G.R0{},0n,G.State{G.Board{2,3,2,6,115,120,31,17,24,0},2},0n},
       H.PlayRecord{G.I{},G.R90{},0n,G.State{G.Board{62,3,2,6,115,120,31,17,24,0},0},0n},
       H.PlayRecord{G.S{},G.R90{},8n,G.State{G.Board{62,3,2,6,115,120,31,17,120,48},123},0n},
       H.PlayRecord{G.Z{},G.R90{},2n,G.State{G.Board{62,3,14,30,115,120,31,17,120,48},115},0n},
       H.PlayRecord{G.J{},G.R90{},1n,G.State{G.Board{30,3,62,14,51,56,15,1,56,16},51},1n}],
      suffix(second)))

# Guarantees: each endpoint follows twelve actual draws and plays, with O and T remaining.
# Why it matters: both boards are reachable under the same draw order, including the refill.
law histories:
  for +second: Bool
  H.GameHistory(trace(second),G.init(),endpoint(second))
def histories(second):
  match second:
    case False{}: ({==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==})
    case True{}: ({==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==},{==})

def population(bits: +List<Bool>) -> Nat:
  match bits:
    case Nil{}: 0n
    case Con{bit,rest}: Nat.add(C.weight(bit),population(rest))

def deficits(rows: Nat, +b: G.Board) -> +List<Nat>:
  match rows:
    case 0n: []
    case 1n++r: Con{Nat.sub(10n,population(C.row_observation(b,r))),deficits(r,b)}

# Guarantees: the normalized endpoints agree even on exact heights, total cells and every row deficit.
# Why it matters: those refinements of the one-draw signature still identify the two boards.
law same_signature:
  {P.node_valid(endpoint(False{})) == True{} : Bool} &
  {P.node_valid(endpoint(True{})) == True{} : Bool} &
  {Clear.fits(board(False{})) == True{} : Bool} &
  {Clear.fits(board(True{})) == True{} : Bool} &
  {V.signature(board(False{})) == V.signature(board(True{})) : V.Signature} &
  {F.heights(C.columns(board(False{}))) == F.heights(C.columns(board(True{}))) : +List<Nat>} &
  {C.total(board(False{})) == C.total(board(True{})) : Nat} &
  {deficits(7n,board(False{})) == deficits(7n,board(True{})) : +List<Nat>}
def same_signature():
  ({==},{==},{==},{==},{==},{==},{==},{==})

def admitted(unit: Unit, state: G.State) -> Bool:
  G.State{b,m} = state
  Clear.fits(b)

# S.survives quantifies over legal G.draw results and the complete distinct
# placement catalog via G.play. Apply the cap after every successful play.
def survives(depth: Nat, second: Bool) -> Bool:
  S.survives(~Unit,~admitted,depth,Unit{},endpoint(second))

# Guarantees: both boards admit a reply to either draw, but only B survives both draw orders.
# Why it matters: the signature with this mask fails to decide exact two-draw survival.
law survival_split:
  {survives(1n,False{}) == True{} : Bool} &
  {survives(1n,True{}) == True{} : Bool} &
  {survives(2n,False{}) == False{} : Bool} &
  {survives(2n,True{}) == True{} : Bool}
def survival_split():
  ({==},{==},{==},{==})
