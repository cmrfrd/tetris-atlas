# Immediate seven-row feasibility in the ten-column game. This module
# contains only observations and outcome tests. The proof that matching
# observations suffice for every move lives in Proofs/ViabilityRoof.bend.
import Base
import ./Game.bend as G
import ./Cells.bend as C
import ./Occupancy.bend as O

# Use the same physical column order as FirstLossSkyline.skyline.
# Heights up to three allow a four-row piece to fit unless another
# column stops it higher. They can share one code for this test.
def clamped_heights(bits: +List<U32>) -> +List<Nat>:
  match bits:
    case Nil{}: []
    case Con{x,rest}: Con{Nat.max(3n,G.height(x)),clamped_heights(rest)}

def roof(board: G.Board) -> +List<Nat>:
  clamped_heights(C.columns(board))

def intact(+x: U32,+row: Nat) -> Bool:
  Bool.or(Bool.not(Nat.is_lt(row,G.height(x))),C.cell(x,row))

def open_row(xs: +List<U32>,+row: Nat,acc: Bool) -> Bool:
  match xs:
    case Nil{}: acc
    case Con{x,tail}: open_row(tail,row,Bool.and(acc,intact(x,row)))

def unblocked(b: G.Board,row: Nat) -> Bool:
  open_row(C.columns(b),row,True{})

# Rows are numbered from the floor. The two flags are true when there
# is no buried gap in the indicated row. Cell indices are zero-based.
type Signature is Data:
  Roof{heights: +List<Nat>, fifth: Bool, sixth: Bool}

def signature(+b: G.Board) -> Signature:
  Roof{roof(b),unblocked(b,4n),unblocked(b,5n)}

def heights(sig: Signature) -> +List<Nat>:
  Roof{hs,fifth,sixth} = sig
  hs

def free(sig: Signature,i: Nat) -> Bool:
  match sig i:
    case Roof{hs,fifth,sixth} 0n: fifth
    case Roof{hs,fifth,sixth} 1n: sixth
    case Roof{hs,fifth,sixth} 2n+j: True{}

def fits(b: G.Board) -> Bool:
  Nat.is_le(G.height(O.rows(b)),7n)

def accepts(out: G.Outcome) -> Bool:
  match out:
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
    case G.Played{G.State{b,m},count}: fits(b)
