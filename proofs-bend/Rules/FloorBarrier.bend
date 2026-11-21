import Base
import ../Tetris/Game.bend as G
import ./Cells.bend as C

# Total fixed-board observation; an out-of-range index observes zero.
def at(board: G.Board, index: Nat) -> U32:
  match board index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n: a
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n: b
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n: c
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n: d
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n: e
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n: f
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n: g
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n: h
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n: i
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n: j
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n+k: 0

def Blocked(+column: U32) -> Type:
  {C.cell(column,0n) == False{} : Bool} & {C.cell(column,1n) == True{} : Bool}

# Zero is a prefix too. The nonzero members are exactly low runs of ones.
def Prefix(+mask: U32) -> Data:
  {U32.and(mask,U32.inc(mask)) == 0 : U32}
