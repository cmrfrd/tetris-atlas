import Base
import ../Tetris/Game.bend as G

# Drop the highest bit, retaining the low n bits. The deleted row consumes
# no compacted child bit; this trims the high zero introduced by filtering.
def trim(n: Nat, word: Word(1n+n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match word:
        case WCon{head,tail}: WCon{head,trim(p,tail)}

# Mask bits refer to original row coordinates, low row first. Restore a one
# at each selected row and consume child bits only at unselected rows.
def restore(+n: Nat, mask: Word(n), child: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match mask child:
        case WCon{False{},rest} WCon{head,tail}:
          WCon{head,restore(p,rest,tail)}
        case WCon{True{},rest} whole:
          WCon{True{},restore(p,rest,trim(p,whole))}

def column(child: U32, removed: U32) -> U32:
  U32{word} = child
  U32{mask} = removed
  U32{restore(32n,mask,word)}

def board(child: G.Board, +removed: U32) -> G.Board:
  G.Board{a,b,c,d,e,f,g,h,i,j} = child
  G.Board{column(a,removed),column(b,removed),column(c,removed),
    column(d,removed),column(e,removed),column(f,removed),
    column(g,removed),column(h,removed),column(i,removed),column(j,removed)}
