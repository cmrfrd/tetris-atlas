import Base
import ../Tetris/Game.bend as G
import ./RowRestore.bend as Rows

# Remove the known landed cells in original, pre-clear row coordinates.
def erase(merged: G.Board,sprite: G.Board) -> G.Board:
  G.Board{a,b,c,d,e,f,g,h,i,j} = merged
  G.Board{p,q,r,s,t,u,v,w,x,y} = sprite
  G.Board{U32.and(a,U32.not(p)),U32.and(b,U32.not(q)),U32.and(c,U32.not(r)),
    U32.and(d,U32.not(s)),U32.and(e,U32.not(t)),U32.and(f,U32.not(u)),
    U32.and(g,U32.not(v)),U32.and(h,U32.not(w)),U32.and(i,U32.not(x)),U32.and(j,U32.not(y))}

# Insert retained full rows before erasing the retained sprite. Not an inverse on arbitrary inputs.
def restore(child: G.Board,removed: U32,sprite: G.Board) -> G.Board:
  erase(Rows.board(child,removed),sprite)
